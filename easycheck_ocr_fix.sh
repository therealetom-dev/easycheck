#!/usr/bin/env bash
# EasyCheck OCR/card-detection patch v2. Run from the project root:
#   bash easycheck_ocr_fix.sh
set -Eeuo pipefail

ROOT="$(pwd -P)"
for f in vision.py ocr.py tests/test_end_to_end.py; do
  if [[ ! -f "$ROOT/$f" ]]; then
    echo "ERROR: $f not found. Run this from the EasyCheck project root." >&2
    exit 1
  fi
done

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi
if [[ -z "$PYTHON" ]]; then
  echo "ERROR: python3 was not found." >&2
  exit 1
fi

if ! command -v tesseract >/dev/null 2>&1; then
  echo "ERROR: Tesseract executable is missing. On Arch Linux, install it first with:" >&2
  echo "  sudo pacman -S --needed tesseract tesseract-data-eng" >&2
  exit 1
fi
if ! tesseract --list-langs 2>/dev/null | grep -qx 'eng'; then
  echo "ERROR: Tesseract's English language data (eng) is missing." >&2
  echo "On Arch Linux: sudo pacman -S --needed tesseract-data-eng" >&2
  exit 1
fi

if ! "$PYTHON" -c 'import cv2, numpy, PIL, pytesseract' >/dev/null 2>&1; then
  echo "ERROR: Python OCR dependencies are missing from the selected interpreter." >&2
  echo "Activate the project's .venv and install requirements.txt, then rerun." >&2
  exit 1
fi
if ! "$PYTHON" -c 'import cv2; assert hasattr(cv2, "aruco") and hasattr(cv2.aruco, "ArucoDetector")' >/dev/null 2>&1; then
  echo "ERROR: This OpenCV build does not provide the required contrib ArUco detector." >&2
  exit 1
fi

if grep -q '_orange_card_contours(' "$ROOT/vision.py" &&
   grep -q 'def _tesseract_candidates(crop: np.ndarray, psm: int = 10' "$ROOT/ocr.py"; then
  echo "EasyCheck OCR patch v2 is already installed; no files changed."
  exit 0
fi

STAMP="$(date +%Y%m%d-%H%M%S)-$$"
PROJECT_NAME="$(basename "$ROOT")"
BACKUP="$(dirname "$ROOT")/${PROJECT_NAME}-backup-before-ocr-${STAMP}.tar.gz"
if ! tar -czf "$BACKUP" -C "$ROOT" .; then
  echo "ERROR: Backup failed; no project files were changed." >&2
  exit 1
fi

echo "Backup created: $BACKUP"
ROLLBACK_DIR="$(mktemp -d)"
mkdir -p "$ROLLBACK_DIR/tests"
cp -a "$ROOT/vision.py" "$ROOT/ocr.py" "$ROLLBACK_DIR/"
cp -a "$ROOT/tests/test_end_to_end.py" "$ROLLBACK_DIR/tests/"
PATCH_STARTED=1

rollback_on_exit() {
  status=$?
  trap - EXIT
  set +e
  if [[ $status -ne 0 && ${PATCH_STARTED:-0} -eq 1 ]]; then
    cp -a "$ROLLBACK_DIR/vision.py" "$ROOT/vision.py" || echo "WARNING: rollback of vision.py failed; use the backup archive." >&2
    cp -a "$ROLLBACK_DIR/ocr.py" "$ROOT/ocr.py" || echo "WARNING: rollback of ocr.py failed; use the backup archive." >&2
    cp -a "$ROLLBACK_DIR/tests/test_end_to_end.py" "$ROOT/tests/test_end_to_end.py" || echo "WARNING: rollback of tests failed; use the backup archive." >&2
    rm -rf "$ROOT/__pycache__" "$ROOT/tests/__pycache__"
    echo "Patch or tests failed. Original files were restored where possible." >&2
    echo "Full backup remains at: $BACKUP" >&2
  fi
  rm -rf "$ROLLBACK_DIR"
  exit "$status"
}
trap rollback_on_exit EXIT

"$PYTHON" - <<'PY'
from pathlib import Path
import ast
import os
import stat
import tempfile

root = Path.cwd()
vp = root / 'vision.py'
op = root / 'ocr.py'
tp = root / 'tests' / 'test_end_to_end.py'
v = vp.read_text()
o = op.read_text()
t = tp.read_text()

if '_orange_card_contours(' in v and 'Tesseract numeric OCR' in o:
    raise SystemExit('This OCR/card-detection patch already appears to be installed; no files changed.')

# Replace the marker finder. The previous implementation only tried CLAHE when
# absolutely no markers were detected, so partially missed cards stayed missing.
start = v.index('def _find_markers(gray: np.ndarray):')
end = v.index('\ndef _bubble_scores(card: np.ndarray):', start)
new_marker_finder = r'''def _find_markers(gray: np.ndarray):
    # Preserve the original pixels for normal marker detections.
    corners, ids, _ = DETECTOR.detectMarkers(gray)
    if ids is not None and len(ids) >= 4:
        return corners, ids

    # If fewer than four cards were decoded, try a contrast-normalized pass
    # and merge newly found IDs instead of discarding the first pass.
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    extra_corners, extra_ids, _ = DETECTOR.detectMarkers(enhanced)
    if extra_ids is None:
        return corners, ids
    if ids is None:
        return extra_corners, extra_ids

    merged = {int(marker_id): (corner, float(cv2.arcLength(corner, True)))
              for corner, marker_id in zip(corners, ids.flatten())}
    for corner, marker_id in zip(extra_corners, extra_ids.flatten()):
        marker_id = int(marker_id)
        perimeter = float(cv2.arcLength(corner, True))
        if marker_id not in merged or perimeter > merged[marker_id][1]:
            merged[marker_id] = (corner, perimeter)
    combined_ids = np.asarray(sorted(merged), dtype=np.int32).reshape(-1, 1)
    combined_corners = [merged[int(marker_id)][0] for marker_id in combined_ids.flatten()]
    return combined_corners, combined_ids
'''
v = v[:start] + new_marker_finder + v[end:]

# The orange outline, when present, provides the true card quadrilateral. It is
# more reliable than projecting the whole card from the small top-left marker.
start = v.index('def scan_image(img: np.ndarray, mode: str):')
end = v.index('\ndef synthetic_photo(mode: str) -> np.ndarray:', start)
new_scan = r'''def _orange_card_contours(img: np.ndarray):
    """Find orange card outlines without assuming a photographed aspect ratio."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 30, 30], np.uint8),
                       np.array([38, 255, 255], np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    minimum_area = max(900.0, img.shape[0] * img.shape[1] * 0.00025)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < minimum_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        quad = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(quad) != 4:
            quad = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if len(quad) == 4 and cv2.isContourConvex(quad):
            found.append((contour, quad.reshape(4, 2).astype(np.float32), float(area)))
    return found


def _order_card_quad(points: np.ndarray, marker_pts: np.ndarray) -> np.ndarray:
    """Order card corners using the decoded marker's local x/y directions."""
    p = np.asarray(points, np.float32).reshape(4, 2)
    m = np.asarray(marker_pts, np.float32).reshape(4, 2)
    ux = m[1] - m[0]
    uy = m[3] - m[0]
    nx = max(float(np.linalg.norm(ux)), 1e-6)
    ny = max(float(np.linalg.norm(uy)), 1e-6)
    xp = (p - m[0]) @ (ux / nx)
    yp = (p - m[0]) @ (uy / ny)
    xr = max(float(np.ptp(xp)), 1e-6)
    yr = max(float(np.ptp(yp)), 1e-6)
    xn = (xp - float(xp.min())) / xr
    yn = (yp - float(yp.min())) / yr
    scores = np.column_stack((xn + yn, xn - yn))
    indexes = {
        'tl': int(np.argmin(scores[:, 0])),
        'br': int(np.argmax(scores[:, 0])),
        'tr': int(np.argmax(scores[:, 1])),
        'bl': int(np.argmin(scores[:, 1])),
    }
    if len(set(indexes.values())) != 4:
        # Defensive fallback for extreme perspective.
        center = p.mean(axis=0)
        angles = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
        ordered = p[np.argsort(angles)]
        target = m[0] - ux * 0.35 - uy * 0.35
        first = int(np.argmin(np.linalg.norm(ordered - target, axis=1)))
        ordered = np.roll(ordered, -first, axis=0)
        if np.dot(ordered[1] - ordered[0], ux) < np.dot(ordered[-1] - ordered[0], ux):
            ordered = ordered[[0, 3, 2, 1]]
        return ordered.astype(np.float32)
    return p[[indexes['tl'], indexes['tr'], indexes['br'], indexes['bl']]].astype(np.float32)


def scan_image(img: np.ndarray, mode: str):
    if mode not in ('mcq', 'written'):
        raise ValueError('Unknown question type.')
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise PhotoError('Image is empty or has an unsupported pixel format.')

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids = _find_markers(gray)
    overlay = img.copy()
    if ids is None or len(ids) == 0:
        return [], overlay, {'markers_found': 0, 'cards_accepted': 0, 'notes': [
            'No readable EasyCheck marker was found. Move closer, hold the camera steady, and keep the marker visible.'
        ]}

    orange_contours = _orange_card_contours(img)
    by_id = {}
    notes = []
    markers_found = len(ids)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    frame_quad = np.float32([[0, 0], [img.shape[1] - 1, 0],
                             [img.shape[1] - 1, img.shape[0] - 1],
                             [0, img.shape[0] - 1]])
    marker_centers = [tuple(map(float, item.reshape(4, 2).mean(axis=0))) for item in corners]

    for marker_index, (marker_pts, raw_id) in enumerate(zip(corners, ids.flatten())):
        sid = int(raw_id) + 1
        pts = marker_pts.reshape(4, 2).astype(np.float32)
        marker_width = float(np.linalg.norm(pts[0] - pts[1]))
        # A marker was already decoded; don't discard it merely because it is
        # smaller than the old arbitrary 20-pixel cutoff.
        if marker_width < 14:
            notes.append(f'ID {sid}: marker is too small or blurred to locate the card reliably ({marker_width:.0f} px).')
            continue

        marker_center = marker_centers[marker_index]
        matching = []
        for contour, quad, area in orange_contours:
            if cv2.pointPolygonTest(contour, marker_center, False) < 0:
                continue
            # Never use one orange region to represent two touching cards or
            # an orange background that happens to enclose several markers.
            contained_markers = sum(
                cv2.pointPolygonTest(contour, center, False) >= 0
                for center in marker_centers
            )
            if contained_markers == 1:
                matching.append((area, quad))
        used_outline = bool(matching)

        if matching:
            # The outline gives the true photographed card boundary. This
            # handles rotation, perspective, clipping and non-standard ratios.
            _, raw_quad = min(matching, key=lambda item: item[0])
            projected = _order_card_quad(raw_quad, pts)
            transform = cv2.getPerspectiveTransform(projected, dst)
            if not np.isfinite(transform).all() or abs(float(np.linalg.det(transform))) < 1e-12:
                notes.append(f'ID {sid}: card outline geometry was unstable; marker geometry will be used instead.')
                used_outline = False

        if not used_outline:
            src = np.float32([[MARKER_X, MARKER_Y],
                              [MARKER_X + MARKER_SIZE, MARKER_Y],
                              [MARKER_X + MARKER_SIZE, MARKER_Y + MARKER_SIZE],
                              [MARKER_X, MARKER_Y + MARKER_SIZE]])
            marker_transform = cv2.getPerspectiveTransform(src, pts)
            projected = cv2.perspectiveTransform(
                np.float32([[[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]]),
                marker_transform)[0]
            if not np.isfinite(projected).all() or not cv2.isContourConvex(projected.astype(np.float32)):
                notes.append(f'ID {sid}: could not estimate the card boundary from its marker.')
                continue
            area = abs(cv2.contourArea(projected.astype(np.float32)))
            if area < 3000:
                notes.append(f'ID {sid}: card is too small in this photo. Move closer.')
                continue
            try:
                visible_area, _ = cv2.intersectConvexConvex(projected.astype(np.float32), frame_quad)
            except cv2.error:
                notes.append(f'ID {sid}: card boundary could not be clipped safely.')
                continue
            visible_fraction = float(visible_area) / max(area, 1.0)
            if visible_fraction < 0.45:
                notes.append(f'ID {sid}: too little of the card is visible. Keep most of the card in frame.')
                continue
            try:
                inverse = np.linalg.inv(marker_transform)
            except np.linalg.LinAlgError:
                notes.append(f'ID {sid}: marker perspective correction failed.')
                continue
            card = cv2.warpPerspective(img, inverse, (W, H), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        else:
            card = cv2.warpPerspective(img, transform, (W, H), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

        orange = _orange_match(card)
        # Orange is now a diagnostic cue, not a hard gate. Faded printing,
        # lighting and white balance must not invalidate a decoded card.
        if orange < 0.08:
            notes.append(f'ID {sid}: header colour is faint; scanning continued using the decoded marker.')

        x, y = map(int, projected[0])
        if mode == 'mcq':
            value, confidence, scores, status, note = _bubble_scores(card)
            extra = {'scores': scores}
        else:
            answer_img = card[HEADER + 17:H - BORDER - 15, BORDER + 5:W - BORDER - 5]
            ocr = read_numeric(answer_img)
            value, confidence, status, note = ocr['value'], ocr['confidence'], ocr['status'], ocr['note']
            extra = {'suggested': ocr['suggested'], 'method': ocr['method']}
        crop = card[HEADER + 12:H - BORDER - 9, BORDER + 5:W - BORDER - 5]
        candidate = {'id': sid, 'value': value, 'status': status, 'confidence': confidence,
                     'note': note, 'orange_score': round(orange, 2),
                     'marker_pixels': round(marker_width),
                     'crop_bytes': jpeg_bytes(crop, quality=89, max_width=1200), **extra}
        if sid not in by_id or by_id[sid]['marker_pixels'] < marker_width:
            by_id[sid] = candidate
        cv2.polylines(overlay, [projected.astype(np.int32)], True, (22, 180, 18),
                      max(2, round(img.shape[1] / 1400)))
        label = f'ID {sid}: {value if value is not None else "REVIEW"}'
        cv2.putText(overlay, label, (max(0, x), max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(.65, img.shape[1] / 3500), (20, 150, 20),
                    max(2, round(img.shape[1] / 1700)), cv2.LINE_AA)

    cards = sorted(by_id.values(), key=lambda value: value['id'])
    if not cards and not notes:
        notes = ['Markers were decoded, but no usable card outlines were found.']
    return cards, overlay, {'markers_found': markers_found, 'cards_accepted': len(cards), 'notes': notes}
'''
v = v[:start] + new_scan + v[end:]

# OCR: lower the minimum useful ink count for faint pencil, ignore edge-border
# components, and vectorize connected-component filtering.
start = o.index('def _ink_roi(image: np.ndarray):')
end = o.index('\ndef _svm_digit(crop: np.ndarray):', start)
new_ink = r'''def _ink_roi(image: np.ndarray):
    """Locate answer strokes while retaining grayscale detail for OCR."""
    if image is None or image.size == 0:
        return None, 0.0
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        return None, 0.0

    # The answer crop includes a small safety margin, but perspective warps can
    # still leave traces of the printed card frame at its outer edges. Exclude
    # that frame before finding the ink bbox; these are template margins, not
    # card-aspect-ratio constraints.
    if gray.shape[0] > 60 and gray.shape[1] > 100:
        gray = gray[20:-20, 35:-35].copy()

    # Flatten gradual shadows, but do not throw away anti-aliased stroke detail.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    background = cv2.GaussianBlur(blurred, (0, 0), 21)
    corrected = cv2.divide(blurred, np.maximum(background, 1), scale=255)
    block = min(41, min(corrected.shape) // 2 * 2 - 1)
    if block < 3:
        return None, 0.0
    threshold = cv2.adaptiveThreshold(
        corrected, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, 7
    )

    # Vectorized connected-component filtering. Use this mask only to locate
    # the glyph; Tesseract receives the corrected grayscale crop, not a lossy
    # outline/binary rendering of the handwriting.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(threshold, 8)
    keep = np.zeros(count, dtype=np.uint8)
    if count > 1:
        width = stats[1:, cv2.CC_STAT_WIDTH]
        height = stats[1:, cv2.CC_STAT_HEIGHT]
        area = stats[1:, cv2.CC_STAT_AREA]
        left = stats[1:, cv2.CC_STAT_LEFT]
        top = stats[1:, cv2.CC_STAT_TOP]
        valid = ((area >= 8) & (width >= 2) & (height >= 3) &
                 (left > 2) & (top > 2) &
                 (left + width < gray.shape[1] - 2) &
                 (top + height < gray.shape[0] - 2))
        keep[1:] = valid.astype(np.uint8)
    selected = keep[labels] * 255

    ys, xs = np.where(selected != 0)
    if len(xs) < 24:
        return None, 0.0
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad = max(18, round(min(gray.shape) * 0.035))
    x1, x2 = max(0, x1 - pad), min(gray.shape[1], x2 + pad)
    y1, y2 = max(0, y1 - pad), min(gray.shape[0], y2 + pad)

    crop = corrected[y1:y2, x1:x2]
    density = float(np.count_nonzero(selected)) / float(selected.size)
    return crop, density
'''
o = o[:start] + new_ink + o[end:]

start = o.index('def _tesseract_candidates(crop: np.ndarray):')
end = o.index('\ndef read_numeric(answer_image: np.ndarray):', start)
new_tesseract = r'''def _tesseract_candidates(crop: np.ndarray, psm: int = 10, threshold: bool = False):
    """Run one bounded OCR pass; optionally Otsu-threshold a grayscale crop."""
    if not shutil.which('tesseract'):
        return []
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return []

    image = cv2.copyMakeBorder(crop, 35, 35, 35, 35,
                               cv2.BORDER_CONSTANT, value=255)
    if threshold:
        _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    height, width = image.shape[:2]
    if min(height, width) < 80:
        scale = min(4.0, max(1.0, 80.0 / max(1, min(height, width))))
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_CUBIC)
    config = (f'--oem 1 --psm {int(psm)} '
              '-c tessedit_char_whitelist=0123456789 '
              '-c classify_bln_numeric_mode=1')
    try:
        data = pytesseract.image_to_data(
            Image.fromarray(image), output_type=pytesseract.Output.DICT,
            config=config, timeout=2.5
        )
    except Exception:
        return []

    choices = []
    for word, confidence in zip(data.get('text', []), data.get('conf', [])):
        cleaned = re.sub(r'[^0-9]', '', str(word).strip())
        if cleaned and len(cleaned) <= 3:
            try:
                conf = float(confidence)
            except (ValueError, TypeError):
                conf = -1.0
            if conf >= 0:
                choices.append((cleaned, conf))
    return choices
'''
o = o[:start] + new_tesseract + o[end:]

tree = ast.parse(o)
read_nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and node.name == 'read_numeric']
if len(read_nodes) != 1:
    raise SystemExit('Expected exactly one top-level read_numeric function; no files changed.')
read_node = read_nodes[0]
if not tree.body or tree.body[-1] is not read_node:
    raise SystemExit('read_numeric is not the final top-level definition; refusing to truncate later code.')
lines = o.splitlines(keepends=True)
read_start = read_node.lineno - 1
read_end = read_node.end_lineno
new_read = r'''def read_numeric(answer_image: np.ndarray):
    """Read short numeric answers; ambiguous results remain teacher-review items."""
    crop, density = _ink_roi(answer_image)
    if crop is None:
        return {'value': None, 'suggested': None, 'status': 'review', 'confidence': 0,
                'method': 'no-ink', 'note': 'No clear answer strokes detected. Check the crop and try again.'}

    # Start with word segmentation: it handles one to three digits and is the
    # usual path. The grayscale single-character mode is reserved as fallback.
    primary_votes = _tesseract_candidates(crop, psm=8, threshold=True)
    primary = max(primary_votes, key=lambda item: item[1]) if primary_votes else None
    try:
        svm_value = _svm_digit(crop)
    except Exception:
        svm_value = None

    if primary and svm_value == primary[0] and primary[1] >= 45:
        chosen = primary[0]
        return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                'confidence': min(95, round(primary[1])), 'method': 'Tesseract + digit model',
                'note': 'Computer reading: verify if the handwriting is ambiguous.'}

    # A second segmentation pass supplies the independent OCR agreement used
    # by the original conservative grading rule.
    second_votes = _tesseract_candidates(crop, psm=13, threshold=True)
    second = max(second_votes, key=lambda item: item[1]) if second_votes else None
    observations = [item for item in (primary, second) if item is not None]

    if primary and second and primary[0] == second[0]:
        chosen = primary[0]
        confidence = max(primary[1], second[1])
        if confidence >= 55 and (svm_value is None or svm_value == chosen):
            return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                    'confidence': min(99, round(confidence)), 'method': 'OCR agreement',
                    'note': 'Computer reading: verify if the handwriting is ambiguous.'}
        if svm_value == chosen and confidence >= 45:
            return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                    'confidence': min(95, round(confidence)), 'method': 'OCR + digit model',
                    'note': 'Computer reading: verify if the handwriting is ambiguous.'}
        # Repeated weak/conflicting evidence is review-worthy; another engine
        # pass cannot turn a low-confidence consensus into trustworthy evidence.
        return {'value': None, 'suggested': chosen, 'status': 'review', 'confidence': 0,
                'method': 'conflicting OCR' if svm_value and svm_value != chosen else 'low-confidence OCR',
                'note': 'Possible reading shown for teacher verification; recognition evidence was insufficient.'}

    if second and svm_value == second[0] and second[1] >= 45:
        chosen = second[0]
        return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                'confidence': min(95, round(second[1])), 'method': 'Tesseract + digit model',
                'note': 'Computer reading: verify if the handwriting is ambiguous.'}

    # Only ambiguous cases pay for the grayscale single-character fallback.
    third_votes = _tesseract_candidates(crop, psm=10, threshold=False)
    third = max(third_votes, key=lambda item: item[1]) if third_votes else None
    if third is not None:
        observations.append(third)

    counts = {}
    for word, confidence in observations:
        counts.setdefault(word, []).append(confidence)
    chosen = max(counts, key=lambda value: (len(counts[value]), max(counts[value]))) if counts else None
    if chosen is not None:
        agreeing = counts[chosen]
        confidence = max(agreeing)
        if len(agreeing) >= 2 and confidence >= 55 and (svm_value is None or svm_value == chosen):
            return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                    'confidence': min(99, round(confidence)), 'method': 'OCR agreement',
                    'note': 'Computer reading: verify if the handwriting is ambiguous.'}
        if svm_value == chosen and confidence >= 45:
            return {'value': chosen, 'suggested': chosen, 'status': 'auto',
                    'confidence': min(95, round(confidence)), 'method': 'OCR + digit model',
                    'note': 'Computer reading: verify if the handwriting is ambiguous.'}
        return {'value': None, 'suggested': chosen, 'status': 'review', 'confidence': 0,
                'method': 'conflicting OCR' if svm_value and svm_value != chosen else 'low-confidence OCR',
                'note': 'Possible reading shown for teacher verification; recognition evidence was insufficient.'}

    return {'value': None, 'suggested': svm_value, 'status': 'review', 'confidence': 0,
            'method': 'digit-model suggestion' if svm_value else 'unreadable',
            'note': 'Could not read the handwriting confidently. Check the crop and correct it manually.'}
'''
o = ''.join(lines[:read_start]) + new_read + '\n' + ''.join(lines[read_end:])
# Add regression coverage for actual JPEG uploads, card-ratio changes, grayscale
# print fallback, and low-contrast strokes. Preserve all existing tests.
if 'from ocr import read_numeric' not in t:
    anchor = 'from vision import scan_image, synthetic_photo, jpeg_bytes, decode_photo\n'
    if anchor not in t:
        raise SystemExit('Could not find the expected test import anchor; no files changed.')
    t = t.replace(anchor, anchor + 'from ocr import read_numeric\n', 1)
old_assert = "    assert any(row['answer']=='4' for row in out['results'])\n"
new_assert = """    expected = {1:'4', 2:'3', 3:'4', 4:'4'}\n    assert {row['id']: (row['answer'] if row['answer'] is not None else row.get('suggested'))\n            for row in out['results']} == expected\n    for row in out['results']:\n        if row['answer'] is None:\n            assert row['status'] == 'review'\n        else:\n            assert row['answer'] == expected[row['id']] and row['status'] == 'auto'\n"""
if old_assert in t:
    t = t.replace(old_assert, new_assert, 1)
elif new_assert not in t:
    raise SystemExit('Could not find the expected synthetic OCR test assertion; no files changed.')
if 'def test_low_confidence_ocr_is_never_auto_graded' not in t:
    t += r'''

def test_low_confidence_ocr_is_never_auto_graded(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((80, 80), 255, np.uint8), 0.01))
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=10, threshold=False: [('3', 32.0)])
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    result = ocr.read_numeric(np.full((100, 100), 255, np.uint8))
    assert result['value'] is None
    assert result['suggested'] == '3'
    assert result['status'] == 'review'
'''

if 'def test_card_outline_accepts_ratio_and_faded_colour_variants' not in t:
    t += r'''

@pytest.mark.parametrize('variant', ['wide-card', 'grayscale-print'])
def test_card_outline_accepts_ratio_and_faded_colour_variants(variant):
    image = synthetic_photo('mcq')
    if variant == 'wide-card':
        image = cv2.resize(image, (round(image.shape[1] * 1.25), image.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cards, _, diagnostics = scan_image(image, 'mcq')
    assert diagnostics['cards_accepted'] == 4, diagnostics
    assert {card['id']: card['value'] for card in cards} == {1:'C', 2:'A', 3:'C', 4:'B'}


def test_numeric_ocr_keeps_faint_pen_strokes():
    answer = np.full((448, 1450), 255, dtype=np.uint8)
    # A low-contrast, pen-like 4 rather than the bold generated test font.
    cv2.line(answer, (700, 120), (760, 40), (155, 155, 155), 5, cv2.LINE_AA)
    cv2.line(answer, (760, 40), (760, 160), (155, 155, 155), 5, cv2.LINE_AA)
    cv2.line(answer, (700, 115), (800, 115), (155, 155, 155), 5, cv2.LINE_AA)
    result = read_numeric(answer)
    assert result['suggested'] == '4', result
'''

# Validate the complete patched sources before any file is changed.
ast.parse(v)
ast.parse(o)
ast.parse(t)
if 'def _orange_card_contours(' not in v or 'def read_numeric(' not in o:
    raise SystemExit('Patched functions are missing; no files changed.')

# All replacements are prepared and validated before any file is changed.
def atomic_write(path: Path, content: str):
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(content)
        os.chmod(temp_name, mode)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise

atomic_write(vp, v)
atomic_write(op, o)
atomic_write(tp, t)
print('Updated vision.py, ocr.py, and tests/test_end_to_end.py.')
PY

"$PYTHON" -m py_compile vision.py ocr.py tests/test_end_to_end.py
if "$PYTHON" -c 'import pytest, fitz, httpx' >/dev/null 2>&1; then
  "$PYTHON" -m pytest -q
elif "$PYTHON" -c 'import pytest, httpx' >/dev/null 2>&1; then
  echo "PyMuPDF (fitz) is absent; skipping only the optional PDF-dimension test."
  "$PYTHON" -m pytest -q -k 'not test_print_card_pdf_dimensions_and_count'
else
  echo "pytest or its TestClient dependency is unavailable; running direct scanner/OCR smoke tests instead."
  "$PYTHON" - <<'PY'
import cv2
import numpy as np
from vision import scan_image, synthetic_photo, jpeg_bytes, decode_photo
from ocr import read_numeric

mcq, _, diag = scan_image(synthetic_photo('mcq'), 'mcq')
assert diag['cards_accepted'] == 4, diag
assert {x['id']: x['value'] for x in mcq} == {1:'C', 2:'A', 3:'C', 4:'B'}
photo = decode_photo(jpeg_bytes(synthetic_photo('written'), quality=90, max_width=2800))
written, _, diag = scan_image(photo, 'written')
assert diag['cards_accepted'] == 4, diag
expected = {1:'4', 2:'3', 3:'4', 4:'4'}
observed = {x['id']: (x['value'] if x['value'] is not None else x.get('suggested')) for x in written}
assert observed == expected, [(x['id'], x['value'], x.get('suggested'), x['status']) for x in written]
assert all((x['value'] is not None and x['status'] == 'auto') or
           (x['value'] is None and x['status'] == 'review') for x in written)
wide = cv2.resize(synthetic_photo('mcq'), (3250, 1580))
wide_cards, _, diag = scan_image(wide, 'mcq')
assert diag['cards_accepted'] == 4, diag
answer = np.full((448, 1450), 255, np.uint8)
cv2.line(answer, (700,120), (760,40), 155, 5, cv2.LINE_AA)
cv2.line(answer, (760,40), (760,160), 155, 5, cv2.LINE_AA)
cv2.line(answer, (700,115), (800,115), 155, 5, cv2.LINE_AA)
assert read_numeric(answer)['suggested'] == '4'
# An uncertain OCR candidate must remain a suggestion, never an automatic grade.
import ocr
original_ink, original_tess, original_svm = ocr._ink_roi, ocr._tesseract_candidates, ocr._svm_digit
try:
    ocr._ink_roi = lambda image: (np.full((80, 80), 255, np.uint8), 0.01)
    ocr._tesseract_candidates = lambda crop, psm=10, threshold=False: [('3', 32.0)]
    ocr._svm_digit = lambda crop: None
    uncertain = ocr.read_numeric(np.full((100, 100), 255, np.uint8))
    assert uncertain['value'] is None and uncertain['suggested'] == '3' and uncertain['status'] == 'review'
finally:
    ocr._ink_roi, ocr._tesseract_candidates, ocr._svm_digit = original_ink, original_tess, original_svm
print('All direct scanner/OCR smoke tests passed.')
PY
fi

PATCH_STARTED=0
rm -rf "$ROLLBACK_DIR"
trap - EXIT
echo "SUCCESS: patch applied and checks passed."
echo "Backup: $BACKUP"
