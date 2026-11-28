"""Conservative handwriting OCR for the one-digit demo question.

The output is never silently treated as correct if the recognition evidence is weak.
Tesseract is bundled in deployment. Optional compact SVM (trained on real handwritten
scikit-learn digits dataset) can independently cross-check it.
"""
from __future__ import annotations
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
_MODEL = None


def _get_svm():
    global _MODEL
    if _MODEL is None and (ROOT/'assets'/'digits_svm.xml').is_file():
        _MODEL = cv2.ml.SVM_load(str(ROOT/'assets'/'digits_svm.xml'))
    return _MODEL


def _ink_roi(image: np.ndarray):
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

def _svm_digit(crop: np.ndarray):
    svm = _get_svm()
    if svm is None:
        return None
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    components = []
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area>25 and w>2 and h>3:
            components.append((x,y,w,h,area))
    if not components:
        return None
    # A single 8x8 model is only appropriate for a single symbol.
    left=min(x for x,_,_,_,_ in components)
    top=min(y for _,y,_,_,_ in components)
    right=max(x+w for x,y,w,h,area in components)
    bottom=max(y+h for x,y,w,h,area in components)
    bw,bh=right-left,bottom-top
    if bw<5 or bh<7 or bw>bh*1.8:
        return None
    cut = mask[top:bottom,left:right]
    # Mimic the 8x8 handwritten-digit dataset's centred 6x6 glyph shape.
    target=np.zeros((32,32),np.uint8)
    scale=min(23/max(1,bw),23/max(1,bh))
    shape=(max(1,round(bw*scale)),max(1,round(bh*scale)))
    res=cv2.resize(cut,shape,interpolation=cv2.INTER_AREA)
    target[(32-shape[1])//2:(32-shape[1])//2+shape[1],(32-shape[0])//2:(32-shape[0])//2+shape[0]]=res
    small = cv2.resize(target,(8,8),interpolation=cv2.INTER_AREA).astype(np.float32)
    feat = ((small/255.0)*16.0).reshape(1,-1)
    _,pred=svm.predict(feat)
    return str(int(pred[0][0]))


def _tesseract_candidates(crop: np.ndarray, psm: int = 10, threshold: bool = False):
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

def read_numeric(answer_image: np.ndarray):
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

