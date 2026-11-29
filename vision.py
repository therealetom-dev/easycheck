"""Four-card-ready ArUco image scanning. No network/model downloads are needed."""
from __future__ import annotations

# EASYCHECK_NATIVE_PHOTOCROP_V4
import io
import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from cards import (W, H, BORDER, HEADER, DICT, MARKER_X, MARKER_Y,
                   MARKER_SIZE, BUBBLES, BUBBLE_R, render_card)
from ocr import read_numeric_batch

PARAM=cv2.aruco.DetectorParameters()
PARAM.minMarkerPerimeterRate=0.008  # Small marker on high-resolution phone photos.
PARAM.maxMarkerPerimeterRate=4.0
PARAM.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
PARAM.cornerRefinementWinSize=5
PARAM.adaptiveThreshWinSizeMin=3
PARAM.adaptiveThreshWinSizeMax=31
PARAM.adaptiveThreshWinSizeStep=4
DETECTOR=cv2.aruco.ArucoDetector(DICT,PARAM)


class PhotoError(ValueError):
    pass


def decode_photo(raw: bytes) -> np.ndarray:
    if not raw:
        raise PhotoError('The uploaded image is empty.')
    try:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        pil=Image.open(io.BytesIO(raw))
        # JPEG draft can reduce decode size before a 48 MP phone image is
        # materialised, important on free hosts with limited RAM.
        if max(pil.size)>3600:
            try:
                pil.draft('RGB',(3600,3600))
            except (ValueError, OSError):
                pass
        pil=ImageOps.exif_transpose(pil)
        if pil.width*pil.height > 40_000_000:
            # Avoid memory exhaustion from extremely large phone photos.
            scale=math.sqrt(10_000_000/(pil.width*pil.height))
            pil.thumbnail((int(pil.width*scale),int(pil.height*scale)))
        pil=pil.convert('RGB')
        arr=np.asarray(pil)
        if max(pil.size)>3600 or pil.width*pil.height>10_000_000:
            scale=min(3600/max(pil.size),math.sqrt(10_000_000/(pil.width*pil.height)))
            arr=cv2.resize(arr,(max(1,round(pil.width*scale)),max(1,round(pil.height*scale))),
                           interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(arr,cv2.COLOR_RGB2BGR)
    except (ValueError,OSError,TypeError) as e:
        raise PhotoError('Cannot read this photo. Please use JPEG, PNG or a supported HEIC photo.') from e


def jpeg_bytes(img: np.ndarray, quality=83, max_width=1200) -> bytes:
    h,w=img.shape[:2]
    if max_width is not None and w>max_width:
        img=cv2.resize(img,(max_width,round(h*max_width/w)),interpolation=cv2.INTER_AREA)
    ok,out=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:
        raise PhotoError('Could not encode scan preview.')
    return out.tobytes()


def _find_markers(gray: np.ndarray):
    """Detect markers on the original image, merging a CLAHE rescue pass."""
    corners, ids, _ = DETECTOR.detectMarkers(gray)
    if ids is not None and len({int(v) for v in ids.flatten()}) >= 4:
        return corners, ids

    # A partially successful first pass can still miss cards under shadows.
    # Search a normalized copy only when fewer than the four demo cards appear.
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    extra_corners, extra_ids, _ = DETECTOR.detectMarkers(enhanced)
    if extra_ids is None:
        return corners, ids
    merged = {}
    for corner, marker_id in zip(corners or [], (ids.flatten() if ids is not None else [])):
        marker_id = int(marker_id)
        merged[marker_id] = (corner, float(cv2.arcLength(corner, True)))
    for corner, marker_id in zip(extra_corners, extra_ids.flatten()):
        marker_id = int(marker_id)
        perimeter = float(cv2.arcLength(corner, True))
        if marker_id not in merged or perimeter > merged[marker_id][1]:
            merged[marker_id] = (corner, perimeter)
    ordered_ids = sorted(merged)
    return ([merged[i][0] for i in ordered_ids],
            np.asarray(ordered_ids, dtype=np.int32).reshape(-1, 1))

def _bubble_scores(card: np.ndarray):
    gray=cv2.cvtColor(card,cv2.COLOR_BGR2GRAY)
    # The ArUco marker is only 13.2 mm wide, so its perspective transform
    # can drift slightly at the far side of the 15 cm card. Independently
    # locate each printed bubble before measuring its interior.
    region=cv2.medianBlur(gray[37:195,650:1430],5)
    circles=cv2.HoughCircles(region,cv2.HOUGH_GRADIENT,dp=1.2,
        minDist=120,param1=105,param2=27,minRadius=34,maxRadius=77)
    located={}
    if circles is not None:
        for cx,cy,rad in circles[0]:
            x,y=float(cx+650),float(cy+37)
            distances=[abs(x-bx)+abs(y-by)*0.5 for bx,by in BUBBLES]
            idx=int(np.argmin(distances))
            if distances[idx]<95 and (idx not in located or distances[idx]<located[idx][3]):
                located[idx]=(round(x),round(y),round(rad),distances[idx])
    if len(located)<4:
        return None,0,[],"review","Could not confidently locate all four printed MCQ circles. Take a closer photo."
    scores=[]
    for i in range(4):
        x,y,rad,_=located[i]
        radius=max(10,round(rad*0.66))
        roi=gray[y-radius:y+radius+1,x-radius:x+radius+1]
        if roi.shape!=(2*radius+1,2*radius+1):
            return None,0,[],"review","One MCQ bubble is clipped by the image."
        yy,xx=np.ogrid[-radius:radius+1,-radius:radius+1]
        interior=(xx*xx+yy*yy)<(radius-2)**2
        px=roi[interior]
        background=float(np.percentile(px,85))
        cutoff=min(224.0,background-25.0)
        scores.append(round(float(np.mean(px<cutoff)),4))
    sorted_scores=sorted(scores,reverse=True)
    top_idx=int(np.argmax(scores))
    top,runner=sorted_scores[:2]
    if top>=0.043 and top-runner>=0.027 and (runner<0.065 or top>=1.9*runner):
        return 'ABCD'[top_idx],round(min(99,max(55,(top-runner)*280+55))),scores,'auto','Bubble mark detected.'
    if top<0.043:
        return None,0,scores,'review','No clearly filled bubble. Shade one white circle.'
    return None,0,scores,'review','Marks are ambiguous or multiple circles appear selected.'


def _orange_match(card: np.ndarray) -> float:
    sample=card[30:170,215:675]
    hsv=cv2.cvtColor(sample,cv2.COLOR_BGR2HSV)
    # Broad tolerance accommodates lighting/cheap printers without treating white as orange.
    good=(hsv[:,:,0]>=1)&(hsv[:,:,0]<=32)&(hsv[:,:,1]>=42)&(hsv[:,:,2]>=45)
    return float(np.mean(good))






def scan_image(img: np.ndarray, mode: str):
    """Scan EasyCheck cards using the marker-anchored layout homography.

    Written-answer fields are perspective-cropped directly from the source photo
    at natural resolution. The app does not impose a photographed-card ratio.
    """
    started = time.perf_counter()
    if mode not in ('mcq', 'written'):
        raise ValueError('Unknown question type.')
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise PhotoError('Image is empty or has an unsupported pixel format.')

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    marker_started = time.perf_counter()
    corners, ids = _find_markers(gray)
    marker_ms = (time.perf_counter() - marker_started) * 1000.0
    overlay = img.copy()
    if ids is None or len(ids) == 0:
        return [], overlay, {'markers_found': 0, 'cards_accepted': 0,
                             'notes': ['No readable EasyCheck marker was found. Move closer, hold the camera steady, and keep the marker visible.'],
                             'timings_ms': {'marker_detection': round(marker_ms, 1),
                                            'total': round((time.perf_counter()-started)*1000, 1)}}

    # Canonical marker corners -> photographed marker corners. This uses the
    # card's known printed layout and naturally handles arbitrary camera angle,
    # rotation and apparent width/height ratio without a ratio rejection gate.
    marker_template = np.float32([
        [MARKER_X, MARKER_Y],
        [MARKER_X + MARKER_SIZE, MARKER_Y],
        [MARKER_X + MARKER_SIZE, MARKER_Y + MARKER_SIZE],
        [MARKER_X, MARKER_Y + MARKER_SIZE],
    ])
    card_template = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    frame_quad = np.float32([[0, 0], [img.shape[1] - 1, 0],
                             [img.shape[1] - 1, img.shape[0] - 1],
                             [0, img.shape[0] - 1]])

    if mode == 'written':
        target_rect = (BORDER + 5, HEADER + 17, W - BORDER - 5, H - BORDER - 15)
    else:
        # A full canonical card is needed by the calibrated four-bubble reader.
        target_rect = (0, 0, W - 1, H - 1)

    prepared = []
    notes = []
    crop_encode_ms = 0.0
    geometry_started = time.perf_counter()
    marker_records = []
    # Deduplicate repeated decodes by printed ID before doing any warping/OCR.
    for marker_pts, raw_id in zip(corners, ids.flatten()):
        sid = int(raw_id) + 1
        pts = marker_pts.reshape(4, 2).astype(np.float32)
        top_len = float(np.linalg.norm(pts[1] - pts[0]))
        left_len = float(np.linalg.norm(pts[3] - pts[0]))
        marker_pixels = math.sqrt(max(0.0, top_len * left_len))
        if marker_pixels < 12:
            notes.append(f'ID {sid}: marker is too small or blurred for reliable card geometry ({marker_pixels:.0f} px).')
            continue
        record = (sid, pts, marker_pixels)
        old = next((i for i, item in enumerate(marker_records) if item[0] == sid), None)
        if old is None:
            marker_records.append(record)
        elif marker_pixels > marker_records[old][2]:
            marker_records[old] = record

    for sid, pts, marker_pixels in marker_records:
        try:
            card_to_photo = cv2.getPerspectiveTransform(marker_template, pts)
            if not np.isfinite(card_to_photo).all() or abs(float(np.linalg.det(card_to_photo))) < 1e-12:
                notes.append(f'ID {sid}: marker geometry was unstable; move closer and keep the card flat.')
                continue
            full_card = cv2.perspectiveTransform(card_template.reshape(1, 4, 2), card_to_photo)[0]
            if not np.isfinite(full_card).all() or not cv2.isContourConvex(full_card.astype(np.float32)):
                notes.append(f'ID {sid}: could not project the card boundary reliably.')
                continue
        except cv2.error:
            notes.append(f'ID {sid}: marker perspective correction failed.')
            continue

        x, y = int(round(full_card[0, 0])), int(round(full_card[0, 1]))
        if mode == 'written':
            crop, answer_quad, visible = _rectified_region(img, card_to_photo, target_rect, frame_quad)
            if crop is None:
                notes.append(f'ID {sid}: the written-answer area is partly outside the photo ({visible:.0%} visible). Keep the answer box in frame.')
                continue
            prepared.append({'id': sid, 'crop': crop, 'answer_quad': answer_quad,
                             'marker_pixels': marker_pixels, 'full_card': full_card,
                             'label_xy': (x, y)})
        else:
            try:
                photo_to_card = np.linalg.inv(card_to_photo)
            except np.linalg.LinAlgError:
                notes.append(f'ID {sid}: marker perspective correction failed.')
                continue
            card = cv2.warpPerspective(img, photo_to_card, (W, H),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(255, 255, 255))
            value, confidence, scores, status, note = _bubble_scores(card)
            # Store the bubble strip as a direct natural-resolution crop too;
            # the canonical full-card warp is used only for bubble measurement.
            crop, _, crop_visible = _rectified_region(
                img, card_to_photo, (700, 0, 1375, 200), frame_quad
            )
            if crop is None:
                crop = card[0:200, 700:1375].copy()
            try:
                crop_encode_started = time.perf_counter()
                crop_bytes = jpeg_bytes(crop, quality=90, max_width=None)
                crop_encode_ms += (time.perf_counter() - crop_encode_started) * 1000.0
            except PhotoError:
                notes.append(f'ID {sid}: could not encode the answer crop.')
                continue
            prepared.append({'id': sid, 'value': value, 'status': status,
                             'confidence': confidence, 'note': note, 'scores': scores,
                             'crop_bytes': crop_bytes, 'crop_width': crop.shape[1],
                             'crop_height': crop.shape[0], 'marker_pixels': marker_pixels,
                             'full_card': full_card, 'label_xy': (x, y)})
        cv2.polylines(overlay, [full_card.astype(np.int32)], True, (22, 180, 18),
                      max(2, round(img.shape[1] / 1400)))

    geometry_ms = (time.perf_counter() - geometry_started) * 1000.0
    ocr_ms = 0.0
    encode_ms = 0.0
    if mode == 'written' and prepared:
        ocr_started = time.perf_counter()
        answers = read_numeric_batch([(item['id'], item['crop']) for item in prepared], max_workers=2)
        ocr_ms = (time.perf_counter() - ocr_started) * 1000.0
        encode_started = time.perf_counter()
        if len(answers) != len(prepared):
            raise PhotoError('OCR batch returned an incomplete result set.')
        for item, result in zip(prepared, answers):
            evidence = result.get('evidence', {})
            if evidence.get('card_id') != item['id']:
                raise PhotoError(
                    f'OCR provenance mismatch for card {item["id"]}; result was not attached.'
                )
            item.update({'value': result['value'], 'suggested': result['suggested'],
                         'status': result['status'], 'confidence': result['confidence'],
                         'note': result['note'], 'method': result['method'],
                         'evidence': evidence,
                         'evidence_summary': result.get('evidence_summary', '')})
            # This is an actual answer-field crop from the photographed card.
            # Keep its natural rectified pixel dimensions; only the browser's
            # display layout scales it to fit the screen.
            item['crop_bytes'] = jpeg_bytes(item['crop'], quality=91, max_width=None)
            item['crop_width'] = int(item['crop'].shape[1])
            item['crop_height'] = int(item['crop'].shape[0])
            item.pop('crop', None)
        crop_encode_ms += (time.perf_counter() - encode_started) * 1000.0

    for item in prepared:
        sid = item['id']
        x, y = item['label_xy']
        label = f"ID {sid}: {item['value'] if item['value'] is not None else 'REVIEW'}"
        cv2.putText(overlay, label, (max(0, x), max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(.65, img.shape[1] / 3500),
                    (20, 150, 20), max(2, round(img.shape[1] / 1700)), cv2.LINE_AA)

    cards = []
    for item in prepared:
        item.pop('full_card', None)
        item.pop('label_xy', None)
        item.pop('answer_quad', None)
        item.pop('marker_pixels', None)
        cards.append(item)
    cards.sort(key=lambda value: value['id'])
    if not cards and not notes:
        notes = ['Markers were decoded, but no complete answer region could be extracted.']
    total_ms = (time.perf_counter() - started) * 1000.0
    return cards, overlay, {
        'markers_found': len(ids), 'cards_accepted': len(cards), 'notes': notes,
        'timings_ms': {'marker_detection': round(marker_ms, 1),
                       'card_geometry_and_crop': round(geometry_ms, 1),
                       'ocr': round(ocr_ms, 1), 'crop_encoding': round(crop_encode_ms, 1),
                       'total': round(total_ms, 1)},
    }

def synthetic_photo(mode: str) -> np.ndarray:
    """Synthetic test image, passed through the same real detection and OCR code."""
    if mode not in ('written','mcq'):
        raise ValueError('Unknown mode')
    out=np.full((1580,2600,3),(199,207,215),np.uint8)
    choices=['C','A','C','B']
    answers=['4','3','4','4']
    positions=[(95,100),(1385,105),(105,855),(1390,850)]
    for i in range(4):
        card=render_card(i+1,choice=choices[i] if mode=='mcq' else None,
                         written=answers[i] if mode=='written' else None)
        rgb=np.array(card)
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        w=1120;h=520
        xpos,ypos=positions[i]
        # Small reproducible trapezoid distortions, but no cards overlap.
        dst=np.float32([[xpos+12,ypos+6],[xpos+w-15,ypos+10],
                        [xpos+w+0,ypos+h-12],[xpos+0,ypos+h+4]])
        hom=cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,H],[0,H]]),dst)
        warped=cv2.warpPerspective(bgr,hom,(out.shape[1],out.shape[0]),borderValue=(0,0,0))
        mask=cv2.warpPerspective(np.full((H,W),255,np.uint8),hom,
                                 (out.shape[1],out.shape[0]))
        out[mask>30]=warped[mask>30]
    return out

def _rectified_region(img: np.ndarray, card_to_photo: np.ndarray,
                      rect: tuple[int, int, int, int], frame_quad: np.ndarray):
    """Perspective-crop a template region at its natural photographed resolution.

    The returned pixels are only the requested region; unlike the legacy code,
    this does not first resize every card to the fixed 1500x700 reference raster.
    """
    x1, y1, x2, y2 = rect
    source = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    projected = cv2.perspectiveTransform(source.reshape(1, 4, 2), card_to_photo)[0]
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected.astype(np.float32)):
        return None, projected, 0.0
    area = abs(float(cv2.contourArea(projected.astype(np.float32))))
    if area < 100:
        return None, projected, 0.0
    try:
        visible_area, _ = cv2.intersectConvexConvex(projected.astype(np.float32), frame_quad)
    except cv2.error:
        return None, projected, 0.0
    visible_fraction = float(visible_area) / max(area, 1.0)
    if visible_fraction < 0.985:
        return None, projected, visible_fraction

    template_w = float(x2 - x1)
    template_h = float(y2 - y1)
    scale = math.sqrt(area / max(1.0, template_w * template_h))
    out_w = max(1, int(round(template_w * scale)))
    out_h = max(1, int(round(template_h * scale)))
    # Bound memory for extreme close-ups, without ever upscaling a small card.
    cap = min(3600.0 / out_w, 1800.0 / out_h, 1.0)
    if cap < 1.0:
        out_w = max(1, int(round(out_w * cap)))
        out_h = max(1, int(round(out_h * cap)))
    destination = np.float32([[0, 0], [out_w - 1, 0],
                              [out_w - 1, out_h - 1], [0, out_h - 1]])
    photo_to_region = cv2.getPerspectiveTransform(projected.astype(np.float32), destination)
    region = cv2.warpPerspective(img, photo_to_region, (out_w, out_h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
    return region, projected, visible_fraction
