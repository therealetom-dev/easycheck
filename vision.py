"""Four-card-ready ArUco image scanning. No network/model downloads are needed."""
from __future__ import annotations
import io
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from cards import (W, H, BORDER, HEADER, DICT, MARKER_X, MARKER_Y,
                   MARKER_SIZE, BUBBLES, BUBBLE_R, render_card)
from ocr import read_numeric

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
    if w>max_width:
        img=cv2.resize(img,(max_width,round(h*max_width/w)),interpolation=cv2.INTER_AREA)
    ok,out=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:
        raise PhotoError('Could not encode scan preview.')
    return out.tobytes()


def _find_markers(gray: np.ndarray):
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


def _orange_card_contours(img: np.ndarray):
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
