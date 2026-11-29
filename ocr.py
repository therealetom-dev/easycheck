"""Conservative handwriting OCR for the one-digit demo question.

The output is never silently treated as correct if the recognition evidence is weak.
Tesseract is bundled in deployment. Optional compact SVM (trained on real handwritten
scikit-learn digits dataset) can independently cross-check it.
"""
from __future__ import annotations
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# EASYCHECK_FASTOCR_V4
os.environ['OMP_THREAD_LIMIT'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

ROOT = Path(__file__).resolve().parent
_MODEL = None
_TESSERACT = shutil.which('tesseract')


def _get_svm():
    global _MODEL
    if _MODEL is None and (ROOT/'assets'/'digits_svm.xml').is_file():
        _MODEL = cv2.ml.SVM_load(str(ROOT/'assets'/'digits_svm.xml'))
    return _MODEL


def _ink_roi(image: np.ndarray):
    """Return a tight, padded grayscale glyph crop and its ink density."""
    if image is None or image.size == 0:
        return None, 0.0
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        return None, 0.0
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    # The caller already supplies the actual answer-field crop. Do not remove
    # arbitrary fixed margins: valid handwriting may be close to any edge.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    sigma = max(10.0, min(22.0, min(gray.shape[:2]) / 18.0))
    background = cv2.GaussianBlur(blurred, (0, 0), sigma)
    corrected = cv2.divide(blurred, np.maximum(background, 1), scale=255)

    block = min(41, min(corrected.shape) // 2 * 2 - 1)
    if block < 3:
        return None, 0.0
    threshold = cv2.adaptiveThreshold(
        corrected, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, 9
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(threshold, 8)
    if count <= 1:
        return None, 0.0

    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = (areas >= 7) & (widths >= 2) & (heights >= 3)
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = valid.astype(np.uint8)
    selected = keep[labels]
    ys, xs = np.where(selected != 0)
    if len(xs) < 24:
        return None, 0.0

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad = max(12, round(min(gray.shape[:2]) * 0.035))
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


def _tesseract_candidates(crop: np.ndarray, psm: int = 8, threshold: bool = True):
    """Run one OCR observation and return [(text, raw_confidence), ...].

    Confidence is Tesseract's raw engine score, not a calibrated probability.
    Engine errors are allowed to reach the per-card wrapper, where they are
    recorded against the correct card instead of being silently discarded.
    """
    if _TESSERACT is None:
        raise RuntimeError('Tesseract executable is unavailable')
    import pytesseract
    from PIL import Image

    image = np.asarray(crop, dtype=np.uint8)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2 or image.size == 0:
        raise ValueError('OCR input is not a non-empty grayscale image')

    # Upscale only small glyphs. Large, photo-scale glyphs are never reduced.
    if image.shape[0] < 180:
        factor = min(1.5, 180.0 / max(1, image.shape[0]))
        image = cv2.resize(
            image,
            (max(1, round(image.shape[1] * factor)),
             max(1, round(image.shape[0] * factor))),
            interpolation=cv2.INTER_CUBIC,
        )
    border = max(18, round(min(image.shape[:2]) * 0.12))
    image = cv2.copyMakeBorder(
        image, border, border, border, border,
        cv2.BORDER_CONSTANT, value=255,
    )
    if threshold:
        _, image = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    config = (
        f'--oem 1 --psm {int(psm)} '
        '-c tessedit_char_whitelist=0123456789 '
        '-c classify_bln_numeric_mode=1'
    )
    data = pytesseract.image_to_data(
        Image.fromarray(image),
        output_type=pytesseract.Output.DICT,
        config=config,
        timeout=2.0,
    )
    candidates = []
    for word, conf in zip(data.get('text', []), data.get('conf', [])):
        cleaned = re.sub(r'[^0-9]', '', str(word).strip())
        if not cleaned or len(cleaned) > 3:
            continue
        try:
            confidence = float(conf)
        except (TypeError, ValueError):
            continue
        if confidence >= 0:
            candidates.append((cleaned, confidence))
    return candidates

def read_numeric(answer_image: np.ndarray):
    """Single-answer compatibility wrapper around the ID-aware batch path."""
    return read_numeric_batch([answer_image], max_workers=1)[0]

def _observe_tesseract(crop: np.ndarray, psm: int, threshold: bool):
    started = time.perf_counter()
    try:
        candidates = _tesseract_candidates(crop, psm, threshold)
        best = _best(candidates)
        error = None
    except Exception as exc:
        candidates = []
        best = None
        # Avoid logging raw exception text; type identifies timeout/configuration
        # failures without leaking paths or image metadata into the API.
        error = type(exc).__name__
    return {
        'psm': int(psm),
        'preprocess': 'otsu' if threshold else 'grayscale',
        'candidates': [
            {'text': text, 'confidence_raw': round(float(conf), 2)}
            for text, conf in candidates
        ],
        'best': ({'text': best[0], 'confidence_raw': round(float(best[1]), 2)}
                 if best else None),
        'elapsed_ms': round((time.perf_counter() - started) * 1000.0, 1),
        'error': error,
    }

def _best(candidates):
    return max(candidates, key=lambda item: item[1]) if candidates else None

def _review(suggestion, method='low-confidence OCR', evidence=None):
    result = {
        'value': None,
        'suggested': suggestion,
        'status': 'review',
        'confidence': 0,
        'method': method,
        'note': ('Tesseract and the auxiliary digit classifier disagree; verify the suggested reading.'
                 if method == 'classifier disagreement'
                 else 'Possible reading shown for teacher verification; recognition evidence was insufficient.'),
    }
    if evidence is not None:
        result['evidence'] = evidence
        result['evidence_summary'] = evidence.get('summary', '')
    return result

def _auto(value, confidence, method, evidence=None):
    result = {
        'value': value,
        'suggested': value,
        'status': 'auto',
        'confidence': min(99, max(0, round(confidence))),
        'method': method,
        'note': 'Computer reading: verify if the handwriting is ambiguous.',
    }
    if evidence is not None:
        result['evidence'] = evidence
        result['evidence_summary'] = evidence.get('summary', '')
    return result

def _normalise_batch_entry(entry, index):
    """Accept ndarray items or (card_id, ndarray) pairs without losing identity."""
    if (isinstance(entry, tuple) and len(entry) == 2
            and isinstance(entry[0], (int, str))):
        return entry[0], entry[1]
    return None, entry

def _make_evidence(card_id, crop, density, svm_value, observations, decision, svm_error=None):
    parts = []
    for observation in observations:
        best = observation.get('best')
        if best:
            parts.append(
                f"PSM{observation['psm']}/{observation['preprocess']}="
                f"{best['text']} ({best['confidence_raw']:.0f})"
            )
        elif observation.get('error'):
            parts.append(f"PSM{observation['psm']} error={observation['error']}")
        else:
            parts.append(f"PSM{observation['psm']}=no candidate")
    parts.append(f'SVM={svm_value if svm_value is not None else "unavailable"}')
    parts.append(f'decision={decision}')
    return {
        'card_id': card_id,
        'glyph_crop_shape': [int(crop.shape[0]), int(crop.shape[1])],
        'ink_density': round(float(density), 6),
        'svm_prediction': svm_value,
        'svm_error': svm_error,
        'svm_training_domain': 'scikit-learn 8x8 digits; not calibrated on EasyCheck camera crops',
        'tesseract_observations': observations,
        'independence_note': (
            'Different Tesseract PSM/preprocessing runs are correlated observations '
            'from the same engine, not independent recognition models; they cannot '
            'authorize automatic grading without SVM agreement. The SVM is a separate '
            'classifier but is not calibrated on real EasyCheck photos.'
        ),
        'decision': decision,
        'summary': '; '.join(parts),
    }

def read_numeric_batch(answer_images: Iterable[np.ndarray], max_workers: int = 2):
    """Recognize a batch, preserving card IDs and all evidence in input order.

    Tesseract runs in one reusable bounded executor. Fast single-pass acceptance
    requires the SVM to agree; ambiguous inputs receive alternate segmentation
    observations. SVM/Tesseract disagreement always remains teacher review.
    """
    entries = list(answer_images)
    if not entries:
        return []

    prepared = []
    results = [None] * len(entries)
    for index, entry in enumerate(entries):
        card_id, image = _normalise_batch_entry(entry, index)
        glyph, density = _ink_roi(image)
        if glyph is None:
            evidence = {
                'card_id': card_id,
                'glyph_crop_shape': None,
                'ink_density': round(float(density), 6),
                'svm_prediction': None,
                'svm_training_domain': 'scikit-learn 8x8 digits; not calibrated on EasyCheck camera crops',
                'tesseract_observations': [],
                'independence_note': 'No glyph was extracted; no model evidence is available.',
                'decision': 'no ink detected',
                'summary': 'No usable ink region; review required.',
            }
            results[index] = _review(None, 'no-ink', evidence)
            continue
        try:
            svm_value = _svm_digit(glyph)
        except Exception as exc:
            svm_value = None
            svm_error = type(exc).__name__
        else:
            svm_error = None
            if svm_value is None and _get_svm() is None:
                svm_error = 'model_unavailable'
        prepared.append({
            'index': index,
            'card_id': card_id,
            'crop': glyph,
            'density': density,
            'svm': svm_value,
            'svm_error': svm_error,
            'observations': [],
        })

    if not prepared:
        return results

    workers = max(1, min(2, int(max_workers), len(prepared)))

    def run_jobs(pool, jobs):
        if not jobs:
            return {}
        pairs = list(pool.map(lambda job: (job[0], _observe_tesseract(
            prepared_by_index[job[0]]['crop'], job[1], job[2]
        )), jobs))
        return dict(pairs)

    prepared_by_index = {item['index']: item for item in prepared}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Pass 1: fast single-line OCR on an Otsu-normalised glyph.
        primary = run_jobs(pool, [(item['index'], 8, True) for item in prepared])
        unresolved = []
        for item in prepared:
            observation = primary[item['index']]
            item['observations'].append(observation)
            best = observation.get('best')
            if best and item['svm'] == best['text'] and best['confidence_raw'] >= 45:
                evidence = _make_evidence(
                    item['card_id'], item['crop'], item['density'], item['svm'],
                    item['observations'], 'accepted: Tesseract and SVM agree', item['svm_error'],
                )
                results[item['index']] = _auto(
                    best['text'], best['confidence_raw'], 'Tesseract + digit model', evidence
                )
            else:
                unresolved.append(item['index'])

        # Pass 2: alternate raw segmentation, only for unresolved answers.
        secondary = run_jobs(pool, [(i, 13, True) for i in unresolved])
        unresolved_again = []
        for index in unresolved:
            item = prepared_by_index[index]
            observation = secondary[index]
            item['observations'].append(observation)
            first = item['observations'][0].get('best')
            second = observation.get('best')
            svm_value = item['svm']
            if first and second and first['text'] == second['text']:
                chosen = first['text']
                confidence = min(first['confidence_raw'], second['confidence_raw'])
                if confidence >= 55 and svm_value == chosen:
                    # Repeated segmentation is not independent model evidence;
                    # it is reported explicitly as same-engine corroboration.
                    evidence = _make_evidence(
                        item['card_id'], item['crop'], item['density'], svm_value,
                        item['observations'], 'accepted: Tesseract/SVM agreement with segmentation corroboration', item['svm_error'],
                    )
                    results[index] = _auto(chosen, confidence,
                                           'Tesseract + digit model (multi-PSM)', evidence)
                elif svm_value == chosen and confidence >= 45:
                    evidence = _make_evidence(
                        item['card_id'], item['crop'], item['density'], svm_value,
                        item['observations'], 'accepted: Tesseract and SVM agree', item['svm_error'],
                    )
                    results[index] = _auto(chosen, confidence,
                                           'Tesseract + digit model', evidence)
                else:
                    unresolved_again.append(index)
            else:
                unresolved_again.append(index)

        # Pass 3: single-character grayscale fallback for remaining ambiguity.
        fallback = run_jobs(pool, [(i, 10, False) for i in unresolved_again])
        for index in unresolved_again:
            item = prepared_by_index[index]
            item['observations'].append(fallback[index])
            svm_value = item['svm']
            observed = [obs.get('best') for obs in item['observations']]
            observed = [x for x in observed if x is not None]
            counts = {}
            for candidate in observed:
                counts.setdefault(candidate['text'], []).append(candidate['confidence_raw'])
            chosen = max(
                counts,
                key=lambda value: (len(counts[value]), max(counts[value])),
            ) if counts else None
            if chosen is None:
                suggestion = svm_value
                decision = 'no Tesseract candidate; SVM suggestion only' if svm_value else 'unreadable'
                evidence = _make_evidence(
                    item['card_id'], item['crop'], item['density'], svm_value,
                    item['observations'], decision, item['svm_error'],
                )
                results[index] = _review(
                    suggestion, 'digit-model suggestion' if svm_value else 'unreadable', evidence
                )
                continue

            agreeing = counts[chosen]
            confidence = min(agreeing)
            if svm_value == chosen and confidence >= 45:
                decision = 'accepted: Tesseract and SVM agree after fallback'
                evidence = _make_evidence(
                    item['card_id'], item['crop'], item['density'], svm_value,
                    item['observations'], decision, item['svm_error'],
                )
                results[index] = _auto(chosen, confidence, 'Tesseract + digit model', evidence)
            else:
                disagreement = svm_value is not None and svm_value != chosen
                decision = ('review: Tesseract/SVM disagreement' if disagreement
                            else 'review: insufficient or inconsistent Tesseract evidence')
                evidence = _make_evidence(
                    item['card_id'], item['crop'], item['density'], svm_value,
                    item['observations'], decision, item['svm_error'],
                )
                results[index] = _review(
                    chosen, 'classifier disagreement' if disagreement else 'low-confidence OCR', evidence
                )

    # Keep outputs aligned to original input positions, not marker detection order
    # or the sorted card display order. The evidence contains the explicit ID.
    for index, result in enumerate(results):
        if result is None:
            card_id, _ = _normalise_batch_entry(entries[index], index)
            results[index] = _review(None, 'internal OCR result missing', {
                'card_id': card_id,
                'decision': 'internal result missing',
                'summary': 'No OCR result was produced for this card; review required.',
            })
    return results
