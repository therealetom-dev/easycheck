"""Run with: python -m pytest -q (no browser required)."""
from __future__ import annotations
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import server
from cards import render_card, pdf_bytes, W,H
from vision import scan_image, synthetic_photo, jpeg_bytes, decode_photo
from ocr import read_numeric


def token(t):
    return {'Authorization':'Bearer '+t}


@pytest.fixture
def client():
    c=TestClient(server.app)
    c.post('/api/reset',json={'pin':'042826'})
    yield c
    c.post('/api/reset',json={'pin':'042826'})


def roles(c):
    o=c.post('/api/claim',json={'role':'output'})
    assert o.status_code==200,o.text
    ot=o.json()['token']
    s=c.get('/api/state',headers=token(ot)).json()
    p=c.post('/api/claim',json={'role':'scanner','code':s['code']})
    assert p.status_code==200,p.text
    return ot,p.json()['token']


def test_print_card_pdf_dimensions_and_count():
    fitz = pytest.importorskip('fitz')
    raw=pdf_bytes(4)
    pdf=fitz.open(stream=raw,filetype='pdf')
    assert len(pdf)==2
    # The card is 150x70mm as designed and appears within A4 margins.
    for i in range(4):
        img=render_card(i+1)
        assert img.size==(1500,700)
    assert raw.startswith(b'%PDF-')


def test_distinct_roles_pairing_and_reset(client):
    assert client.get('/health').json()['vision']=='aruco'
    ot,st=roles(client)
    assert client.post('/api/claim',json={'role':'output'}).status_code==409
    assert client.post('/api/claim',json={'role':'scanner','code':'BAD123'}).status_code==409
    assert client.post('/api/question',headers=token(st),json={'id':'math'}).status_code==403
    assert client.post('/api/reset',json={'pin':'bad'}).status_code==403
    assert client.post('/api/reset',headers=token(ot),json={}).status_code==200
    assert client.get('/api/state',headers=token(st)).status_code==401
    assert client.get('/api/state',headers=token(ot)).status_code==401
    assert client.get('/api/availability').json()=={'output_busy':False,'scanner_busy':False}


def test_scan_mcq_synthetic_real_engine_and_live_sync(client):
    ot,st=roles(client)
    assert client.post('/api/question',headers=token(ot),json={'id':'mcq'}).status_code==200
    before=client.get('/api/state',headers=token(st)).json()
    assert before['active']['type']=='mcq'
    assert 'answer' not in before['active']
    captured=client.post('/api/demo-scan',headers=token(st))
    assert captured.status_code==200,captured.text
    assert captured.json()['diagnostics']['cards_accepted']==4
    output=client.get('/api/state',headers=token(ot)).json()
    assert output['count']==4
    assert {x['id']:x['answer'] for x in output['results']}=={1:'C',2:'A',3:'C',4:'B'}
    assert output['summary']=={'correct':2,'incorrect':2,'review':0}
    assert client.get('/api/overlay',headers=token(st)).headers['content-type']=='image/jpeg'
    assert client.get('/api/crop/1',headers=token(ot)).headers['content-type']=='image/jpeg'
    assert client.get('/api/crop/1',headers=token(st)).status_code==403
    # Teacher manually overrides a mistaken OCR result and it updates immediately.
    r=client.post('/api/correct',headers=token(ot),json={'id':2,'answer':'C'})
    assert r.status_code==200
    output=client.get('/api/state',headers=token(ot)).json()
    assert output['summary']['correct']==3
    assert output['results'][1]['source']=='teacher correction'
    assert client.post('/api/clear-results',headers=token(ot)).status_code==200
    assert client.get('/api/state',headers=token(ot)).json()['count']==0


def test_phone_upload_math_and_question_switch(client):
    ot,st=roles(client)
    client.post('/api/question',headers=token(ot),json={'id':'math'})
    frame=synthetic_photo('written')
    raw=jpeg_bytes(frame,quality=90,max_width=2800)
    r=client.post('/api/scan',headers=token(st),files={'photo':('camera.jpg',raw,'image/jpeg')})
    assert r.status_code==200,r.text
    assert r.json()['diagnostics']['cards_accepted']==4
    out=client.get('/api/state',headers=token(ot)).json()
    assert out['count']==4
    expected = {1:'4', 2:'3', 3:'4', 4:'4'}
    assert {row['id']: (row['answer'] if row['answer'] is not None else row.get('suggested'))
            for row in out['results']} == expected
    for row in out['results']:
        if row['answer'] is None:
            assert row['status'] == 'review'
        else:
            assert row['answer'] == expected[row['id']] and row['status'] == 'auto'
    assert all(row['grade'] in ['correct','incorrect','review'] for row in out['results'])
    # Changing the question changes the scanner mode without reconnecting.
    client.post('/api/question',headers=token(ot),json={'id':'mcq'})
    assert client.get('/api/state',headers=token(st)).json()['active']['type']=='mcq'
    assert client.get('/api/state',headers=token(ot)).json()['count']==0
    client.post('/api/question',headers=token(ot),json={'id':'math'})
    assert client.get('/api/state',headers=token(ot)).json()['count']==4


def test_blank_mcq_does_not_become_false_positive():
    arr=np.asarray(render_card(1))
    frame=cv2.cvtColor(arr,cv2.COLOR_RGB2BGR)
    found,_,diag=scan_image(frame,'mcq')
    assert diag['cards_accepted']==1
    assert found[0]['value'] is None,found[0]
    assert found[0]['status']=='review'


@pytest.mark.parametrize('variant',[0,1,2,3,4])
def test_geometry_camera_variants(variant):
    original=synthetic_photo('mcq')
    if variant==0: image=original
    if variant==1: image=cv2.rotate(original,cv2.ROTATE_90_CLOCKWISE)
    if variant==2: image=cv2.rotate(original,cv2.ROTATE_180)
    if variant==3: image=cv2.convertScaleAbs(original,alpha=.63,beta=8)
    if variant==4:
        ok,data=cv2.imencode('.jpg',original,[cv2.IMWRITE_JPEG_QUALITY,60]);assert ok
        image=cv2.imdecode(data,cv2.IMREAD_COLOR)
    cards,_,info=scan_image(image,'mcq')
    assert info['cards_accepted']==4,(variant,info)
    assert {x['id']:x['value'] for x in cards}=={1:'C',2:'A',3:'C',4:'B'},(variant,[(x['id'],x['value'],x.get('scores')) for x in cards])


def test_invalid_photo_input(client):
    ot,st=roles(client)
    client.post('/api/question',headers=token(ot),json={'id':'mcq'})
    bad=client.post('/api/scan',headers=token(st),files={'photo':('garbage.jpg',b'not-an-image','image/jpeg')})
    assert bad.status_code==422
    assert 'photo' in bad.json()['detail'].lower()
    assert client.get('/api/state',headers=token(ot)).json()['count']==0


def test_low_confidence_ocr_is_never_auto_graded(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((80, 80), 255, np.uint8), 0.01))
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=10, threshold=False: [('3', 32.0)])
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    result = ocr.read_numeric(np.full((100, 100), 255, np.uint8))
    assert result['value'] is None
    assert result['suggested'] == '3'
    assert result['status'] == 'review'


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


def test_written_answer_preview_is_a_native_resolution_crop():
    from PIL import Image
    import numpy as np
    # A single full-size card should produce precisely the answer-field crop,
    # not a resized thumbnail or the entire card.
    rgb = np.asarray(render_card(2, written='3'))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cards, _, diagnostics = scan_image(bgr, 'written')
    assert diagnostics['cards_accepted'] == 1, diagnostics
    card = cards[0]
    crop = cv2.imdecode(np.frombuffer(card['crop_bytes'], np.uint8), cv2.IMREAD_COLOR)
    assert crop is not None
    assert crop.shape[0] == 448 and 1448 <= crop.shape[1] <= 1450, crop.shape
    assert (card['crop_width'], card['crop_height']) == (crop.shape[1], 448)
    # Keep the candidate visible; do not force automatic grading when the
    # independently trained generic digit model disagrees.
    assert card['value'] == '3' or card['suggested'] == '3'
    assert card['evidence']['card_id'] == 2


def test_multi_card_crop_keeps_photographed_pixel_scale():
    image = synthetic_photo('written')
    cards, _, diagnostics = scan_image(image, 'written')
    assert diagnostics['cards_accepted'] == 4, diagnostics
    for card in cards:
        crop = cv2.imdecode(np.frombuffer(card['crop_bytes'], np.uint8), cv2.IMREAD_COLOR)
        assert crop is not None
        # Each card is about 1120 px wide in this photograph; the preview must
        # not be resized to 1200 px or to the 1500 px canonical drawing raster.
        assert 850 <= crop.shape[1] <= 1150, crop.shape
        assert 250 <= crop.shape[0] <= 360, crop.shape
        assert abs(crop.shape[1] / crop.shape[0] - 1450 / 448) < 0.05


def test_camera_like_perspective_lighting_and_jpeg_scan():
    image = synthetic_photo('written')
    h, w = image.shape[:2]
    source = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    target = np.float32([[120, 90], [w - 170, 15], [w - 25, h - 90], [40, h - 35]])
    transform = cv2.getPerspectiveTransform(source, target)
    photographed = cv2.warpPerspective(image, transform, (w, h),
                                         flags=cv2.INTER_LINEAR, borderValue=(190, 190, 190))
    yy, xx = np.mgrid[0:h, 0:w]
    illumination = (0.76 + 0.24 * (xx / w)) * (0.92 + 0.08 * (yy / h))
    photographed = np.clip(photographed.astype(np.float32) * illumination[..., None] + 8,
                           0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode('.jpg', photographed, [cv2.IMWRITE_JPEG_QUALITY, 75])
    assert ok
    photographed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    cards, _, diagnostics = scan_image(photographed, 'written')
    assert diagnostics['cards_accepted'] == 4, diagnostics
    expected = {1: '4', 2: '3', 3: '4', 4: '4'}
    observed = {c['id']: (c['value'] or c['suggested']) for c in cards}
    assert observed == expected
    assert all(c['value'] == expected[c['id']] for c in cards if c['status'] == 'auto')
    assert all(c['evidence']['card_id'] == c['id'] for c in cards)
    assert diagnostics['timings_ms']['total'] > 0


def test_anisotropic_photo_dimensions_are_not_ratio_rejected():
    image = cv2.resize(synthetic_photo('mcq'), (3250, 1580), interpolation=cv2.INTER_LINEAR)
    cards, _, diagnostics = scan_image(image, 'mcq')
    assert diagnostics['cards_accepted'] == 4, diagnostics
    assert {c['id']: c['value'] for c in cards} == {1: 'C', 2: 'A', 3: 'C', 4: 'B'}


def test_low_confidence_tesseract_remains_teacher_review(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((120, 100), 255, np.uint8), 0.01))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=8, threshold=True: [('3', 52.0)])
    result = ocr.read_numeric(np.full((120, 100), 255, np.uint8))
    assert result['value'] is None
    assert result['suggested'] == '3'
    assert result['status'] == 'review'


def test_conflicting_ocr_candidates_remain_teacher_review(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((120, 100), 255, np.uint8), 0.01))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    def fake(crop, psm=8, threshold=True):
        return {8: [('3', 87.0)], 13: [('8', 86.0)], 10: [('1', 70.0)]}[psm]
    monkeypatch.setattr(ocr, '_tesseract_candidates', fake)
    result = ocr.read_numeric(np.full((120, 100), 255, np.uint8))
    assert result['value'] is None
    assert result['status'] == 'review'


def test_empty_answer_is_not_automatically_graded():
    from ocr import read_numeric
    result = read_numeric(np.full((448, 1450), 255, np.uint8))
    assert result['value'] is None
    assert result['status'] == 'review'
    assert result['suggested'] is None


def test_written_cards_rotated_90_degrees_keep_answer_orientation():
    image = np.asarray(render_card(2, written='3'))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    rotated = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    cards, _, diagnostics = scan_image(rotated, 'written')
    assert diagnostics['cards_accepted'] == 1, diagnostics
    assert cards[0]['id'] == 2
    assert cards[0]['value'] == '3' or cards[0]['suggested'] == '3'
    assert cards[0]['evidence']['card_id'] == 2


def test_scan_response_reports_timings_and_native_crop_metadata(client):
    ot, st = roles(client)
    assert client.post('/api/question', headers=token(ot), json={'id': 'math'}).status_code == 200
    raw = jpeg_bytes(synthetic_photo('written'), quality=90, max_width=2800)
    response = client.post('/api/scan', headers=token(st),
                           files={'photo': ('showcase.jpg', raw, 'image/jpeg')})
    assert response.status_code == 200, response.text
    timings = response.json()['diagnostics']['timings_ms']
    for key in ('upload_read', 'decode', 'scan_and_ocr', 'overlay_encode', 'server_total'):
        assert key in timings and timings[key] >= 0
    crop_response = client.get('/api/crop/2', headers=token(ot))
    assert crop_response.status_code == 200
    assert int(crop_response.headers['X-Image-Width']) > 0
    assert int(crop_response.headers['X-Image-Height']) > 0
    assert crop_response.headers['X-Image-Transform'] == 'perspective-crop-photo-scale'


def test_ocr_batch_provenance_preserves_non_sorted_card_ids(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((120, 100), 255, np.uint8), 0.01))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=8, threshold=True: [])
    results = ocr.read_numeric_batch([
        (42, np.zeros((120, 100), np.uint8)),
        (7, np.zeros((120, 100), np.uint8)),
    ])
    assert [r['evidence']['card_id'] for r in results] == [42, 7]
    assert all(r['status'] == 'review' for r in results)


def test_svm_disagreement_keeps_candidate_for_teacher_review(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((150, 120), 255, np.uint8), 0.02))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: '7')
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=8, threshold=True: [('3', 96.0)])
    result = ocr.read_numeric_batch([(2, np.zeros((150, 120), np.uint8))])[0]
    assert result['value'] is None
    assert result['suggested'] == '3'
    assert result['status'] == 'review'
    assert result['method'] == 'classifier disagreement'
    evidence = result['evidence']
    assert evidence['card_id'] == 2
    assert evidence['svm_prediction'] == '7'
    assert [x['best']['text'] for x in evidence['tesseract_observations']] == ['3', '3', '3']
    assert 'correlated observations' in evidence['independence_note']


def test_low_confidence_is_not_accepted_even_when_svm_agrees(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((150, 120), 255, np.uint8), 0.02))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: '4')
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=8, threshold=True: [('4', 4.0)])
    result = ocr.read_numeric(np.zeros((150, 120), np.uint8))
    assert result['value'] is None
    assert result['suggested'] == '4'
    assert result['status'] == 'review'
    assert result['evidence']['decision'].startswith('review:')


def test_correlated_tesseract_passes_do_not_auto_accept_without_svm(monkeypatch):
    import ocr
    monkeypatch.setattr(ocr, '_get_svm', lambda: None)
    monkeypatch.setattr(ocr, '_ink_roi', lambda image: (np.full((150, 120), 255, np.uint8), 0.02))
    monkeypatch.setattr(ocr, '_svm_digit', lambda crop: None)
    monkeypatch.setattr(ocr, '_tesseract_candidates', lambda crop, psm=8, threshold=True: [('4', 96.0)])
    result = ocr.read_numeric_batch([(1, np.zeros((150, 120), np.uint8))])[0]
    assert result['value'] is None
    assert result['suggested'] == '4'
    assert result['status'] == 'review'
    assert result['method'] == 'low-confidence OCR'
    assert result['evidence']['decision'].startswith('review:')


def test_scan_evidence_ids_match_sorted_card_results():
    cards, _, diagnostics = scan_image(synthetic_photo('written'), 'written')
    assert diagnostics['cards_accepted'] == 4
    assert [card['id'] for card in cards] == [1, 2, 3, 4]
    for card in cards:
        evidence = card['evidence']
        assert evidence['card_id'] == card['id']
        assert evidence['glyph_crop_shape']
        assert evidence['tesseract_observations']
        assert 'not calibrated on EasyCheck camera crops' in evidence['svm_training_domain']

# EASYCHECK_PIPELINE_REGRESSION_TESTS_V4
