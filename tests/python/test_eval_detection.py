"""Hand-checkable cases for tools/eval_detection.py (run: python3 -m pytest tests/python -q)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eval_detection as ed  # noqa: E402


def gt(type_, box, trunc=0, occ=0):
    return dict(type=type_, trunc=trunc, occ=occ, box=box)


def test_perfect_detection_gives_ap_one():
    assert ed.average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)


def test_half_recall_is_half_with_101_point_interpolation():
    # recall reaches 0.5 with precision 1: 51 of 101 recall points (0.00 .. 0.50) are 1, the rest 0
    assert ed.average_precision([0.9], [True], 2) == pytest.approx(51 / 101)


def test_false_positive_ranked_first_lowers_precision():
    # FP(0.9) then TP(0.8): precision at recall 1 is 1/2 -> every one of the 101 points is 0.5
    assert ed.average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)


def test_no_gt_is_nan_and_no_detections_is_zero():
    assert np.isnan(ed.average_precision([0.9], [False], 0))
    assert ed.average_precision([], [], 3) == 0.0


def test_detection_on_van_is_ignored_not_a_false_positive():
    g = [gt("Van", [100, 100, 200, 200]), gt("Car", [400, 100, 500, 200])]
    sc, bx, req = ed.frame_trackeval([(0.9, [100, 100, 200, 200]), (0.8, [400, 100, 500, 200])], g, "Car")
    assert sc == [0.8] and req == [[400, 100, 500, 200]]


def test_detection_on_truncated_or_heavily_occluded_gt_is_ignored_and_gt_not_required():
    g = [gt("Car", [100, 100, 200, 200], trunc=1), gt("Car", [300, 100, 400, 200], occ=3), gt("Car", [500, 100, 600, 200])]
    dets = [(0.9, [100, 100, 200, 200]), (0.8, [300, 100, 400, 200]), (0.7, [500, 100, 600, 200])]
    sc, bx, req = ed.frame_trackeval(dets, g, "Car")
    assert sc == [0.7]
    assert req == [[500, 100, 600, 200]]  # truncated / occluded GT are not counted as missed objects


def test_occlusion_level_two_is_still_required():
    g = [gt("Car", [100, 100, 200, 200], occ=2)]
    sc, _, req = ed.frame_trackeval([(0.9, [100, 100, 200, 200])], g, "Car")
    assert sc == [0.9] and len(req) == 1


def test_unmatched_small_detection_is_ignored_but_matched_small_one_is_kept():
    g = [gt("Pedestrian", [100, 100, 120, 120])]  # height 20 <= 25 but it is a real GT object
    dets = [(0.9, [100, 100, 120, 120]), (0.8, [300, 300, 320, 320])]
    sc, _, req = ed.frame_trackeval(dets, g, "Pedestrian")
    assert sc == [0.9] and len(req) == 1


def test_unmatched_detection_inside_dontcare_is_ignored_only_above_half_coverage():
    g = [gt("DontCare", [0, 0, 200, 200])]
    inside = (0.9, [10, 10, 100, 100])               # 100 % inside
    half = (0.8, [150, 10, 250, 110])                 # 50 % inside (= not > 0.5) -> kept
    outside = (0.7, [400, 10, 500, 110])
    sc, _, _ = ed.frame_trackeval([inside, half, outside], g, "Car")
    assert sc == [0.8, 0.7]


def test_pedestrian_distractor_is_person_sitting_not_van():
    g = [gt("Person_sitting", [100, 100, 150, 200]), gt("Van", [300, 100, 400, 200])]
    sc, _, _ = ed.frame_trackeval([(0.9, [100, 100, 150, 200]), (0.8, [300, 100, 400, 200])], g, "Pedestrian")
    assert sc == [0.8]  # the det on the Van is an ordinary false positive for the Pedestrian class


def test_greedy_match_is_one_to_one():
    tp = ed.greedy_match([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], [[0, 0, 10, 10]])
    assert list(tp) == [True, False]


def test_own_ap_equals_pycocotools_without_ignore_regions(tmp_path):
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    rng = np.random.default_rng(3)
    images, anns, dts = [], [], []
    scores, tps, n_gt = [], [], 0
    aid = 1
    for img in range(1, 41):
        images.append(dict(id=img, width=1242, height=375))
        boxes = []
        for _ in range(rng.integers(0, 6)):
            x, y, w, h = rng.uniform(0, 900), rng.uniform(0, 250), rng.uniform(30, 200), rng.uniform(30, 120)
            boxes.append([x, y, x + w, y + h])
            anns.append(dict(id=aid, image_id=img, category_id=3, bbox=[x, y, w, h], area=w * h, iscrowd=0))
            aid += 1
        n_gt += len(boxes)
        dets = []
        for b in boxes:
            if rng.random() < 0.8:
                j = rng.normal(0, 4, 4)
                dets.append((float(rng.uniform(0.3, 1)), [b[0] + j[0], b[1] + j[1], b[2] + j[2], b[3] + j[3]]))
        for _ in range(rng.integers(0, 4)):
            x, y = rng.uniform(0, 900), rng.uniform(0, 250)
            dets.append((float(rng.uniform(0.1, 0.9)), [x, y, x + 60, y + 60]))
        tp = ed.greedy_match([d[1] for d in dets], [d[0] for d in dets], boxes)
        scores += [d[0] for d in dets]
        tps += list(tp)
        for d in dets:
            dts.append(dict(image_id=img, category_id=3, bbox=[d[1][0], d[1][1], d[1][2] - d[1][0], d[1][3] - d[1][1]], score=d[0]))
    mine = ed.average_precision(scores, tps, n_gt)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(images=images, annotations=anns, categories=[dict(id=3, name="car")])
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(dts), "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [100, 100, 300]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][0, :, 0, 0, 2]
    assert mine == pytest.approx(float(np.mean(p[p > -1])), abs=1e-9)
