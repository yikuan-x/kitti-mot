"""Synthetic checks for tools/check_consistency.py and scripts/prepare_trackeval.py validation (python3 -m pytest tests/python -q)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import check_consistency as cc  # noqa: E402
import prepare_trackeval as pt  # noqa: E402


def det(cls, score, box):
    return (cls, score, *box)


def test_identical_runs_match_completely():
    frames = {"s": [0, 1]}
    d = {"s": {0: [det(2, 0.9, (0, 0, 10, 10)), det(0, 0.8, (20, 20, 30, 60))], 1: [det(2, 0.7, (5, 5, 25, 25))]}}
    res = cc.compare(d, d, frames, 0.99, "a", "b")
    o = res["overall"]
    assert (o["ref_total"], o["test_total"], o["matched"]) == (3, 3, 3)
    assert o["match_rate_vs_ref"] == 1.0 and o["score_diff_max"] == 0.0
    assert cc.verdict(res, 0.99)[0]


def test_box_below_iou_threshold_is_unmatched_on_both_sides_and_reported():
    frames = {"s": [0]}
    ref = {"s": {0: [det(2, 0.9, (0, 0, 100, 100))]}}
    test = {"s": {0: [det(2, 0.9, (0, 0, 100, 96))]}}  # IoU 0.96 < 0.99
    res = cc.compare(ref, test, frames, 0.99, "a", "b")
    assert res["overall"]["matched"] == 0
    assert (res["overall"]["ref_unmatched"], res["overall"]["test_unmatched"]) == (1, 1)
    assert res["n_failures"] == 2 and res["failures"][0]["best_iou"] == pytest.approx(0.96)
    assert not cc.verdict(res, 0.5)[0]
    assert cc.compare(ref, test, frames, 0.95, "a", "b")["overall"]["matched"] == 1  # same data passes at a looser IoU


def test_classes_never_match_each_other():
    frames = {"s": [0]}
    ref = {"s": {0: [det(2, 0.9, (0, 0, 10, 10))]}}
    test = {"s": {0: [det(0, 0.9, (0, 0, 10, 10))]}}
    res = cc.compare(ref, test, frames, 0.99, "a", "b")
    assert res["overall"]["matched"] == 0 and res["overall"]["ref_unmatched"] == 1 and res["overall"]["test_unmatched"] == 1


def test_one_to_one_matching_does_not_count_a_box_twice():
    frames = {"s": [0]}
    ref = {"s": {0: [det(2, 0.9, (0, 0, 10, 10))]}}
    test = {"s": {0: [det(2, 0.9, (0, 0, 10, 10)), det(2, 0.8, (0, 0, 10, 10))]}}
    res = cc.compare(ref, test, frames, 0.99, "a", "b")
    assert res["overall"]["matched"] == 1 and res["overall"]["test_unmatched"] == 1


def test_no_samples_is_a_failure_not_a_hundred_percent():
    frames = {"s": [0, 1, 2]}
    res = cc.compare({"s": {}}, {"s": {}}, frames, 0.99, "a", "b")
    ok, why = cc.verdict(res, 0.0)
    assert not ok and "no boxes" in why
    assert res["overall"]["match_rate_vs_ref"] is None


def test_one_side_empty_is_a_failure():
    frames = {"s": [0]}
    res = cc.compare({"s": {0: [det(2, 0.9, (0, 0, 10, 10))]}}, {"s": {}}, frames, 0.99, "a", "b")
    assert res["overall"]["match_rate_vs_ref"] == 0.0
    assert not cc.verdict(res, 0.5)[0]


def test_read_dets_parses_header_and_rows(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("# mot-det-cache v1 score_thr=0.3\n0 2 0.9 1 2 3 4\n3 0 0.5 5 6 7 8\n")
    d, thr = cc.read_dets(p)
    assert thr == 0.3 and set(d) == {0, 3} and d[3][0][0] == 0


GOOD = "3 7 Car -1 -1 -10 10.0 20.0 110.0 80.0 -1 -1 -1 -1000 -1000 -1000 -10 0.9"


def test_prepare_accepts_a_valid_file(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text(GOOD + "\n")
    assert pt.validate_file(p, 154) == 1


@pytest.mark.parametrize("bad", [
    "3 7 Car -1 -1 -10 10 20 110 80 -1 -1 -1 -1000 -1000 -1000 -10",   # 17 columns
    "154 7 Car -1 -1 -10 10 20 110 80 -1 -1 -1 -1000 -1000 -1000 -10 0.9",  # frame == length
    "3 7 Van -1 -1 -10 10 20 110 80 -1 -1 -1 -1000 -1000 -1000 -10 0.9",    # class
    "3 7 Car -1 -1 -10 10 20 10 80 -1 -1 -1 -1000 -1000 -1000 -10 0.9",     # zero width
    "3 7 Car -1 -1 -10 10 20 nan 80 -1 -1 -1 -1000 -1000 -1000 -10 0.9",    # non-finite
])
def test_prepare_rejects_invalid_lines(tmp_path, bad):
    p = tmp_path / "0000.txt"
    p.write_text(bad + "\n")
    with pytest.raises(ValueError):
        pt.validate_file(p, 154)


def test_prepare_rejects_duplicate_id_in_a_frame(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text(GOOD + "\n" + GOOD.replace("Car", "Pedestrian") + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        pt.validate_file(p, 154)


def test_prepare_accepts_an_empty_file(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text("")
    assert pt.validate_file(p, 154) == 0
