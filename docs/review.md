# Independent implementation review — 2026-12-06

The reviewer inspected the C++ detector/tracker, configuration, Python reference, evaluation adapters, tests, scripts and historical evidence. This review covers the available lesson 3–5 implementation; it does not certify missing external baselines or missing submission materials as complete.

## Fixes

- `KalmanFilter` now has a virtual destructor. The tracker owns an `ExtendedKalmanFilter` through `unique_ptr<KalmanFilter>`; deleting through the original non-virtual base had undefined behavior. A derived-destructor regression test covers ownership.
- Gaussian Soft-NMS now checks the best remaining score before emitting it, including a single initial box below the output threshold. Threshold equality remains accepted.
- Cached-detection mode now enforces the same low-score input requirement as live inference when two-stage association is enabled. A configuration regression test covers rejection and a valid low-threshold override.
- `run_acceptance.sh` now records a failed step and exits with its failure code immediately, rather than continuing with stale binaries and ultimately returning success. Run IDs are validated; a separate build directory can be selected with `MOT_BUILD_DIR`.
- Acceptance runs generate demo videos, Python reference files and consistency JSONs under their own output directory. Demo generation refuses existing output instead of silently replacing prior videos.
- Final-evaluation guards verify every entry in the historical freeze record, including models, executable and recorded source, rather than only the YAML hash. Empty or incomplete records fail closed. The original record is never rewritten after review changes.
- Throughput metadata separately records warm-up wall time and excludes it from the new `wall_seconds` denominator. Historical measurements retain their original values and are labeled accurately.
- FP32/FP16 comparisons additionally reject mismatched image roots, frame counts and Gaussian Soft-NMS settings.

## Independent checks

Before any edits, all 45 entries in `outputs/final/FREEZE.txt` matched their recorded hashes. A separate clean build reproduced all original 142 CTest cases and all 27 pytest cases, including actual TensorRT GPU tests. The published final and GT-upper-bound metrics match the original TrackEval summaries.

After the fixes:

| Check | Result | Local evidence |
|---|---|---|
| Rebuild, full CTest including TensorRT/ORT reference | 145 passed, no failures/skips | `outputs/acceptance/codex_review_20261206/ctest_all.xml` |
| Python tests including new failure/integrity guards | 33 passed | `outputs/codex_review_20261206/pytest_retry.log` |
| Independent Python ORT vs recorded C++ FP32, 377 dev frames | 2076/2076 boxes matched at IoU > 0.99 | `outputs/acceptance/codex_review_20261206/consistency_python_vs_cpp.json` |
| Fresh TensorRT FP32 vs ORT raw tensor | max abs 8.19266e-5; mean abs 1.33953e-7 | `outputs/codex_review_20261206/trt_check/trt_fp32_vs_onnx.json` |
| Fresh GT-box tracker + official TrackEval on dev | Car HOTA 87.667, Pedestrian 75.751 | `outputs/acceptance/codex_review_20261206/eval_gt_kf/gt_kf_codex_review_20261206/` |
| Frozen-parameter replay of all dev candidates | 5027 frames; all 24 detection/trajectory files byte-identical to the original `final_soft_std` run | `outputs/codex_review_20261206/dev_parity.json` |
| New detection and tracking demo, dev 0017 | Both generated in a new directory; original/letterbox alignment images visually inspected | `outputs/acceptance/codex_review_20261206/demo_0017/` |
| Original model/data baseline | PASS, 62 checks, 8008 frames | `outputs/acceptance/codex_review_20261206/12_verify_baseline.log` |

The independent acceptance runner completed its first 12 steps successfully. Its initial Python step was interrupted: a new reviewer-authored command-mocking test inherited the NVIDIA image's `BASH_ENV`, which invokes `nvidia-smi`; mocking that command with a Bash script recursively re-entered image initialization. The reviewer stopped only that review container (exit 137), changed mocks to `/bin/sh`, removed startup hooks from the isolated test environment and added subprocess timeouts. All 33 pytest cases then passed in a separate process-limited container. The interrupted log is preserved; this is not represented as a single uninterrupted 13-step success.

The frozen scheme uses detector and Soft-NMS thresholds both equal to 0.3, so the below-initial-threshold Soft-NMS fix cannot change that scheme's valid detector inputs. The full dev replay additionally verifies identical predictions and tracker output for it. Other experimental configurations using a higher Soft-NMS threshold than their detector threshold may change and their old results remain historical. No final-val inference, tuning or evaluation was repeated during review.

## Reporting corrections and remaining limits

- The original timing denominator included warm-up; 15.25 FPS remains a historical measurement with that qualification. The 55.7 FPS figure is an arithmetic estimate after subtracting per-frame image loading, not another measured throughput run.
- The default baseline was evaluated after the final scheme and was not listed in the original freeze record. Its parameters agree with early dev defaults, but this is weaker evidence than pre-registering both configurations together.
- The baseline and final schemes use different settings; their timings do not estimate repeated-run variance for one configuration. Small FP32/FP16 differences do not establish statistical equivalence.
- The original FP32/FP16 report saved 15 examples from 93 unmatched boxes; all 93 have not been individually explained. Do not claim every mismatch is just a boundary shift.
- In the AP protocol, the small-box rule applies to unmatched detections, not valid small GT boxes. The pycocotools crowd recipe is a separate protocol and neither AP50 is official KITTI AP.
- External GPL SORT and YOLOX-M comparisons remain unrun. Netron screenshot and resume v2 remain missing. Teacher feedback was not supplied; the available error-list self-check is not teacher approval.
- The original freeze describes the original evaluation code. Reviewed source hashes intentionally differ; preserve that distinction instead of updating old hashes to make verification pass.

No KITTI images/labels, model binaries, local videos, raw logs, credentials, course slides or downloaded GPL source are included in the source delivery. Current tests are self-authored because no later-course official template/tests were available.
