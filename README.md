# KITTI MOT: GPU environment and model deployment

A perception engineering project targeting car and pedestrian detection and multi-object tracking on KITTI Tracking.

**Status.** Lessons 1–2 (Docker GPU environment, YOLOX ONNX export, TensorRT FP16 engine, KITTI data integrity, TrackEval/CIWT self-check) were accepted earlier and are reused as historical evidence (see [acceptance](docs/acceptance.md)). Lessons 3–5 now include a C++17/CMake project (`mot_run`) with letterbox, decode, NMS (IoU/GIoU/DIoU/CIoU, greedy/Gaussian Soft-NMS), TensorRT 10 inference, a 7-D Kalman filter and corner-observation EKF, a self-written Hungarian solver, SORT with an optional two-stage association, KITTI writer, evaluation tools and tests. Independent review reproduced the implementation tests and fixed ownership, threshold and verification issues: **145 CTest cases and 33 pytest cases pass** ([review](docs/review.md)). Open items: Netron screenshot, resume v2, the external GPL SORT baseline and YOLOX-M comparison ([coverage matrix](docs/homework-coverage.md)).

Headline numbers (this repository's own code; details and caveats in [docs/results.md](docs/results.md)). CIWT's 66.985 / 49.137 is only an evaluator self-check, **not** a result of this project.

| val (9 sequences, 2981 frames) | Car HOTA | Pedestrian HOTA | Car / Ped IDSW | End-to-end speed |
|---|---:|---:|---|---|
| untuned baseline (greedy NMS 0.45, KF q=r=1, IoU 0.3) | 55.83 | 41.90 | 79 / 99 | – |
| frozen final (Soft-NMS σ0.3, KF q=3 r=0.1, IoU 0.2), S-FP16 | **59.77** | **45.89** | 44 / 69 | 15.25 FPS incl. PNG loading (55.7 without) |

## Architecture

```text
Windows NVIDIA driver -> WSL2 -> Docker Desktop Linux engine
                                  |
           +----------------------+----------------------+
           |                                             |
    kitti-mot:export                              kitti-mot:runtime
    CPU PyTorch + YOLOX                          CUDA + TensorRT + C++ tools
    official COCO .pth -> ONNX -----------------> GPU-specific FP16 engine
                                                         |
                                              C++ detection/tracking (mot_run)

KITTI official training images + TrackEval GT -> data checks / reference evaluation
```

Native Linux can use Docker Engine and NVIDIA Container Toolkit instead of Desktop. Project CUDA and TensorRT live in containers; the host CUDA compiler is not used.

## Repository layout

| Path | Purpose | Committed? |
|---|---|---|
| `docker/` | Image definitions and export dependency constraints | Yes |
| `include/mot/`, `src/`, `CMakeLists.txt` | C++17 library (`mot_core`, no CUDA), TensorRT wrapper (`mot_trt`), `mot_run` CLI | Yes |
| `tests/`, `tools/` | GoogleTest/CTest suites, pytest, Python reference pipeline, consistency/AP/experiment tools | Yes |
| `configs/` | `mot_run` YAML configs: consistency, dev candidates, GT upper bound, frozen final and baseline | Yes |
| `scripts/`, `run.sh` | Environment, model, data, demo, acceptance and evaluation entry points | Yes |
| `docs/` | Setup, deployment, reproducibility, acceptance metadata | Yes |
| `models/` | Generated ONNX and engine files | No |
| `data/` | Licensed images, labels, archives, reference inputs | No |
| `third_party/` | Downloaded TrackEval checkout | No |
| `outputs/`, `build/` | Local logs, test tensors, results and future builds | No |

## Verified environment

| Component | Observed version |
|---|---|
| GPU / Windows driver | RTX 4060 Laptop, 8188 MiB / 560.94 |
| Host / WSL distribution | Windows 11 25H2 / Ubuntu 24.04.1, WSL2 |
| Docker Desktop / Engine | 4.97.0 / 29.9.2 |
| TensorRT container | `nvcr.io/nvidia/tensorrt:24.12-py3` |
| Container CUDA / TensorRT | 12.6.3 / 10.7.0 (build 10.7.0.23) |
| Export PyTorch / ONNX | 2.2.2+cpu / 1.14.1 |

Use `TRT_TAG=24.12-py3` for this milestone. See [environment setup](docs/environment.md) before changing drivers or Docker installations. In WSL2, do not install a Linux NVIDIA display driver or another Docker Engine alongside Desktop.

## Use the existing environment

Run from the repository root in a Linux/WSL shell with Docker Desktop running:

```bash
export TRT_TAG=24.12-py3
bash run.sh shell
```

`shell` reuses existing images but builds missing ones. For strict reuse only:

```bash
docker run --pull=never --rm -it --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/workspace" -w /workspace kitti-mot:runtime bash
```

## 构建、测试与运行（第 3–5 课，中文说明）

约定：下面所有命令在仓库根目录执行；容器用 `scripts/dc.sh`（基于 `kitti-mot:dev` 镜像，`docker/Dockerfile.dev` 只在 `kitti-mot:runtime` 上多装了 Python 的 OpenCV；严格复用，不拉取、不构建镜像）。
配置文件里的相对路径一律相对于**仓库根目录**；未知的配置键会直接报错（退出码非 0）。

首次准备第 3–5 课开发镜像（复用原 runtime；已有 `kitti-mot:dev` 时跳过）：

```bash
docker build -f docker/Dockerfile.dev -t kitti-mot:dev .
```

```bash
bash scripts/dc.sh bash -lc 'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 16'
bash scripts/dc.sh ctest --test-dir build --output-on-failure                          # 包含 4 个 GPU/参考用例，数量见审核记录
bash scripts/dc.sh ctest --test-dir build -R 'IoU|Nms|Letterbox|Postprocess|Trt' --output-on-failure
bash scripts/dc.sh ctest --test-dir build -R 'Kalman|Hungarian|SortTracker' --output-on-failure
bash scripts/dc.sh python3 -m pytest -q tests/python
```

一键复跑全部验收命令并保存每步退出码和日志（写入 `outputs/acceptance/<run-id>/`，不覆盖旧结果）：

先准备第 3 课 FP32 engine 和一致性运行产物。已有这些产物时直接复用，不覆盖：

```bash
test -e models/yolox_s_fp32.engine || TRT_EXTRA_FLAGS=--noTF32 bash scripts/dc.sh bash scripts/build_engine.sh models/yolox_s.onnx fp32
test -e outputs/consistency_fp32 || bash scripts/dc.sh ./build/mot_run --config configs/consistency_fp32.yaml
test -e outputs/consistency_fp16 || bash scripts/dc.sh ./build/mot_run --config configs/consistency_fp16.yaml
```

```bash
bash scripts/dc.sh bash scripts/run_acceptance.sh my_run_id
```

常用运行（每个配置的 `overwrite: false` 会拒绝覆盖已有输出目录；换 `--set output_dir=...` 保留原结果）：

```bash
bash scripts/dc.sh ./build/mot_run --config configs/gt_upper_bound.yaml     # GT 上界，不需要 engine
bash scripts/dc.sh bash scripts/demo.sh 0017 models/yolox_s_fp16.engine outputs/demo_0017_new  # 新目录，检测/跟踪视频保留原件
bash scripts/dc.sh python3 tools/check_consistency.py python-vs-cpp --run outputs/consistency_fp32
bash scripts/dc.sh python3 tools/check_consistency.py fp32-vs-fp16 --fp32 outputs/consistency_fp32 --fp16 outputs/consistency_fp16
bash scripts/dc.sh bash scripts/run_dev_experiments.sh nms                   # dev 单变量实验（重放候选缓存，不占 GPU）
bash scripts/dc.sh python3 tools/find_failures.py --run outputs/final_val --split val --out outputs/failure_cases
```

调参只能在 dev（`training_minus_val`，12 序列/5027 帧）上做；冻结后的 val（9 序列/2981 帧）评测用 `scripts/run_final_eval.sh`，它拒绝在已有输出上重跑，
并核对 `outputs/final/FREEZE.txt` 中全部已记录的配置、模型、可执行文件和源码哈希。审核修正后，历史冻结记录与新源码自然不再相同；不重写原记录，也不重新运行最终 val 来掩盖差异。详见 [独立审核](docs/review.md)。

### 结果与限制（实测，本机 RTX 4060 Laptop / TensorRT 10.7.0）

- 一致性（377 帧/2076 框）：ONNX Runtime vs TensorRT FP32 原始输出最大绝对误差 8.19e-5；独立 Python 全流程 vs C++ FP32 一对一匹配 2076/2076（IoU>0.99，分数差最大 1.77e-6）；C++ FP32 vs FP16 匹配率 0.979（44+49 个未匹配框；原报告只检查了 15 个例子，不能将全部未匹配项认定为单纯边界移动）。
- GT 上界（dev）：Car HOTA 87.67（>80），Pedestrian 75.75。
- dev 对照：已扫描网格中的最佳 NMS 阈值位于下边界 0.3，未检查更低阈值；Gaussian Soft-NMS（σ0.3、淘汰分 0.3）略优；q 增大/r 减小、match IoU 0.2 在这些实验中有益；EKF 没有优于 KF；二阶段关联降低 IDSW 但不提高 HOTA；FP16 与 FP32 的单次精度结果接近，未作统计等价性验证；Nano（416 输入）明显更差。
- 速度：流水线端到端 15.25 FPS 主要被 Docker Desktop 绑定挂载上的 PNG 读取拖慢（去掉后 55.7 FPS）；engine-only 的 trtexec 数字（FP16 中位数 1.54 ms）不是端到端 FPS，也和流水线内测到的 GPU 时间（p50 15.7 ms）不可互相替代，原因见 [docs/results.md](docs/results.md)。
- AP50 是本项目自己的实现（TrackEval 忽略规则 + pycocotools 配方），不是官方 KITTI AP；所有结果是单次确定性运行，没有方差估计。
- 失败案例（漏检/误检/ID switch）见 [docs/failure-cases.md](docs/failure-cases.md)；课件常见错误的自查见 [docs/self-check.md](docs/self-check.md)。
- **未完成**：Netron 截图、简历第二版、外部 SORT 基线、YOLOX-M 对照（原因与所需材料见 [docs/homework-coverage.md](docs/homework-coverage.md)）。

## Fresh-machine setup

Follow [the reproducibility guide](docs/reproducibility.md). These commands are for a **fresh checkout without model outputs**, not a daily start command:

```bash
export TRT_TAG=24.12-py3
bash run.sh check
bash run.sh build
bash run.sh env
test ! -e models/yolox_s.onnx && test ! -e models/yolox_nano.onnx && bash run.sh export
test ! -e models/yolox_s_fp16.engine && bash run.sh engine
```

`run.sh export` and `run.sh engine` remove same-named outputs. Preserve accepted artifacts and use a separate checkout for rebuilding. Logs are in `outputs/env_test/`.

## Data and validation

Register/log in at the [official KITTI Tracking page](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), accept its download terms, and save **left color tracking images** as `data/downloads/data_tracking_image_2.zip`. Do not use the Object Detection image package. Follow [the data guide](docs/dataset.md) before running setup.

Accepted data contains **21 training sequences and 8008 frames**, with dev/val counts of 5027/2981. GT, seqmaps and CIWT come from the [TrackEval project's public package](https://github.com/JonathonLuiten/TrackEval#quickly-evaluate-on-supported-benchmarks).

```bash
# Read-only check against the recorded local snapshot; no builds/downloads.
python3 scripts/verify_baseline.py
```

This checks model hashes, frame names/counts, label hashes and seqmap hashes. It does not replace PNG decoding or numerical inference, which were performed during acceptance. The historical engine hash applies to this accepted binary; a new engine on another GPU is expected to differ.

To test TrackEval without overwriting inputs, choose a new output directory:

```bash
mkdir -p outputs
docker run --pull=never --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/workspace:ro" -v "$PWD/outputs:/results" -w /workspace \
  --entrypoint python3 kitti-mot:runtime \
  scripts/check_trackeval.py --output /results/ciwt-val-new
```

The helper refuses existing output. CIWT HOTA (Car 66.985, Pedestrian 49.137) checks the evaluator/data setup; **these are not this project's algorithm results**.

## Evidence and limits

- [Unified acceptance](docs/acceptance.md): capabilities, checks and benchmark scope.
- [Reproducibility](docs/reproducibility.md): versions, image identities, commands and limitations.
- [Model contract](docs/model_export.md): tensors, preprocessing and future work.
- [Metadata manifest](docs/validated-baseline.json): hashes/counts, no model or dataset payloads.
- [Third-party sources](docs/third-party.md).
- [Results](docs/results.md), [coverage matrix](docs/homework-coverage.md), [failure cases](docs/failure-cases.md), [self-check](docs/self-check.md), [EKF Jacobian](docs/ekf-jacobian.md).

Observed engine-only throughput was 407.735 queries/s at batch 1; mean GPU compute time was 1.76664 ms. It excludes preprocessing, decode, NMS, tracking and I/O (historical lesson 1–2 record; end-to-end numbers for the C++ pipeline are in [docs/results.md](docs/results.md)).

Keep raw reports/logs in ignored `outputs/`. Course slides, data, weights, model binaries, credentials and machine-specific settings are excluded from Git.
