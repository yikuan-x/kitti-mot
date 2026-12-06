# 作业覆盖矩阵（第 1–5 课）

状态是实现与审核快照。原始证据路径位于被 Git 忽略的 `outputs/`；独立审核与修正见 [review.md](review.md)。

- **PASS**：已在本机实际运行并留有证据；**BLOCKED**：缺用户材料/权限/手工步骤，未做；**PASS (reuse)**：复用已验收的历史证据，本次没有重测。
- “自建测试”：课程说会提供模板，但磁盘上没有找到，所以全部测试都是本仓库自己写的；没有运行过官方测试集。
- 命令在 `bash scripts/dc.sh <cmd>` 容器内运行（镜像 `kitti-mot:dev`，由 `docker/Dockerfile.dev` 在 `kitti-mot:runtime` 上只加 `opencv-python-headless`）。
- 一次完整验收的退出码与日志：`outputs/acceptance/acc_final/exit_codes.tsv`（13 步全部 0）；另在 `build/clean_check` 里从零配置、编译并跑全部 CTest（退出码 0）。
- CTest：**142 个用例，0 失败，0 跳过**（137 个 CPU gtest 用例 + `HungarianScipy`（CPU，调 scipy）+ `TrtRefTensor`（生成参考 tensor）+ 3 个需要 GPU 的 `Trt*`；GPU 用例带 `gpu` 标签）。pytest 27 个用例通过。

以上为原实现交接记录。2026-12-06 独立审核后新增回归测试，当前 **145 CTest / 33 pytest 全部通过**。独立验收前 12 步全部退出 0；第 13 步曾因审核新增的命令 mock 与镜像 `BASH_ENV` 递归而中止（容器退出 137），修正测试隔离后单独重跑 pytest，33 项全部通过。保留原中止日志，没有将其改记为一次 13 步全部通过。冻结参数的全部 5027 dev 帧重放后，24 个检测/轨迹文件与原运行逐字节相同。

## 第 1–2 课（环境、模型、数据）

| 课件/页 | 任务 | 实现/文件 | 测试或命令 | 证据 | 状态 |
|---|---|---|---|---|---|
| s1 | GPU Docker、export/runtime 镜像、环境检查 | `docker/`、`run.sh`、`scripts/env_check.sh` | 历史 Phase 3 | `outputs/phase3/PHASE3-REPORT.md`（历史，2026-11） | PASS (reuse) |
| s1/s2 | YOLOX-S/Nano ONNX、S FP16 engine、trtexec 微基准 | `scripts/build_engine.sh`、`docs/model_export.md` | `python3 scripts/verify_baseline.py` → 62 项 PASS，8008 帧 | `outputs/acceptance/acc_final/12_verify_baseline.log` | PASS (reuse + 重新核对 hash) |
| s1/s2 | KITTI 数据、21 序列/8008 帧、dev 12/5027、val 9/2981 | `scripts/setup_data.sh`、`docs/dataset.md` | `verify_baseline.py` | 同上；seqmap 不重叠、总数校验 | PASS (reuse) |
| s2 p11–12 | CIWT 自检：Car 66.985 / Ped 49.137 | `scripts/check_trackeval.py` | 历史 Phase 4/B1 | 只说明评测环境有效，**不是本项目结果** | PASS (reuse) |
| s2 | Netron 打开 `yolox_s.onnx`，保存真实截图 | – | – | 需要在有界面的机器上手工完成，我没有制作占位图 | **BLOCKED（手工）** |
| s1 p9 | 简历第二版 | – | – | 目录里没有原简历和课上意见 | **BLOCKED（缺材料）** |
| s2 p8 | YOLOX-Nano 对照 | 新建 `models/yolox_nano_fp16.engine`（输入 416，3549 候选） | `configs/dev_candidates_nano_fp16.yaml` + 重放 | `docs/results.md`：dev Car HOTA 38.2 / Ped 30.1，AP50 45.1/39.6 | PASS |
| s2 p8 | YOLOX-M 对照 | – | – | 需要下载并导出 M 权重，自动化会话里没有获得下载许可 | **BLOCKED（需下载）** |
| s2 p7/p11 | 速度：各阶段 p50/p95、端到端 FPS | `src/mot_run.cpp`、`tools/summarize_timing.py` | `mot_run` 的 `timing_summary.json` | val：端到端 15.25 FPS（去掉图像读取 55.7 FPS）；trtexec 对照 | PASS |

## 第 3 课（C++ 检测）

| 课件/页 | 任务 | 实现/文件 | 测试或命令 | 证据 | 状态 |
|---|---|---|---|---|---|
| s3 p12–17 | CMake/C++17 工程，核心库不依赖 CUDA | `CMakeLists.txt`、`include/mot/`、`src/` | `cmake -S . -B build`，`cmake --build build -j` | `acc_final/01,02`；`build/clean_check` 从零构建 | PASS |
| s3 | `mot_run --config` CLI，严格校验配置键与路径 | `src/mot_run.cpp`、`src/config.cpp` | `check_consistency`/gt/demo 命令；未知键、缺文件报错且退出码非 0 | 同上 | PASS |
| s3 p8 | IoU / GIoU / DIoU / CIoU | `src/geometry.cpp` | CTest `IoU`(10)、`IouVariants`(9) | `acc_final/03_ctest_all.log` | PASS |
| s3 p8/p10 | Greedy NMS、类别感知 NMS（含 offset 单次版，与逐类版等价） | `src/nms.cpp` | CTest `NmsGreedy`(11)、`NmsClassAware`(7) | 同上 | PASS |
| s3 p11 | Gaussian Soft-NMS（σ 校验，返回更新分数） | `src/nms.cpp` | CTest `SoftNms`(9) | 同上；dev 对照 `docs/results.md` | PASS（线性 Soft-NMS 未实现，课件仅介绍） |
| s3 p13–14 | letterbox（BGR、0–255、左上、114、r） | `src/preprocess.cpp` | CTest `Letterbox`(8)，与 `cv::resize` 对拍 | 同上 | PASS |
| s3 p13–15 | decode、类别映射 0/2、还原/裁剪/退化框剔除 | `src/postprocess.cpp` | CTest `Postprocess`(14) | 同上 | PASS |
| s3 p13–15 | TensorRT 10 RAII 推理（enqueueV3，合同读取） | `src/trt_engine.cpp` | CTest `TrtContract`、`TrtFp16Contract`、`TrtFp32VsOnnx`（GPU） | `acc_final/03`；②a 最大绝对误差 8.19e-5 | PASS |
| s3 p16 | 一致性 ②b：独立 Python ORT vs C++ TRT FP32 | `tools/ref_pipeline.py`、`tools/check_consistency.py python-vs-cpp` | `acc_final/06` | 2076/2076 匹配，分数差最大 1.77e-6 | PASS |
| s3 p16 | 一致性 ③：C++ FP32 vs FP16 | `tools/check_consistency.py fp32-vs-fp16`、`configs/consistency_fp{32,16}.yaml` | `acc_final/07` | 匹配率 0.9788/0.9765；失败例已分析 | PASS（TF32 已用 `--noTF32` 关闭，flags 记录在 `models/yolox_s_fp32_build.log`） |
| s3 p17 | 本地 demo（检测视频、跟踪视频），抽查原图/letterbox 坐标 | `scripts/demo.sh`、`tools/draw_check.py` | `bash scripts/demo.sh 0017` | `outputs/demo_0017/0017.mp4`、`0017_track.mp4`、`check/` | PASS |
| s3 | dev：IoU 变体、greedy vs Soft-NMS 单变量，各变体独立调阈值 | `tools/run_experiment.py`、`scripts/run_dev_experiments.sh nms` | 30 组 | `docs/results.md`，`outputs/exp/results.jsonl` | PASS（最优阈值落在网格下边界 0.3，未向下再扫） |

## 第 4 课（Kalman / EKF）

| 课件/页 | 任务 | 实现/文件 | 测试或命令 | 证据 | 状态 |
|---|---|---|---|---|---|
| s4 p6–11 | 7 维线性 KF（F/H/P0/Q/R、area guard、Joseph、LDLT） | `src/kalman_filter.cpp` | CTest `Kalman`(16)，含独立 NumPy 对拍 | `acc_final/03` | PASS |
| s4 p13 | 选做：角点观测 EKF，解析 4×7 Jacobian | `src/ekf.cpp`、`docs/ekf-jacobian.md` | CTest `KalmanEkf`(7)，中心差分检查 | 同上；dev：EKF(from_kf) ≈ KF，pixel 模式很差 | PASS（**EKF 没有带来精度提升**，不能写成优势） |
| s4 p3 / s5 p3 | 课件错误清单自查 | `docs/self-check.md` | – | 没有老师 review 意见可对照 | PASS（自查）；老师意见 **未提供** |
| s4 | Q/R 对 AssA、IDSW 的影响 | `scripts/run_dev_experiments.sh tracker combo` | q、r、qvel、pvel 共 12 组 + 16 组联合 | `docs/results.md` | PASS |

## 第 5 课（Hungarian / SORT / 评测）

| 课件/页 | 任务 | 实现/文件 | 测试或命令 | 证据 | 状态 |
|---|---|---|---|---|---|
| s5 p5–6 | 自实现 O(n³) Hungarian（矩形、零行列、重复代价） | `src/hungarian.cpp` | CTest `Hungarian`(11)；`HungarianScipy`（随机对拍 scipy，总成本一致） | `acc_final/03` | PASS |
| s5 p6–7 | SORT：累计 min_hits、max_age 边界、IoU 阈值、per-class 共享 ID、序列重置 | `src/sort_tracker.cpp` | CTest `SortTracker`(29) | 同上 | PASS |
| s5 p7 | KITTI writer（18 列，空序列产生空文件） | `src/kitti_io.cpp` | CTest `KittiWriter`(3)、`KittiIo`(3) | 同上 | PASS |
| s5 | `prepare_trackeval.py`、`run_trackeval.sh`（可选输出目录） | `scripts/` | `acc_final/09,10` | TrackEval 官方实现，未改指标代码 | PASS |
| s5 p12–13 | GT 上界（dev 12 序列，无 engine，ID 由本 tracker 生成） | `configs/gt_upper_bound.yaml` | `acc_final/08–10` | Car HOTA **87.667**（>80），Ped 75.751 | PASS |
| s5 p14 | 选做：ByteTrack 式二阶段低分关联 | `src/sort_tracker.cpp` | CTest `SortTracker.SecondStage*`(5) | dev：IDSW 降 26–40%，HOTA 持平（`docs/results.md`） | PASS（简化版，非完整 ByteTrack） |
| s2 p7/p12 | AP50 + HOTA/DetA/AssA/MOTA/MOTP/IDF1/IDSW，Car/Ped | `tools/eval_detection.py`、TrackEval | pytest `test_eval_detection.py` | `docs/results.md`（AP50 口径说明：不是官方 KITTI AP） | PASS |
| s2 p12 | dev 调参 → 冻结 → 最终评测 | `configs/final_eval.yaml`、`scripts/run_final_eval.sh`、`outputs/final/FREEZE.txt` | `outputs/final/final_eval.log` | val：Car HOTA 59.773 / Ped 45.885；基线 55.830 / 41.901。最终配置和默认基线各一次，但基线在之后补跑且未列入原冻结清单 | PASS（有记录局限，见审核说明） |
| s5 p12 | 外部 SORT（abewley/sort）对照：同检测缓存、同评测 | `tools/run_external_sort.py`（适配器已就绪） | 需要 `git clone` GPL 代码 + `pip install filterpy lap` | 自动化会话没有获得下载/克隆许可，**未运行** | **BLOCKED（需用户许可或自行执行）** |
| s5 | 失败案例（漏检/误检/ID switch）片段与原因 | `tools/find_failures.py`、`docs/failure-cases.md` | – | `outputs/failure_cases/*.mp4/png` | PASS |
| s5 | FP32/FP16 对照 | `configs/dev_candidates_fp32.yaml` | 重放 | dev 单次结果接近，未验证统计等价；FP16 GPU 时间约为 FP32 的 41%（trtexec） | PASS |

## 仍需用户提供/执行

1. Netron 截图（真实界面，检查 `images` float32 [1,3,640,640] 与 `output` float32 [1,8400,85] 和三尺度 concat）。
2. 简历原稿与课上意见（才能出第二版；没有也不会编造 EKF/指标内容）。
3. 允许或亲自执行外部 SORT 基线（GPL，克隆到 `third_party/sort`，两个 pip 包装到 `third_party/pydeps`）。
4. 允许下载 YOLOX-M 权重（才能做 Nano/S/M 完整对照）。
5. 老师对本项目的 review 意见（如有）。
