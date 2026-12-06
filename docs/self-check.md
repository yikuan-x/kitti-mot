# 课件“常见错误”自查（s4 p3 检测代码、s5 p3 KF 代码）

没有提供老师对本项目的 review 意见，因此**不能声称“已解决老师所有意见”**。这里只对照课件上的两张错误清单，逐项指出本项目的实现位置和证明它的自建测试
（测试都是本仓库自己写的，课程没有提供模板；全部 142 个 CTest 用例通过，见 `docs/homework-coverage.md`）。

## s4 p3：检测代码常见错误

| 常见错误 | 本项目做法 | 证据 |
|---|---|---|
| 预处理转 RGB、除以 255、居中补边 | `src/preprocess.cpp`：保持 BGR、0–255 float32、NCHW，缩放后贴在左上角，其余补 114 | `Letterbox.BgrOrderNchwAndRawRange`、`Letterbox.PaddingIs114AndImageIsTopLeft`、`Letterbox.ResizeMatchesCvResizeLinear`；与独立 Python 参考同输入逐框一致（`docs/results.md` ②b） |
| decode 的 wh 忘记 exp；grid/stride 顺序与 8400 行不一致 | `src/postprocess.cpp`：xy=(raw+grid)×stride，wh=exp(raw)×stride，stride 8/16/32 依次、网格 y 外层 x 内层；锚点数由输入尺寸计算 | `Postprocess.DecodeFormulaStride16`、`StrideOrder8Then16Then32`、`WidthHeightUseExpNotRaw`、`AnchorCountMatchesInputSize`（640→8400，416→3549） |
| 只用 obj 没乘 cls；框没除以 r、没裁剪 | score=obj×cls（obj/cls 已 sigmoid，不再 sigmoid）；先过滤再除以 r，再裁剪到原图并剔除退化框 | `Postprocess.RestoreDividesByRatioWithoutOffset`、`ClipsToOriginalImageAndDropsDegenerate`、`NonFiniteOutputsAreRejected` |
| IoU/NMS 用 ≥ 而非 >；不分类别；不处理空输入和零面积 | 只有 IoU **大于**阈值才抑制，等于保留；按类别 NMS；空集/零面积/非法输入有定义 | `NmsGreedy.OverlapEqualToThresholdIsKept`、`NmsClassAware.DifferentClassesNeverSuppressEachOther`、`NmsGreedy.EmptyInput`、`ZeroAreaBoxesDoNotCrashOrSuppress`、`IoU.ZeroAreaBoxesDoNotProduceNaN` |
| 类别映射用了 COCO JSON 的 1/3 | 模型下标 0=Pedestrian、2=Car | `Postprocess.ClassMappingUsesModelIndices0And2` |
| TensorRT 用旧 API；未同步就读结果；输出尺寸写死 | `src/trt_engine.cpp`：`setTensorAddress` + `enqueueV3`，同一 stream 上 H2D→推理→D2H，`cudaStreamSynchronize` 之后才读主机缓冲；张量名/形状/dtype/体积来自 engine，不写死 | `TrtContract`、`TrtFp16Contract`（FP16 engine 的输入输出仍是 float32）、`TrtFp32VsOnnx`（最大绝对误差 8.19e-5） |

## s5 p3：KF 代码常见错误

| 常见错误 | 本项目做法 | 证据 |
|---|---|---|
| F 的速度加错分量；给 r 也加了速度 | `F=I7`，仅 F(0,4)=F(1,5)=F(2,6)=1；r 没有速度分量 | `Kalman.MatrixShapesAndStructure`、`PredictMovesPositionByVelocityAndGrowsCovariance` |
| H 写成 7×7，或漏掉 r | H 为 4×7 = [I4 \| 0]，观测 [cx,cy,s,r] | `Kalman.MatrixShapesAndStructure` |
| P 初值速度方差没放大 | P0=diag(1,1,1,1,1000,1000,1000) | `Kalman.DefaultNoiseMatricesFollowTheCourseSlide`；`pvel_10/100` 的 dev 对照（HOTA 几乎不变） |
| predict 漏加 Q，P 收敛到 0 | predict 里 P=FPFᵀ+Q；Q=diag(1,1,1,1,0.01,0.01,0.01)×scale | `Kalman.CovarianceStaysSymmetricAndPositiveDefinite`、`NoiseScalingParameters`、`LargerProcessNoiseTrustsTheObservationMore` |
| update 里 K 漏乘 S⁻¹；先更新 P 再算 K | 用 LDLT 线性求解 S⁻¹，K 基于**更新前**的 P，P 用 Joseph 形式并对称化 | `Kalman.GainUsesPreUpdateCovariance`、`MatchesIndependentNumpyReference`（与独立 NumPy 小例子对拍） |
| s+vs≤0 未处理，宽高变 NaN | predict 先检查 s+vs≤0 则 vs=0；转回框时 s/r 非法有明确处理；非法观测抛错 | `Kalman.AreaGuardPreventsNegativeArea`、`StateToBoxIsAlwaysFinite`、`InvalidObservationsThrow` |

限制：这些是单元测试和对拍，证明实现与课件公式一致；它们不证明参数在别的数据集上合适。
EKF 只在 `filter: ekf` 时启用，Jacobian 由 `KalmanEkf.JacobianMatchesCentralDifferencesOverManyScalesAndRatios` 用中心差分检查；dev 对照里 EKF 没有优于 KF（见 `docs/results.md`），因此不能据此宣称 EKF 带来精度收益。
