# Third-party sources and distribution boundaries

This repository tracks setup scripts, configuration, documentation and non-content metadata. Data, upstream checkouts, weights, generated models, engines, course slides and raw local logs are excluded.

| Component | Source | Usage / terms |
|---|---|---|
| KITTI Tracking | https://www.cvlibs.net/datasets/kitti/eval_tracking.php | Obtain after official registration/login and applicable download terms; project documents CC BY-NC-SA 3.0, non-commercial. No images or labels committed. |
| KITTI publication | Geiger, Lenz, Urtasun, *Are we ready for Autonomous Driving?*, CVPR 2012 | Attribute the dataset in demonstrations and reports. |
| YOLOX | https://github.com/Megvii-BaseDetection/YOLOX | Upstream Apache-2.0; source tag 0.3.0 is fetched during image build. |
| YOLOX COCO weights | https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 | Official release weights; acquired into the export image, not Git. |
| TrackEval | https://github.com/JonathonLuiten/TrackEval | Upstream MIT; pinned commit in setup_data.sh. Downloaded code remains ignored. |
| TrackEval GT/examples | https://omnomnom.vision.rwth-aachen.de/data/TrackEval/data.zip | Public package linked in upstream README; underlying dataset rights still apply. No contents committed. |
| TensorRT container | https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt | NVIDIA Deep Learning Container License / applicable NVIDIA terms; installed by the user, not redistributed here. |
| Eigen, yaml-cpp, GoogleTest, OpenCV (C++) | apt packages inside `kitti-mot:runtime` (not vendored) | MPL-2.0 / MIT / BSD-3 / Apache-2.0; linked from the image, no source copied. |
| opencv-python-headless 4.10.0.84, pycocotools, scipy, onnxruntime, numpy | pip, inside `kitti-mot:dev` (`docker/Dockerfile.dev`) / the runtime image | Used by the independent Python reference, `tools/eval_detection.py` and the Hungarian cross-check; not vendored. |
| abewley/sort (original SORT) | https://github.com/abewley/sort | **GPL-3.0**. Only as an optional *external* baseline: it must be cloned into the git-ignored `third_party/sort`; no line of it is copied into this repository (`tools/run_external_sort.py` is our own adapter). **Not run yet: the clone/pip step was not permitted in the automated session; see docs/homework-coverage.md.** |
| filterpy 1.4.5 / lap 0.5.12 | PyPI | Dependencies of the original SORT only (MIT / BSD-2); installed with `--target third_party/pydeps` if the external baseline is run. |
| Docker Desktop | https://www.docker.com/legal/docker-subscription-service-agreement/ | User accepted for personal learning; determine applicability for another usage. |

Metadata hashes and reference metrics do not grant rights to redistribute their payloads. No license is invented for the supplied course/project template: confirm the template author's permission before redistribution or changing repository visibility. The GitHub repository was observed to be public on 2026-12-05, so nothing listed above as ignored may be added to it. Future vendoring or redistribution requires preserving the corresponding notices and terms.
