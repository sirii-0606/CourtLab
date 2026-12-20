# Third-Party Notices & Model Provenance — PitchLab

PitchLab builds on the following open-source models and libraries. Confirm each upstream license and access agreement before commercial deployment.

## Pretrained Models
- **SAM 3D Body** (Meta AI): Monocular 3D human body mesh and MHR70 pose estimator (`facebook/sam-3d-body-dinov3`, pinned revision `11aaa346c7204874a1cbafe3d39a979080b2c55a`). Governed by the upstream SAM License.
- **DINOv3** (Meta AI): Optional self-supervised visual backbone (`facebook/dinov3-vitb16-pretrain-lvd1689m` / `vitl16`), kept behind an ablation flag. Governed by the upstream DINOv3 License.
- **TorchVision SSDLite320 MobileNetV3-Large**: Lightweight CPU person detector (BSD-3-Clause).
- **Ultralytics YOLO** (optional adapter): Supported for custom cricket bat/ball detection weights when installed separately; review AGPL/Enterprise license terms before production use.

## Core Libraries & Tooling
- PyTorch, scikit-learn, UMAP-learn, OpenCV, imageio-ffmpeg, Pydantic, FastAPI, Uvicorn, Matplotlib, PyYAML, and CVAT (annotation export schema).
