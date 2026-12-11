# Credits and third-party notices

Court Lab is maintained in the [sirii-0606/CourtLab repository](https://github.com/sirii-0606/CourtLab). The source media and pretrained models below are credited to their respective creators. This repository has no project-wide software license. The terms listed here apply to the identified third-party material.

## Video clips and pose overlays

The eight published test clips credit Oleg Yunakov, NaBUru38, ZooTennis.com, and Polygoon Hollands Nieuws / Nederlands Instituut voor Beeld en Geluid. The media inventory records the original work, creator, license, and edits for each file. It also identifies the corresponding contact-frame overlays. [Video attribution and reuse terms](data/testing/README.md)

## Models

- Meta AI's **SAM 3D Body** by Xitong Yang and colleagues supplies the pose and mesh estimates. [Paper](https://arxiv.org/abs/2602.15989) · [Upstream repository](https://github.com/facebookresearch/sam-3d-body) · [SAM License at the pinned revision](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/LICENSE)
- Meta AI's **DINOv3** by Siméoni and colleagues supplies the middle-layer and final-layer visual features. [Paper](https://arxiv.org/abs/2508.10104) · [Upstream repository](https://github.com/facebookresearch/dinov3) · [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
- The published v4.2 bundle contains preprocessing, the Court Lab projection head, calibration, the training reference index, and the fitted UMAP projection. The two frozen Meta checkpoints are obtained separately from their model pages under the upstream terms. [SAM 3D Body checkpoint](https://huggingface.co/facebook/sam-3d-body-dinov3) · [DINOv3 checkpoint](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

## Data and methods

- **OpenSportsLab** published the tennis localization and classification datasets used for local training and testing. They trace back to *Spotting Temporally Precise, Fine-Grained Events in Video* by James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher, and Kayvon Fatahalian. The 124 broadcast test videos are kept in the local test pack. The public archive contains Court Lab's reviews, scores, and embedding plots for those entries. [Localization dataset](https://huggingface.co/datasets/OpenSportsLab/soccernetpro-localization-tennis) · [Classification dataset and rights notice](https://huggingface.co/datasets/OpenSportsLab/OSL-cls-tennis-public#provenance-validation-and-license-declaration) · [Original research repository](https://github.com/jhong93/spot)
- **F³Set-Tennis** by Zhaoyu Liu, Kan Jiang, Murong Ma, Zhe Hou, Yun Lin, and Jin Song Dong supplied reference event annotations for review and split matching. [ICLR paper](https://openreview.net/forum?id=vlg5WRKHxh) · [Dataset repository](https://github.com/F3Set/F3Set)
- **Tennis Shot Side-View and Top-View Data Set for Player Analysis in Tennis**, version 4, supplied controlled camera footage during development and fitting. The dataset is published under CC BY 4.0. [Dataset record and contributors](https://doi.org/10.17632/75m8vz7jr2.4)
- The metric space uses supervised contrastive learning, NumPy cosine retrieval, and UMAP visualization. Historical bundles store their reference vectors in a FAISS flat-index payload. [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) · [NumPy](https://numpy.org/) · [FAISS](https://github.com/facebookresearch/faiss) · [UMAP](https://umap-learn.readthedocs.io/)
