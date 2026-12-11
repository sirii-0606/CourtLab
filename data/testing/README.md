# Held-out test pack

The [test manifest](test.jsonl) records 132 clips, their labels, source groups, relative paths, and SHA-256 checksums. The eight videos shipped in [videos](videos/) have per-file source, creator, license, and edit information in [sources.json](sources.json).

| Files | Attribution and terms |
| --- | --- |
| `alcaraz-wu-2026.mp4`, `sabalenka-zheng-2024.mp4` | Oleg Yunakov, CC BY-SA 4.0 |
| `davis-volley-error.mp4`, `davis-serve.mp4` | NaBUru38, CC BY-SA 4.0 |
| `ncaa-serve.mp4`, `ncaa-running-volley.mp4` | ZooTennis.com, CC BY 3.0 |
| `ned-japan-overhead-error.mp4`, `ned-japan-forehand.mp4` | Polygoon Hollands Nieuws and Nederlands Instituut voor Beeld en Geluid, marked public domain at source |

The other 124 files come from OpenSportsLab's localization and classification tennis releases. The classification card notes that the original broadcast footage remains subject to underlying rights and source terms. This checkout includes the full evaluation and individual embedding plots for inspection. [Localization source](https://huggingface.co/datasets/OpenSportsLab/soccernetpro-localization-tennis/tree/98b9eb70b0dfc60c7ae342309b466ba05d68765d) · [Classification source](https://huggingface.co/datasets/OpenSportsLab/OSL-cls-tennis-public#provenance-validation-and-license-declaration)

Run `python -m scripts.verify_test_pack` from the repository root to check the bundled videos and saved results. If you already have the original Court Lab test pack, copy its remaining files into `data/testing/videos/` and run `python -m scripts.verify_test_pack --full` before rerunning the held-out evaluation.
