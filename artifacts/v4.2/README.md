# Court Lab v4.2 evaluation archive

This archive contains the training report and review records, the full held-out evaluation, 131 individual UMAP plots, the combined map, and available pose overlays from the separately attributed test clips. The archived results report one tracking failure. The evaluation export retains the original scores and uses relative plot paths. The run metadata identifies the exact v4.2 bundle used.

The pose images are contact-frame stills with model mesh overlays. They use the attribution and terms recorded for the corresponding test clip. [Source and license records](../../data/testing/sources.json)

The bundle is a Python joblib artifact for the project's WSL runtime. It contains the learned projection and reference space. Install the foundation models separately using the instructions in the project README. Load joblib files only from trusted sources.

The review labels were graded for this pilot. The known limits include an imbalanced held-out set, tracking errors, and earlier iteration on the same test groups. [Milestone review](../../docs/MILESTONES.md#11-final-testing-review) · [Test pack](../../data/testing/README.md)
