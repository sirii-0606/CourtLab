# Repository instructions

Build the local Python prototype described in [README.md](README.md). Keep extraction, annotation, training, evaluation, and placement modular. Use the same artifact and CLI contracts for the real and deterministic mock backends.

## Model and data rules

- Freeze SAM 3D Body and DINOv3. Train only the lightweight supervised contrastive projection head. Use SAM 3D Body for the hitter's pose and mesh. Keep SAM 3D Objects outside the pipeline.
- Track the intended hitter and align body and visual features across preparation, load, contact, and follow-through. Retain separate DINOv3 mid-layer spatial and final-layer semantic features.
- Read clip identities and split membership from manifests. Train on every usable labeled training clip and evaluate every test entry. Clip numbers and counts are examples. Keep source matches, recording sessions, duplicate footage, and alternate views of the same stroke together across the split.
- Fit preprocessing, the projection head, class centroids, the probability calibrator, the OOD threshold, and UMAP with training data only. Use grouped training folds for model selection and out-of-fold calibration. Evaluate against the frozen training bundle.
- Apply StandardScaler, PCA capped at 256 and the available training rank, and a 128-dimensional L2-normalized projection. Store normalized reference vectors as a NumPy matrix and use exact cosine search. Set the OOD threshold at the 95th percentile of training k-th cosine distances with each training embedding excluded from its own search. Use UMAP only to visualize embeddings.
- Keep verified additions in a placement retrieval gallery. Evaluation uses the training index. Placement scoring and OOD search also use the training reference set. Promotion changes which reference clips can appear in the top five.
- Keep reviewer labels, source outcome metadata, and contact annotations available for annotation and validation. The ordinary evaluation and placement path takes video and must work without those annotations. Track unreadable or unprocessable inputs as extraction failures.

## Acceptance checks

- Run the deterministic mock pipeline through the CLI, including saving and reloading a bundle, placing an arbitrary filename, and evaluating variable manifest sizes. Verify the 128-dimensional unit embedding, region, class scores, neighbor scores, OOD outputs, and placement plot.
- Verify split isolation and reproduce held-out outputs after adding a verified placement reference. Check that the addition can enter the top five for an eligible query.
- Report mock checks and real-video checks separately. Audit checkpoint access, hitter selection, contact timing, and pose visibility before claiming real-footage results.
