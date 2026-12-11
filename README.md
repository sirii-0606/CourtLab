# Tennis shot quality assessment

This local Python prototype will place a single tennis stroke from phone or broadcast footage in a learned reference space. It will show a predicted quality region, comparable labeled strokes, and a marked position on a 2D map. The input is one intended stroke by one hitter. Serves, groundstrokes, volleys, overheads, and other tennis strokes can share the gallery.

The mock CLI is available. The real-video pilot uses the same commands and adds `inspect` for hitter tracking, estimated contact, and phase overlays. Follow the [milestone log](docs/MILESTONES.md) for verification results, dataset provenance, and checkpoint access status.

See the [third-party notices](THIRD_PARTY_NOTICES.md) for model, dataset, and research credits, and the [test media inventory](data/testing/README.md) for per-video and overlay reuse terms.

## Clone and open the results

```powershell
git clone https://github.com/sirii-0606/CourtLab.git
cd CourtLab
python -m pip install "imageio-ffmpeg>=0.5,<1"
python -m scripts.verify_test_pack
python -m scripts.serve_dashboard --open
```

The checkout includes the v4.2 model bundle, all 132 saved results, all 131 available embedding plots, and eight attributed videos. The remaining 124 video files belong to the local full test pack. Viewing archived results and playing the included clips works with the commands above. To run new GPU inference, complete the real-video setup below. [Test pack and attribution](data/testing/README.md) · [Saved results](artifacts/v4.2/README.md)

## Local testing website

Double-click `Start Court Lab.cmd` in the project folder to start the server and open [Court Lab](http://127.0.0.1:8765/). You can also run `python -m scripts.serve_dashboard --open` in Windows PowerShell. Keep the terminal open while you use the site. It uses the existing Ubuntu WSL GPU environment and listens only on this computer. Use `--port 8766` if port 8765 is in use.

To publish Court Lab on Vercel with full live GPU inference (200 MiB MP4 uploads, SAM 3D Body + DINOv3 Explainability Studio, and test reruns), follow the [Vercel + Modal deployment guide](deploy/README.md).

**Held-out results** opens the saved 132-clip run with an interactive UMAP scatter plot, clip playback, and individual scores. **Rerun test set** starts fresh evaluation and reports progress. **Test a new clip** accepts an MP4 of one intended stroke and shows its placement, class probabilities, OOD distance, and closest references. **Saved uploads** reopens those results. New jobs are stored under `runs/dashboard/`.

For your own test, upload one MP4 up to 200 MiB, with readable frame-rate metadata and at least six frames. Include the preparation, contact and follow-through. Trim a rally or match into individual strokes first. Check the contact overlay to confirm the intended hitter. Phone footage is accepted, but the v4.2 held-out set contains broadcast, match-stands and archival footage only. Court Lab retains the original file for inference and download and uses local H.264 playback copies under `runs/dashboard/playback/`. The dashboard Python environment uses `imageio-ffmpeg` from `requirements.txt` for these copies.

The [final review](docs/MILESTONES.md#11-final-testing-review) records the independent score audit, browser checks, measured quality and limitations of this pilot.

The [test manifest](data/testing/test.jsonl) records each original clip ID, relative video path, review label, and video SHA-256. Keep the manifest and `videos/` together when copying the full local set. In Court Lab, use **Held-out results** to download the manifest, evaluation report, or an available video. Run `python -m scripts.verify_test_pack --full` before rerunning the full evaluation.

To rerun the evaluation from the terminal on the saved v4.2 model, run this from the project folder in PowerShell.

```powershell
wsl -d Ubuntu -- bash scripts/run_real_wsl.sh dashboard-analysis --evaluate --manifest data/testing/test.jsonl --bundle runs/tennis-quality-v4.2-pilot300.joblib --output runs/testing-v42
```

## Workflow

| Command | Input and output |
| --- | --- |
| Extract and annotate | Read a clip and track the hitter. Show the SAM 3D Body mesh overlay alongside the original video. Save features and resumable review records. |
| Train | Read the training manifest and fit a reusable embedding bundle on all usable labeled clips in it. |
| Evaluate | Read the held-out manifest and score each clip against the frozen training gallery. Save a per-clip result or extraction failure and an aggregate report. |
| Place | Read one new video. Return its region, calibrated class probabilities, cosine similarities to both class centroids, k-th neighbor distance and threshold, up to five references with cosine similarities, and a UMAP plot. |
| Promote | Add a human-verified clip to the retrieval gallery for subsequent placement runs. |

SAM 3D Body (`facebook/sam-3d-body-dinov3`) provides pose parameters, 3D joints, and meshes. DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, with ViT-L/16 configurable) contributes middle-layer spatial features and final-layer semantic features. Both are frozen. The extractor uses the same ordered preparation, load, contact, and follow-through phases for both feature streams. Body cues such as shoulder turn and elbow motion are interpreted in the context of the stroke.

The projection head maps the fused features to a 128-dimensional unit embedding after standardization and PCA. NumPy stores the normalized reference vectors and computes exact cosine similarities for Deep k-NN and nearest-neighbor retrieval. In-distribution results are `GOOD_SHOT` or `NOT_GOOD_SHOT`. An embedded clip beyond the OOD threshold gets `OUT_OF_DISTRIBUTION`. A failed extraction gets a separate status with a reason. Calibration fits grouped, out-of-fold centroid margins in the 128-dimensional space. The training-only UMAP projection produces 2D plots. Existing Court Lab bundles load without installing FAISS.

## Data and annotation

Use split manifests to describe the available data. Track a stable clip ID and path, the source or recording group, and the split. Record athlete ID, session ID, camera source, and stroke type when known. Group whole matches or recording sessions and keep alternate views of the same stroke in the same split. Reserve the held-out groups before model fitting. Sample counts and clip filenames may vary.

F³Set-Tennis is the proposed broadcast source. Its contact timestamps and outcome labels can help reviewers prepare and verify clips. The NKUST paired-view forehands can help check placement consistency across camera angles. Representative phone footage across stroke types remains a data requirement for measuring phone performance. Confirm source footage access and pose visibility during the pilot. [F³Set-Tennis access instructions](https://github.com/F3Set/F3Set/blob/main/data/f3set-tennis/README.md) · [NKUST dataset](https://data.mendeley.com/datasets/75m8vz7jr2/4)

Record the mechanics assessment and observed outcome separately.

| Reviewer assessment | Training label |
| --- | --- |
| Sound mechanics for the stroke, including a well-executed miss | `good` |
| A clear technical fault compromises the stroke, even if the ball lands in | `not_good` |
| Borderline mechanics with a known outcome | `good` if the stroke succeeds, `not_good` if it fails |
| Mechanics cannot be judged, or the outcome of a borderline stroke is unknown | Skip |

Use `g` for good, `n` for not good, `s` to skip, and `q` to save and quit. Review sample labels for each stroke family before bulk annotation.

## Implementation order

1. Prove the local CLI and artifact round trip with a deterministic mock backend and an automated end-to-end test.
2. Audit real clips and checkpoint access. Check that the extractor identifies the hitter and aligns the same stroke phases on phone and broadcast footage. Use known contact frames to verify video-only alignment.
3. Connect the frozen backbones and resumable annotation. Train and calibrate using grouped validation within the training split, then fit the final projector on all eligible training clips.
4. Batch-evaluate the frozen bundle. Save per-clip outputs and summarize coverage, OOD rejection rate, balanced accuracy on accepted labeled clips, and probability calibration with Brier score. Report sample counts and results for phone and broadcast footage.
5. Verify that promotion can change an individual query’s top-five references while evaluation continues to reproduce the original training-gallery results.

## Run the mock milestone

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Provide one record per line in each UTF-8 JSONL manifest. Resolve video paths relative to the manifest. For example, a training row can be:

```json
{"clip_id":"serve-a","path":"clips/serve-a.mp4","group":"match-17","label":"good","camera":"broadcast","stroke_type":"serve"}
```

Use both quality labels and enough independent training groups for grouped calibration. Supply at least four usable training clips and more training clips than the chosen OOD neighbor count. Use matching group, session, or stroke identifiers for related footage across manifests so overlap checks can catch it. Test labels are optional for placement and required for quality metrics. Load bundles generated locally or from a trusted source.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m shot_prototype extract sample.mp4 --backend mock --output runs/features.npz
& $py -m shot_prototype annotate --manifest train.jsonl --output runs/reviews.json
& $py -m shot_prototype train --backend mock --manifest train.jsonl --reviews runs/reviews.json --held-out test.jsonl --bundle runs/space.joblib
& $py -m shot_prototype evaluate --manifest test.jsonl --bundle runs/space.joblib --output runs/eval
& $py -m shot_prototype place sample.mp4 --bundle runs/space.joblib --output runs/query
& $py -m shot_prototype promote verified.mp4 --clip-id ref-new --verified-label good --bundle runs/space.joblib
```

In mock review, use `1`–`3` to enter the mechanics grade, `0` for unreadable, and `4`–`6` to enter outcome. Apply the label with the existing review keys. To train from labels already in the manifest, omit `--reviews`. Use a new bundle filename for each retraining run.

## Run the real-video pilot

Use Linux or Ubuntu WSL with Python 3.11 and a CUDA-enabled PyTorch/TorchVision pair. SAM 3D Body runs on CUDA with its body decoder. The lightweight tracker runs on CPU. DINOv3 uses CUDA with `--dino-device auto` when memory is available and can fall back to CPU. Set up an isolated environment using Meta's installation guide. Install `requirements-real.txt` and use the source revision recorded in the milestone log. [Meta's setup guide](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/INSTALL.md)

On this Windows workspace, `scripts/setup_real_wsl.sh` is the reproducible WSL setup path. With uv on your WSL PATH, run it from Ubuntu and activate the environment it prints. The installer checks both the Meta source import and CUDA. The script uses the CUDA 12.8 wheels published by PyTorch. [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/)

From the repository root in Ubuntu WSL, fetch the pinned Meta source and set up the environment.

```bash
mkdir -p .vendor
git clone https://github.com/facebookresearch/sam-3d-body.git .vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94
git -C .vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94 checkout b5c765a0d89d789985e186d396315e7590887b94
bash scripts/setup_real_wsl.sh
```

Request access to both model repositories and authenticate with `hf auth login` inside the environment you will run. The CLI fetches the pinned snapshots and reuses the local Hugging Face cache. [SAM 3D Body access](https://huggingface.co/facebook/sam-3d-body-dinov3) · [DINOv3 access](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

The dashboard worker uses the local cache. Run one placement with network access in WSL to populate it before your first browser upload.

```bash
HF_HUB_OFFLINE=0 bash scripts/run_real_wsl.sh place data/testing/videos/sabalenka-zheng-2024.mp4 --bundle runs/tennis-quality-v4.2-pilot300.joblib --output runs/first-placement
```

From the project root, point `PYTHONPATH` at the pinned Meta source directory. Use these commands from the active CUDA environment.

```bash
export PYTHONPATH="$PWD/.vendor/sam-3d-body-b5c765a0d89d789985e186d396315e7590887b94"
export TORCH_HOME="$PWD/.models"
python -m shot_prototype inspect runs/nkust-pilot/OSS01.mp4 --output runs/pilot/track --detector-only
python -m shot_prototype inspect runs/nkust-pilot/OSS01.mp4 --output runs/pilot/body
python -m shot_prototype inspect runs/nkust-pilot/OST01.mp4 --contact-frame 58 --output runs/pilot/top
python -m shot_prototype extract runs/nkust-pilot/OSS01.mp4 --backend real --output runs/pilot/features.npz
python -m shot_prototype annotate --backend real --manifest train.jsonl --output runs/real-reviews.json
```

Add `--contact-frame` to a full inspection when you have a verified zero-based frame number. The report compares it with the contact proxy after processing the video. The proxy uses sustained torso-relative wrist motion from SAM's 3D joints and their image projections. Inspect the four saved phase images for pose visibility, hitter identity, and timing. Real annotation displays these mesh views below the original clip.

For training, use `train --backend real` and a new bundle filename. Select `--dino-size vitl16` on the extract or train command if you have access to the larger checkpoint. The training bundle records the chosen variant and frame sample count for later evaluation and placement.

## Prepare real data and train

The two pretrained backbones are frozen. Train the projection head on reviewed `good` and `not_good` examples. The final fit will use every eligible training clip. Separate whole recording groups before review and keep alternate views of each stroke together.

```bash
# Stage four paired forehands for an initial review.
python -m shot_prototype prepare-nkust --archive data/nkust-v4/nkust-v4.zip --output data/nkust-v4/pilot --per-category 1

# Cut F³Set single strokes when matching local source videos are available.
python -m shot_prototype prepare-f3set --annotations data/f3set-tennis --videos data/f3set-tennis/matches --output data/f3set-clips --max-per-match 3

# Audit pose coverage and compare to any contact reference in the manifest.
python -m shot_prototype audit-pose --manifest data/match-test/held-out.jsonl --samples 13 --output runs/match-test/pose-audit
```

Each F³Set source MP4 uses its match ID from `data/f3set-tennis/videos.csv` as the filename and the frame rate in the annotations. The importer keeps the published test matches separate, cuts each stroke around its annotated contact, and reports missing matches and failed clips. The sample options limit preparation for an audit. Omit them to prepare all available clips.

The review manifest can carry `source_outcome`, a zero-based `contact_frame`, and `hitter_side` (`near` or `far`). The reviewer can compare the mesh with the expected hitter and skip incorrect overlays. Look at the player's balance, torso rotation, arm and leg angles, and movement through contact and recovery. Use the clip for racket and ball evidence when visible. Keep separate review files for training and test clips.

```bash
python -m shot_prototype annotate --backend real --manifest train.jsonl --output runs/train-reviews.json
python -m shot_prototype annotate --backend real --manifest test.jsonl --output runs/test-reviews.json
python -m shot_prototype cache-features --backend real --manifest train.jsonl --held-out test.jsonl --feature-cache runs/raw-features --output runs/feature-cache.json --dino-device auto
python -m shot_prototype check-data --manifest train.jsonl --reviews runs/train-reviews.json --held-out test.jsonl --held-out-reviews runs/test-reviews.json
python -m shot_prototype train --backend real --manifest train.jsonl --reviews runs/train-reviews.json --held-out test.jsonl --bundle runs/real-space.joblib --feature-cache runs/raw-features --dino-device auto --head-device auto
python -m shot_prototype evaluate --manifest test.jsonl --reviews runs/test-reviews.json --bundle runs/real-space.joblib --output runs/real-evaluation
```

`cache-features` saves frozen per-clip features while review is pending and reports any extraction failures. Its video digest, backend version, and settings must match `train` to get a cache hit. A label change can reuse frozen features. `check-data` verifies file access and split overlap before decoding. With the default three OOD neighbors, training needs at least four usable reviewed clips and each label must appear in at least two independent training groups. This is a software minimum for a smoke test. Use a larger and more varied reviewed dataset for the final gallery.

For a run with a required dataset size, pass `--min-training-clips` to both `check-data` and `train`. The fit checks this floor again after video feature extraction. Alternate views with the same `stroke_id` contribute one stroke toward the floor. Evaluation reports results by match group and each class's recall with OOD rejections and extraction failures included in the denominator.

The expanded broadcast review uses `data/rubric-v4/train.jsonl` and `data/rubric-v4/test.jsonl` with `runs/rubric-v4/verified-train-reviews.json` and `runs/rubric-v4/verified-test-reviews.json`. `python -m scripts.prepare_v4_review` builds numbered contact sheets for the unreviewed broadcast clips with the outcome cues hidden. Review balance, support, reach and recovery first. For borderline mechanics, use an outcome visible in the footage or verified against the exact source event. [Expanded review procedure](docs/MILESTONES.md#7-expanded-broadcast-review-and-training-preflight)

For repeat testing with the saved v4.2 model, use `data/testing/test.jsonl`. Its 132 videos and review labels match the original held-out manifest. The manifest passed clip ID, recording group, session, stroke ID, and video SHA-256 overlap checks against the final fit and the full reserved training pool. The evaluation output folder contains `progress.json` with the current clip and completed count. The final results are written to `evaluation.json`.

The probability calibrator uses out-of-fold cosine margins from the training groups and gives both labels equal weight. Equal centroid similarity maps to 50%. For current real-video bundles, the training folds also select the minimum probability needed to call a shot `NOT_GOOD_SHOT`. Selection favors fewer false alarms while retaining at least 85% of correctly flagged negatives at the original 50% cutoff in the training folds. Placement JSON reports the cutoff and both probabilities. OOD rejection uses the independent training k-nearest-neighbor threshold.

The real tracker searches lower overlapping crops if a strong foreground candidate is missing and uses coherent SAM 3D wrist travel around the estimated strike to rank competing candidates. The audited evaluator saves the contact mesh used for each score, a UMAP plot per clip, and a combined `held-out-embeddings.png` showing the reviewed and ungraded test clips on the same training map.

New real-video fits use extractor version 6, which includes optical-flow evidence across up to four missing samples on the same track. Previously fitted bundles keep their original optical-flow sampling behavior. The detector-only audit uses the same candidate selection as full analysis for the selected extractor.

If automatic placement selects another person, `place --hitter-roi LEFT TOP RIGHT BOTTOM` lets you restrict detection to the part of the video containing the intended hitter throughout the stroke. Use coordinates between 0 and 1, measured from the top-left corner. SAM and DINOv3 still use the original video frames. The saved result records the region you supplied.

The local review queue is `data/training-review/train.jsonl`. The independent match pilot is `data/match-test/held-out.jsonl`. The milestone log records their sources, audit results, and the command to train from the local GPU cache. [Milestones](docs/MILESTONES.md)

To resume review for one recording group, add `--group GROUP_ID` to `annotate`. To correct an earlier decision, add `--revisit CLIP_ID` and repeat the flag for any other clips to reopen. Use the same review file. The saved grade appears when reopening a clip, and quitting before saving a new decision keeps the existing review.

Use `--dino-device cuda` to require GPU inference or `--dino-device cpu` to keep DINOv3 on the CPU. The head uses CUDA automatically for larger training batches when available. Use `--head-device cuda` to test head fitting on the GPU explicitly. The saved projection head runs on CPU at evaluation and placement time.
During video analysis, Court Lab shows candidate SAM 3D Body meshes and the sampled-frame count. After selecting the hitter it shows the estimated contact overlay while DINOv3 extracts features. Under **Test a new clip → Saved uploads**, search for a clip to play it, see its contact overlay and UMAP plot, or inspect a tracking failure. The completed 132-clip held-out upload run contains 128 newly processed entries and four verified earlier placements. [Upload results](runs/dashboard/68d1d2714af343c7aef665ccaf093464/held-out.json)
