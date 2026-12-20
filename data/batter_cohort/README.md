# Batting cohort

106 local research clips derived from the train partition of [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot). The archive lists Apache-2.0. Keep broadcast media local. The MP4 files are transcodes. The source AVI hashes, archive members, shot categories and MP4 hashes are recorded in index.csv. No clip was sourced from the 60 evaluation inputs.

Contains information from [Cricsheet](https://cricsheet.org/) which is made available under the [ODC Attribution License](CRICSHEET-LICENSE.txt). First-frame score strips were transcribed and joined to match delivery records. The batter registry IDs, match IDs and run outcomes depend on those joins. A unique match can still be mistaken if the scoreboard lags or the transcription is wrong. Runs are scoring labels only. Both contact and technique quality remain unknown.

Use train.jsonl and validation.jsonl. The split holds out three players and their matches. checks.json includes a separate external probe of 60 clips with placeholder IDs. Actual player and session independence from those 60 cannot be certified. They are excluded from fitting. Two confirmed pilot duplicates were excluded. The estimated impact event is a conservative first excluded video frame, pending review with three frames of timing uncertainty. No synchronized second view exists.

See [the handoff](../../docs/BATTER_RETRAIN_HANDOFF.md) for commands and limitations.
