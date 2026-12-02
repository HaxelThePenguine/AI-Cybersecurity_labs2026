# Lab 4 - Experiment logbook

One row per training run (every training or fine-tuning attempt, including failed or non-improving ones). Runs are numbered sequentially. Tasks 1-2 (data exploration, tokenization measurements), evaluation of a saved model and inference (Task 4) are not logged here and spend no budget. Hypotheses are written **before** running and are not rewritten afterwards; wrong hypotheses stay visible. Validation results are word-level (first token of each retained word): macro-F1 over the 7 tactics, accuracy, session fidelity and coverage. Device, epochs and elapsed training time are recorded in every row; times from different devices (local CPU/MPS vs Colab GPU) are not directly comparable. Fixed settings: seed 42, validation split and preprocessing as in `notes.md`.

**Budget:** ~12 runs. Rough guide: ~3 pre-trained BERT and targeted fixes (Task 3A), ~2 BERT from scratch (3B), ~3 UniXcoder (3C), ~4 freezing (3D).

| Run | Task | What we changed (one thing) | Why this run / hypothesis before running | Key result (val) | Device, epochs, time s | What we concluded |
| --- | --- | --- | --- | --- | --- | --- |
