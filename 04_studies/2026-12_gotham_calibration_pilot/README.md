# Study: [descriptive name]

Status: planning; no experiments completed.

- Research question and link to its evidence:
- Intended contribution and closest prior work:
- Datasets, versions, terms, and provenance record:
- Baseline source and reproduction target:
- Environment setup and exact run command:
- Evaluation protocol and expected resource needs:
- Results, limitations, and manuscript link:

## Layout

- `data/raw/`: original downloads; preserve unchanged.
- `data/processed/`: derived data with recorded transformations.
- `src/`: reusable preprocessing, training, and evaluation code.
- `configs/`: versioned experimental settings.
- `notebooks/`: exploration; move final logic into reproducible scripts.
- `runs/`: per-run configuration, logs, seeds, timing, metrics, and environment details.
- `results/`: aggregate tables and figures tied to run IDs.
- `checkpoints/`: model weights and training state when useful.

Never commit restricted data or credentials. Keep exact data checksums and environment versions with the study.
