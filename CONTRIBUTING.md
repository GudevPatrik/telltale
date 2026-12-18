# Contributing

1. Fork, then `pip install -e ".[server,dev]"`.
2. `make lint test` must pass.
3. One topic per PR. Include a test for any new extractor, device adapter or metric.
4. **Never commit participant media or features**, even anonymised. `data/` is git-ignored.
5. Changes to `safety/` need two maintainer approvals.

### Adding a device
See [docs/DEVICES.md#6-adding-a-device](docs/DEVICES.md#6-adding-a-device).

### Adding a dataset
Add an entry to `configs/datasets.yaml` with its licence and a loader that writes the standard
`answers.csv` / `baseline.csv` layout from [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md).
