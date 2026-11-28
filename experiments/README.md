# Experiments

One folder per experiment/pipeline. Each folder has `config.yaml` (budget, seeds, method hyperparameters) and optional notes. The library in `src/` does not depend on these files except at CLI time.

```powershell
python scripts/run.py --config 1node
python scripts/run.py --config 3node
python scripts/run.py --config continuous
python scripts/run.py --config spatial
python scripts/run_agentic_hjepa_benchmark.py --config experiments/agentic_psha/config.yaml
```

| Folder | Pipeline / Environment | Output |
|---|---|---|
| [`agentic_psha/`](agentic_psha/config.yaml) | End-to-end L0→L5 Agentic H-JEPA PSHA | `results/agentic_psha/` |
| [`eq_jepa/`](eq_jepa/config.yaml) | Prospective California EQ-JEPA forecaster | `results/eq_jepa/` |
| [`iter3/`](iter3/README.md) | H9/M2+ iterative cache & training experiments | `experiments/iter3/` |
| [`1node/`](1node/README.md) | 3 GMM arms | `results/1node/` |
| [`3node/`](3node/README.md) | 12-path logic tree | `results/3node/` |
| [`continuous/`](continuous/README.md) | 2-D Gaussian `θ` | `results/continuous/` |
| [`spatial/`](spatial/README.md) | ~1920-path portfolio | `results/spatial/` |

Legacy filenames (`config.yaml`, `config_3node.yaml`, `config_continuous.yaml`, `config_spatial.yaml`) in this directory still work.
