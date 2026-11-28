# Scripts

Thin entry points. Library code stays in `src/cvar_psha/`.

| Script | Purpose |
|---|---|
| `run.py` | Bandit/IS experiment CLI (`--config 1node\|3node\|continuous\|spatial` or a YAML path) |
| `run_deep_layer_audit.py` | End-to-end 12-gate L0→L5 statistical, physical, and CVaR audit (`deep_audit_summary.json`) |
| `run_agentic_hjepa_benchmark.py` | End-to-end 4-phase Agentic H-JEPA PSHA benchmark (`summary.json`, `SUMMARY.md`) |
| `render_deep_audit_figures.py` | Render the 8 deep-audit figures and `DEEP_AUDIT_REPORT.md` |
| `generate_agentic_plots_and_report.py` | Render the 4 benchmark phase figures and `SUMMARY.md` |
| `hazard_curve_example.py` | Mean + fractile hazard curves from one G-PMC and one JEPA-CVaR v2 run |
| `plot_hazard_curve.py` | Plot hazard curves from a continuous run |
| `plot_verdict_panels.py` | KS / policy summary figures from existing `results/*/summary.json` |

```powershell
python scripts/run.py --config 1node
python scripts/run_deep_layer_audit.py
python scripts/run_agentic_hjepa_benchmark.py
python scripts/render_deep_audit_figures.py
```
