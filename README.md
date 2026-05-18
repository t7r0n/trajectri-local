# Trajectri Local

Trajectri Local is an offline, synthetic rheumatoid-arthritis response-trajectory workbench. It models longitudinal treatment response with a baseline molecular-signature modifier, serial clinical observations, calibrated switch-risk estimates, nearest-cohort retrieval, and a ChatRWD-style tool contract.

The project is not a medical device, not clinical decision support, and not trained on real patient data. All fixtures are deterministic synthetic data for engineering demonstration only.

## Quick Start

```bash
uv sync
uv run trajectri-local init-demo
uv run trajectri-local train
uv run trajectri-local predict fixtures/demo_patients/classic_tnfi_non_responder.json --horizon-weeks 36
uv run trajectri-local verify
uv run trajectri-local dashboard
```

Local API:

```bash
uv run trajectri-local serve --port 8810
```

## What It Builds

- Synthetic NETWORK-style RA cohort with 504 patients and longitudinal visits
- Discrete-time response hazard model with drug-class submodels
- Calibration report with C-index, Brier score, ICI, and baseline comparison
- Nearest-cohort retrieval over molecular and clinical trajectory features
- ChatRWD-style JSON tool schema and local FastAPI endpoint
- DuckDB run store, static dashboard, benchmark, and demo-pack export

## Outputs

- `runs/latest/trajectri.duckdb`
- `outputs/model_metrics.json`
- `outputs/predictions.json`
- `outputs/tool_schema.json`
- `outputs/dashboard.html`
- `outputs/demo_pack/`
