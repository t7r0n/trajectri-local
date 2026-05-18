# Trajectri Local

Trajectri Local is an offline, synthetic rheumatoid-arthritis response-trajectory workbench. It models longitudinal treatment response with a baseline molecular-signature modifier, serial clinical observations, calibrated switch-risk estimates, nearest-cohort retrieval, and a ChatRWD-style tool contract.

The project is not a medical device, not clinical decision support, and not trained on real patient data. All fixtures are deterministic synthetic data for engineering demonstration only.

## Engineering target

Local synthetic longitudinal response-trajectory model for rheumatoid arthritis treatment support demos.

## How it works

- Models the `trajectri-local` workflow with deterministic fixtures and seeded failure cases.
- Turns the core claim in `Trajectri Local` into explicit gates that can fail a local run.
- Stores enough `Trajectri Local` evidence for a reviewer to inspect the decision path.
- Keeps `trajectri-local` offline, reproducible, and independent of hosted services.

## Run the system

```bash
uv sync
uv run trajectri-local init-demo
uv run trajectri-local train
uv run trajectri-local predict fixtures/demo_patients/classic_tnfi_non_responder.json --horizon-weeks 36
uv run trajectri-local verify
uv run trajectri-local dashboard
```

```bash
uv run trajectri-local serve --port 8810
```

## Evidence to inspect

- `runs/latest/trajectri.duckdb`
- `outputs/model_metrics.json`
- `outputs/predictions.json`
- `outputs/tool_schema.json`
- `outputs/dashboard.html`
- `outputs/demo_pack/`

## Validation

```bash
uv run ruff check .
uv run pytest -q
uv run trajectri-local verify
```

## Data boundary

`Trajectri Local` checks in synthetic fixtures only. Runtime state, dashboards, caches, virtual environments, and generated packs stay out of git.
