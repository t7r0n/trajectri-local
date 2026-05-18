# Security Review

## Scope

Local CLI, synthetic RA trajectory generator, deterministic hazard model, nearest-cohort retrieval, DuckDB run store, ChatRWD-style tool schema, local FastAPI app, dashboard, and demo-pack export.

## Assessment

The application is local-first and synthetic-only. It does not load credentials, contact clinical systems, call external model APIs, fetch remote patient data, or write global configuration. Generated state remains under `runs/` and `outputs/`, both ignored by git.

## Controls

- JSON inputs are parsed into Pydantic models.
- Model metrics and predictions are deterministic from committed synthetic fixtures.
- DuckDB writes use parameterized inserts.
- Dashboard rendering uses explicit Jinja autoescaping.
- The local API exposes only deterministic prediction over supplied JSON payloads.
- Runtime state, outputs, caches, and virtual environments are ignored by git.

## Focused Scan Results

Completed after implementation and validation.

- Threat model: local synthetic health-analytics workbench; main risks are accidental sensitive data inclusion, unsafe code execution, external calls, and public repository hygiene.
- Finding discovery: searched for credentials, non-product metadata, token patterns, subprocess/shell execution, pickle/eval/exec, network clients, sockets, and unsafe YAML loading.
- Validation: no reportable findings. The only network surface is the optional local FastAPI app bound to `127.0.0.1`; it accepts JSON payloads and returns deterministic synthetic predictions.
- Attack path analysis: no reachable credential use, external exfiltration, command execution, real patient-data ingestion, or clinical-system integration path exists.

Public release status: clear for a generic public repository after generated outputs, runs, `.venv`, caches, and screenshots are excluded.
