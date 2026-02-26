# AGENTS.md

## Cursor Cloud specific instructions

This is a single-package Python project (not a monorepo) for a **Sepsis Risk Simulation System**. All source code lives under `sepsis_simulation/`.

### Running the application

All CLI modes are documented in `sepsis_simulation/README.md`. Key commands run from `sepsis_simulation/`:

- **Comparison simulation:** `python3 main.py --mode comparison --n-septic 5 --n-stable 5`
- **Speed benchmark:** `python3 main.py --mode benchmark --n-patients 100`
- **Data generation:** `python3 main.py --mode generate --output data.csv`
- **Streamlit dashboard:** `streamlit run dashboard.py --server.port 8501 --server.headless true`

The system runs fully locally without a Cerebras API key (falls back to rule-based Bayesian inference). The `CEREBRAS_API_KEY` environment variable is optional.

### Linting

- `black --check .` (formatter check, from `sepsis_simulation/`)
- `flake8 . --max-line-length=120` (linter, from `sepsis_simulation/`)

Note: the existing codebase has pre-existing formatting issues with both tools.

### Testing

- `pytest` is listed as a dev dependency but **no test files exist** in the repository. `python3 -m pytest` runs successfully but collects 0 tests.

### Gotchas

- `~/.local/bin` must be on `PATH` for `streamlit`, `black`, `flake8`, and other pip-installed scripts to be found.
- The root `requirements.txt` includes `cerebras-cloud-sdk`; the sub-package `sepsis_simulation/requirements.txt` comments it out. Install the root one for full dependency coverage.
- The root `README.md` is a binary/corrupted file; use `sepsis_simulation/README.md` for documentation.
- No Docker, databases, or external services required. Everything runs in-process.
