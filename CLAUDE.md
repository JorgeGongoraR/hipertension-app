# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A Python/Streamlit web application for predicting hypertension risk. Users enter 34 patient health metrics, which are sent to an Azure Machine Learning Service endpoint for inference. The UI is in Spanish ("Predicción de Hipertensión").

## Development Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

No build step or test suite exists in this project.

## Architecture

The app has three modules:

- **[app.py](app.py)** — Streamlit entry point. Renders a form with 34 health metric fields organized in 4 sections (General, Lab, Other, Anthropometry), a collapsible config panel (URL, API key, timeout), and results display.
- **[api.py](api.py)** — Thin API client. Builds Bearer token headers, wraps patient data in Azure ML format (`{"Inputs": {"WebServiceInput0": [row]}}`), calls the endpoint, and parses `"Scored Labels"` / `"Scored Probabilities"` from the response.
- **[config.py](config.py)** — Centralized defaults for all 34 patient metrics and the Azure ML endpoint URL.

**Data flow:**
1. User fills form → submits
2. `api.py` packages data and POSTs to the Azure ML `/score` endpoint with Bearer token auth
3. Response parsed for prediction label and probability (shown as percentage)

## Key Details

- The Azure ML endpoint URL and API key are configured at runtime via the UI (not hardcoded); the default URL is defined in `config.py`.
- `api.py` uses `raise_for_status()` for HTTP errors and validates the response structure before accessing nested keys.
- Streamlit's built-in session state manages form widget values — no additional state management library is used.
