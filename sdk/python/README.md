# AVDD Python Client SDK (`avdd-client`)

Official Python client library for the **DefectLens / Adaptive Vision Defect Detection** `/v1/predict` API.

> **Scope Note:** `avdd_client` (`0.1.0`) currently wraps `POST /v1/predict` (`PredictResult`, `ReasoningDetails`, `FusionImportanceWeights`). It does **not** yet implement `/v2/predict`, `/v3/predict`, or `/v3/predict/auto`; use direct `multipart/form-data` HTTP requests (see [docs/api.md](../../docs/api.md)) for `v2` and `v3`.

## Installation

```bash
pip install -e sdk/python
```

## Quick Start (`/v1/predict`)

```python
from avdd_client import AVDDClient, InsufficientCreditsError, AuthenticationError

with AVDDClient(
    api_key="avdd_live_YOUR_API_KEY",
    base_url="https://defectlens-api.gokulp.tech",
) as client:
    try:
        result = client.predict(
            image_path="path/to/bottle.png",
            include_reasoning=True,
        )
        print(result.classification, result.confidence, result.credits_remaining)
    except AuthenticationError as exc:
        print(f"Invalid API key: {exc}")
    except InsufficientCreditsError as exc:
        print(f"Out of credits: {exc.current_balance} available, {exc.required_credits} required.")
```
