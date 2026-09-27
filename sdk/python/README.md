# AVDD Python Client SDK (`avdd-client`)

Official Python client library for the **Adaptive Vision Defect Detection (AVDD)** API.

## Installation

Install in editable development mode:

```bash
pip install -e sdk/python
```

Or standard install:

```bash
pip install ./sdk/python
```

## Quick Start

```python
from avdd_client import AVDDClient, InsufficientCreditsError, AuthenticationError

# Initialize client with your API key
client = AVDDClient(
    api_key="avdd_live_YOUR_API_KEY",
    base_url="http://localhost:8000",
)

try:
    # Run defect prediction on an image
    result = client.predict(
        image_path="path/to/bottle.png",
        include_reasoning=True,
    )

    print(f"Classification: {result.classification}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Severity: {result.severity}")
    print(f"Defect Type: {result.defect_type}")
    print(f"Credits Remaining: {result.credits_remaining}")

    if result.reasoning:
        print(f"\nReasoning Synthesis:\n{result.reasoning.text}")
        print("Steps:")
        for step in result.reasoning.steps:
            print(f"  {step}")

except AuthenticationError as exc:
    print(f"Invalid API key: {exc}")
except InsufficientCreditsError as exc:
    print(f"Out of credits: {exc.current_balance} available, {exc.required_credits} required.")
finally:
    client.close()
```

## Features

- **Automatic Authentication**: Configures `Authorization: Bearer <api_key>` header for all programmatic requests.
- **Typed Models**: Full dataclasses for `PredictResult`, `ReasoningDetails`, and `FusionImportanceWeights`.
- **Granular Exception Handling**:
  - `AuthenticationError`: 401 Unauthorized
  - `InsufficientCreditsError`: 402 Payment Required (with `.current_balance` and `.required_credits`)
  - `ValidationError`: 400 / 422 Bad Request
  - `ServerError`: 5xx
- **Context Manager Support**: Supports `with AVDDClient(...) as client:` for automatic connection cleanup.
