"""Smoke test script executing end-to-end inspection via the AVDD Python SDK against a live server."""

import os
import re
import sys
from pathlib import Path
import httpx

from avdd_client import AVDDClient, AuthenticationError, InsufficientCreditsError

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CREDS_FILE = BASE_DIR / ".creds"
SAMPLE_IMAGE = BASE_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "broken_large" / "000.png"
SERVER_URL = "http://localhost:8000"


def get_user_credentials():
    text = CREDS_FILE.read_text(encoding="utf-8")
    m = re.search(r"Email: user@gokulp\.online\s+Password:\s*([^\s]+)", text)
    if not m:
        raise ValueError("Could not extract user@gokulp.online password from .creds")
    return "user@gokulp.online", m.group(1).strip()


def obtain_api_key(client: httpx.Client, email: str, password: str) -> str:
    # 1. Login to obtain session cookie
    login_res = client.post(f"{SERVER_URL}/auth/login", json={"email": email, "password": password})
    if login_res.status_code != 200:
        raise RuntimeError(f"Login failed: {login_res.text}")
    csrf_token = login_res.json()["csrf_token"]

    # 2. Create API key
    key_res = client.post(
        f"{SERVER_URL}/api-keys",
        json={"label": "SDK End-to-End Smoke Test Key"},
        headers={"X-CSRF-Token": csrf_token},
    )
    if key_res.status_code != 201:
        raise RuntimeError(f"API key creation failed: {key_res.text}")
    return key_res.json()["raw_key"]


def main():
    print("=" * 70)
    print(">>> AVDD PYTHON SDK SMOKE TEST <<<")
    print("=" * 70)

    email, password = get_user_credentials()

    with httpx.Client() as session_client:
        raw_key = obtain_api_key(session_client, email, password)
        print(f"[OK] Generated API key for {email}: {raw_key[:14]}...")

    # Initialize SDK client
    with AVDDClient(api_key=raw_key, base_url=SERVER_URL) as client:
        print(f"[OK] Initialized AVDDClient targeting {SERVER_URL}")

        # 1. Successful prediction test
        print("\n--- Running Defect Prediction with Reasoning ---")
        result = client.predict(
            image_path=SAMPLE_IMAGE,
            include_reasoning=True,
        )

        print(f"Prediction ID:          {result.prediction_id}")
        print(f"Classification:         {result.classification.upper()}")
        print(f"Confidence:             {result.confidence:.3f}")
        print(f"Defect Type:            {result.defect_type}")
        print(f"Severity:               {result.severity}")
        print(f"Anomaly Score:          {result.anomaly_score:.3f}")
        print(f"Fusion Weights:         CNN={result.fusion_importance_weights.cnn_weight}, ViT={result.fusion_importance_weights.vit_weight}")
        print(f"Credits Consumed:       {result.credits_consumed}")
        print(f"Credits Remaining:      {result.credits_remaining}")
        print(f"Latency:                {result.latency_ms:.1f}ms")

        if result.reasoning:
            print(f"\nReasoning Source:       {result.reasoning.source}")
            print(f"Reasoning Synthesis:    {result.reasoning.text}")
            print("Reasoning Evidence Steps:")
            for step in result.reasoning.steps:
                print(f"  - {step}")

        # 2. Real Normal Bottle Test
        normal_image_path = BASE_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "good" / "000.png"
        print("\n--- Running Defect Prediction on Normal (Good) Bottle ---")
        norm_result = client.predict(
            image_path=normal_image_path,
            include_reasoning=True,
        )
        print(f"Prediction ID:          {norm_result.prediction_id}")
        print(f"Classification:         {norm_result.classification.upper()}")
        print(f"Confidence:             {norm_result.confidence:.3f}")
        print(f"Defect Type:            {norm_result.defect_type}")
        print(f"Severity:               {norm_result.severity}")
        print(f"Anomaly Score:          {norm_result.anomaly_score:.3f}")
        print(f"Credits Consumed:       {norm_result.credits_consumed}")
        print(f"Credits Remaining:      {norm_result.credits_remaining}")
        print(f"Latency:                {norm_result.latency_ms:.1f}ms")
        if norm_result.reasoning:
            print(f"Reasoning Source:       {norm_result.reasoning.source}")
            print(f"Reasoning Text:         {norm_result.reasoning.text[:120]}...")

        # 2. Test Invalid API key handling
        print("\n--- Testing AuthenticationError on Invalid API Key ---")
        try:
            bad_client = AVDDClient(api_key="avdd_live_invalid_key_1234567890", base_url=SERVER_URL)
            bad_client.predict(image_path=SAMPLE_IMAGE)
            print("[FAIL] Expected AuthenticationError but request succeeded!")
            sys.exit(1)
        except AuthenticationError as exc:
            print(f"[PASS] Caught expected AuthenticationError: {exc}")

    print("\n" + "=" * 70)
    print(">>> ALL SDK SMOKE TESTS COMPLETED SUCCESSFULLY <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
