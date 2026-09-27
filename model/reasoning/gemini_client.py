"""Gemini API client wrapper for multimodal diagnostic reasoning."""

import logging
import os
from typing import Any, Dict, List, Optional, Union

from PIL import Image
from pydantic import ValidationError

from model.reasoning.schema import ReasoningOutput

logger = logging.getLogger(__name__)

# Default model preferences as of mid-2026
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.6-flash"


class GeminiClient:
    """Thin wrapper around google-genai SDK for multimodal structured reasoning."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        """Initialize Google GenAI client.

        Args:
            api_key: Optional API key override. If None, the SDK automatically reads
                     GEMINI_API_KEY from the environment.
        """
        self._client = None
        self._api_key = api_key
        self._verified_models: Optional[List[str]] = None

    def _get_client(self):
        """Lazily initialize genai.Client."""
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:
                raise ImportError(
                    "The 'google-genai' package is required. Install via 'pip install google-genai'."
                ) from e

            # genai.Client() automatically reads GEMINI_API_KEY from the environment if api_key is None
            if self._api_key:
                self._client = genai.Client(api_key=self._api_key)
            else:
                self._client = genai.Client()
        return self._client

    def list_available_models(self) -> List[str]:
        """Query the Gemini API for supported model identifiers."""
        client = self._get_client()
        try:
            pager = client.models.list()
            models = [m.name for m in pager if m.name]
            self._verified_models = models
            return models
        except Exception as e:
            logger.warning(f"Could not fetch models list from Gemini API: {e}")
            return []

    def generate(
        self,
        evidence_text: str,
        overlay_image: Optional[Image.Image] = None,
        config: Optional[Dict[str, Any]] = None,
        system_instruction_addon: Optional[str] = None,
    ) -> ReasoningOutput:
        """Generate structured multimodal diagnostic reasoning adhering to ReasoningOutput.

        Args:
            evidence_text: Structured textual telemetry from EvidencePackage.to_prompt_text().
            overlay_image: PIL Image with anomaly heatmap blended on original input.
            config: Configuration dictionary (keys: 'model', 'fallback_model', 'mock', etc.).
            system_instruction_addon: Optional correction instruction to enforce consistency during retries.

        Returns:
            Validated ReasoningOutput instance.
        """
        cfg = config or {}
        is_mock = cfg.get("mock", False)

        if is_mock:
            return self._generate_mock(evidence_text)

        client = self._get_client()
        from google.genai import types

        model_name = cfg.get("model", DEFAULT_MODEL)
        fallback_model = cfg.get("fallback_model", FALLBACK_MODEL)

        base_system_prompt = (
            "You are an expert industrial quality assurance vision diagnostic inspector. "
            "Analyze the provided inspection image (which features a semi-transparent anomaly localization "
            "heatmap overlay) along with the structured pipeline telemetry. "
            "Formulate a rigorous, grounded diagnostic assessment adhering strictly to the JSON schema. "
            "In your 'observations' list, every observation must explicitly cite its evidence source in brackets "
            "(e.g., '[Anomaly Score]', '[Stage 3]', '[Multiscale Fusion]', or '[Visual Overlay]'). "
            "Ensure 'verdict_class' strictly reflects the pipeline telemetry verdict."
        )

        if system_instruction_addon:
            system_prompt = f"{base_system_prompt}\n\n{system_instruction_addon}"
        else:
            system_prompt = base_system_prompt

        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=ReasoningOutput,
            temperature=0.2,
        )

        prompt_parts: List[Union[str, Image.Image]] = []
        if overlay_image is not None:
            prompt_parts.append(overlay_image)
        prompt_parts.append(evidence_text)

        # Attempt with primary model, then optional fallback
        models_to_try = [model_name]
        if fallback_model and fallback_model != model_name:
            models_to_try.append(fallback_model)

        last_exception = None
        for m_name in models_to_try:
            try:
                # Strip prefix if needed (e.g. models/gemini-... -> gemini-...)
                clean_name = m_name.replace("models/", "")
                logger.info(f"Invoking Gemini model: {clean_name}")

                response = client.models.generate_content(
                    model=clean_name,
                    contents=prompt_parts,
                    config=gen_config,
                )

                if response.parsed is not None and isinstance(response.parsed, ReasoningOutput):
                    return response.parsed
                elif response.text:
                    return ReasoningOutput.model_validate_json(response.text)
                else:
                    raise ValueError(f"Empty response received from Gemini model {clean_name}")

            except Exception as e:
                last_exception = e
                logger.warning(f"Error calling model '{m_name}': {e}. Attempting next model if available...")

        raise last_exception if last_exception is not None else RuntimeError("Failed to generate reasoning.")

    def _generate_mock(self, evidence_text: str) -> ReasoningOutput:
        """Produce canned ReasoningOutput for deterministic offline testing."""
        is_anomalous = "PIPELINE VERDICT: ANOMALOUS" in evidence_text.upper()

        if is_anomalous:
            defect = "anomaly"
            for candidate in ["broken_large", "broken_small", "contamination", "crack", "scratch"]:
                if candidate in evidence_text.lower():
                    defect = candidate
                    break

            return ReasoningOutput(
                observations=[
                    f"[Visual Overlay] Localized heatmap anomaly detected on the component surface.",
                    f"[Stage 3] RoI sub-classification identified defect characteristics consistent with '{defect}'.",
                    f"[Multiscale Fusion] Feature gating indicates strong cross-branch agreement between CNN and ViT.",
                ],
                reasoning=(
                    f"The inspection visual overlay reveals localized surface irregularities. Telemetry aligns "
                    f"with Stage 3 sub-classifier findings, confirming the presence of a {defect} defect."
                ),
                verdict_class="anomalous",
                verdict_defect_type=defect,
                confidence_commentary="Pipeline demonstrates high cross-branch confidence with consistent evidence.",
            )
        else:
            return ReasoningOutput(
                observations=[
                    "[Visual Overlay] Inspection surface exhibits uniform texture with no localized heatmap elevation.",
                    "[Anomaly Score] Localization score remains well below the nominal acceptance threshold.",
                    "[Multiscale Fusion] Balanced gate distribution confirms standard structural integrity.",
                ],
                reasoning=(
                    "No localized or global defect signatures were detected across the inspection area. "
                    "The surface meets all nominal quality specifications."
                ),
                verdict_class="normal",
                verdict_defect_type=None,
                confidence_commentary="High certainty normal rating based on clean telemetry and uniform visuals.",
            )


# Module-level singleton
_default_gemini_client: Optional[GeminiClient] = None


def get_gemini_client(api_key: Optional[str] = None) -> GeminiClient:
    """Retrieve or construct the singleton GeminiClient instance."""
    global _default_gemini_client
    if _default_gemini_client is None or api_key is not None:
        _default_gemini_client = GeminiClient(api_key=api_key)
    return _default_gemini_client
