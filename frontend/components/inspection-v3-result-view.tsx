"use client";

import * as React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  FileText,
  Info,
  Layers,
  RefreshCw,
  Sliders,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PredictV3AutoResponse, PredictV3Response } from "@/lib/api";

interface InspectionV3ResultViewProps {
  data: PredictV3Response | PredictV3AutoResponse;
  originalImageUrl: string | null;
  onChangeProduct?: () => void;
}

function normalizeOverlaySrc(overlay: string | null | undefined, mime: string | null | undefined): string {
  if (!overlay) return "";
  if (overlay.startsWith("data:") || overlay.startsWith("http") || overlay.startsWith("blob:")) {
    return overlay;
  }
  return `data:${mime || "image/jpeg"};base64,${overlay}`;
}

export function InspectionV3ResultView({
  data,
  originalImageUrl,
  onChangeProduct,
}: InspectionV3ResultViewProps) {
  const [showOverlay, setShowOverlay] = React.useState(true);
  const [overlayOpacity, setOverlayOpacity] = React.useState(75);
  const [showTechDetails, setShowTechDetails] = React.useState(false);

  const isAuto = data.product_source === "model_predicted";
  const isAbstained =
    ("status" in data && data.status === "abstained") || data.decision === "abstained";

  if (isAbstained) {
    const autoData = data as PredictV3AutoResponse;
    return (
      <div className="space-y-5" data-testid="v3-result-view">
        <Card className="border-alert/50 bg-alert/5 dark:bg-alert/10" data-testid="v3-abstained-banner">
          <CardContent className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="outline" className="font-mono text-[11px] border-accent/40 text-accent">
                  Preview {data.recipe_id} Auto ({autoData.router_id})
                </Badge>
                <Badge variant="outline" className="font-mono text-[11px] border-border text-muted-foreground">
                  Status: Abstained (0 credits)
                </Badge>
              </div>
              <span className="font-mono text-xs text-muted-foreground">
                {data.latency_ms.toFixed(0)} ms
              </span>
            </div>

            <div className="space-y-2">
              <div className="text-lg font-heading font-bold text-alert flex items-center gap-2">
                <AlertTriangle className="h-5 w-5" />
                Inspection abstained / unavailable
              </div>
              {autoData.product_id && (
                <div className="text-xs font-mono text-foreground" data-testid="v3-model-selected-product">
                  Model-selected product: <span className="font-bold">{autoData.product_id}</span>
                </div>
              )}
              <p className="text-sm text-foreground">{data.inspector_text}</p>
              {autoData.abstain_reason && (
                <div className="text-xs font-mono text-muted-foreground">
                  Reason: {autoData.abstain_reason}
                </div>
              )}
            </div>

            <div className="text-[11px] font-mono text-muted-foreground">
              Automatic routing chooses among known products and does not verify unfamiliar objects. No anomaly or normal verdict, score, or overlay was generated.
            </div>

            {onChangeProduct && (
              <div>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  data-testid="v3-change-product-btn"
                  onClick={onChangeProduct}
                  className="font-mono text-xs gap-1.5"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Change product
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    );
  }

  const isAnomaly = data.decision === "anomaly";
  const decisionLabel = isAnomaly ? "Anomaly detected" : "No anomaly detected";
  const overlaySrc = normalizeOverlaySrc(data.anomaly_map_overlay, data.overlay_mime);
  const tech = data.technical_evidence;
  const scoreVal = data.score ?? 0;
  const thresholdVal = data.threshold ?? 0;
  const marginVal = data.signed_margin ?? scoreVal - thresholdVal;

  return (
    <div className="space-y-5" data-testid="v3-result-view">
      {/* 1. Primary Decision & Provenance Summary */}
      <Card
        className={
          isAnomaly
            ? "border-alert/50 bg-alert/5 dark:bg-alert/10"
            : "border-success/50 bg-success/5 dark:bg-success/10"
        }
      >
        <CardContent className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge
                variant="outline"
                className="font-mono text-[11px] border-accent/40 text-accent"
              >
                Preview {data.recipe_id} ({data.detector_id})
              </Badge>
              <Badge
                variant="outline"
                className="font-mono text-[11px] border-border text-muted-foreground"
              >
                Product: {data.product_id} ({data.product_source})
              </Badge>
            </div>
            <span className="font-mono text-xs text-muted-foreground">
              {data.latency_ms.toFixed(0)} ms
            </span>
          </div>

          {isAuto && (
            <div className="rounded-lg border border-accent/30 bg-surface p-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
              <div className="space-y-0.5">
                <div
                  data-testid="v3-model-selected-product"
                  className="text-sm font-mono font-bold text-foreground"
                >
                  Model-selected product: {data.product_id}
                </div>
                <p className="text-[11px] font-mono text-muted-foreground">
                  Automatic routing chooses among known products and does not verify unfamiliar objects.
                </p>
              </div>
              {onChangeProduct && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  data-testid="v3-change-product-btn"
                  onClick={onChangeProduct}
                  className="font-mono text-xs gap-1.5 shrink-0"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Change product
                </Button>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                {isAnomaly ? (
                  <AlertTriangle className="h-3.5 w-3.5 text-alert" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                )}
                Anomaly Decision
              </div>
              <div
                data-testid="v3-decision-label"
                className={`text-lg font-heading font-bold ${
                  isAnomaly ? "text-alert" : "text-success"
                }`}
              >
                {decisionLabel}
              </div>
              <div className="text-[11px] font-mono text-muted-foreground">
                Rule: score &gt; threshold (strict &gt;) • Typing: {data.typing_status}
              </div>
            </div>

            <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-accent" />
                Score vs. Threshold
              </div>
              <div className="text-lg font-heading font-bold font-mono text-foreground">
                {scoreVal.toFixed(6)} / {thresholdVal.toFixed(6)}
              </div>
              <div className="text-[11px] font-mono text-muted-foreground">
                Signed margin: {marginVal >= 0 ? "+" : ""}
                {marginVal.toFixed(6)}
              </div>
            </div>
          </div>

          {/* Inspector Explanation */}
          <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
              <FileText className="h-3.5 w-3.5 text-accent" />
              Inspector Explanation
            </div>
            {data.explanation_valid ? (
              <p
                data-testid="v3-inspector-text"
                className="text-sm text-foreground leading-relaxed"
              >
                {data.inspector_text}
              </p>
            ) : (
              <p
                data-testid="v3-explanation-unavailable"
                className="text-sm font-mono text-alert"
              >
                Explanation unavailable.
              </p>
            )}
          </div>
        </CardContent>
      </Card>

      {/* 2. Original Image & Spatially Aligned Overlay (Aspect-Ratio Preserved) */}
      <Card className="border-border bg-surface">
        <CardHeader className="py-3 px-4 border-b border-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <CardTitle className="text-sm font-heading font-semibold">
              Spatial Anomaly Localization
            </CardTitle>
            <p className="text-[11px] font-mono text-muted-foreground">
              {data.display_region_label}
            </p>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => setShowOverlay((v) => !v)}
              className="font-mono text-xs h-8 gap-1.5"
            >
              {showOverlay ? (
                <>
                  <Eye className="h-3.5 w-3.5" />
                  Overlay On
                </>
              ) : (
                <>
                  <EyeOff className="h-3.5 w-3.5" />
                  Original Only
                </>
              )}
            </Button>
            <label className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
              <span>Opacity {overlayOpacity}%</span>
              <input
                type="range"
                min={0}
                max={100}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                disabled={!showOverlay}
                aria-label="Anomaly overlay opacity"
                className="w-24 accent-accent cursor-pointer"
              />
            </label>
          </div>
        </CardHeader>
        <CardContent className="p-4 flex justify-center bg-secondary/20">
          <div className="relative inline-block max-w-full overflow-hidden rounded-md border border-border bg-black/5">
            {originalImageUrl ? (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={originalImageUrl}
                  alt="Original uploaded specimen"
                  data-testid="v3-original-image"
                  className="block max-h-[420px] w-auto h-auto object-contain"
                />
                {showOverlay && overlaySrc && (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img
                    src={overlaySrc}
                    alt="Aligned S0_58 anomaly localization overlay"
                    data-testid="v3-overlay-image"
                    style={{ opacity: overlayOpacity / 100 }}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity duration-150"
                  />
                )}
              </>
            ) : (
              /* eslint-disable-next-line @next/next/no-img-element */
              <img
                src={overlaySrc}
                alt="Aligned S0_58 anomaly localization overlay"
                data-testid="v3-overlay-image"
                className="block max-h-[420px] w-auto h-auto object-contain"
              />
            )}
          </div>
        </CardContent>
      </Card>

      {/* 3. Collapsible Technical Details */}
      {tech && (
        <Card className="border-border bg-surface">
          <CardHeader className="py-2.5 px-4 border-b border-border flex flex-row items-center justify-between">
            <CardTitle className="text-xs font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
              <Sliders className="h-3.5 w-3.5 text-accent" />
              Technical Details
            </CardTitle>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-expanded={showTechDetails}
              onClick={() => setShowTechDetails((v) => !v)}
              className="h-7 font-mono text-[11px] gap-1"
            >
              {showTechDetails ? (
                <>
                  Hide <ChevronUp className="h-3.5 w-3.5" />
                </>
              ) : (
                <>
                  Show <ChevronDown className="h-3.5 w-3.5" />
                </>
              )}
            </Button>
          </CardHeader>
          {showTechDetails && (
            <CardContent
              data-testid="v3-technical-details"
              className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono"
            >
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Decision Rule:</span>
                <span className="font-bold text-foreground">
                  {tech.decision_rule} (strict &gt;)
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Top-k Pooling:</span>
                <span className="text-foreground">
                  Top {tech.topk_support.k.toLocaleString()} /{" "}
                  {tech.topk_support.total_pixels.toLocaleString()} pixels
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">k-th Cutoff Value:</span>
                <span className="text-foreground">
                  {tech.topk_support.kth_cutoff_value.toFixed(6)}
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Ties at k-th Cutoff:</span>
                <span className="text-foreground">
                  {tech.topk_support.ties_at_kth_cutoff} (disclosed:{" "}
                  {tech.topk_support.tie_ambiguity_disclosed ? "yes" : "no"})
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Connected Components:</span>
                <span className="text-foreground">
                  {tech.topk_support.n_connected_components} (
                  {tech.topk_support.concentration_label},{" "}
                  {(tech.topk_support.largest_component_score_share * 100).toFixed(1)}% largest)
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Additive Reconstruction:</span>
                <span className="text-foreground">
                  {tech.topk_support.additive_score_reconstruction.toFixed(6)} (Δ{" "}
                  {tech.topk_support.reconstruction_abs_diff.toExponential(2)})
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Peak (orig / 448):</span>
                <span className="text-foreground">
                  ({tech.peak_and_display_region.peak_orig_yx.join(", ")}) / (
                  {tech.peak_and_display_region.peak_448_yx.join(", ")}) ={" "}
                  {tech.peak_and_display_region.peak_value.toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Original H×W:</span>
                <span className="text-foreground">
                  {tech.orig_hw[0]} × {tech.orig_hw[1]}
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Scale Attribution:</span>
                <span className="text-foreground">{tech.scale_attribution_status}</span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Artifact SHA-256 Prefix:</span>
                <span className="text-foreground">{tech.artifact_sha256_prefix}</span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Credits / ID:</span>
                <span className="text-foreground">
                  -{data.credits_consumed} CR ({data.credits_remaining} left) •{" "}
                  {data.prediction_id.slice(0, 8)}
                </span>
              </div>
              <div className="flex justify-between border-b border-border/50 pb-1.5">
                <span className="text-muted-foreground">Display Region Rule:</span>
                <span className="text-foreground truncate max-w-[240px]">
                  {tech.peak_and_display_region.display_region_rule}
                </span>
              </div>
              <div className="sm:col-span-2 flex items-start gap-2 text-[11px] text-muted-foreground pt-1">
                <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-accent" />
                <span>
                  S0_58 top-2,008 mean distance is not a calibrated probability; scale/branch
                  attribution is unavailable in this endpoint.
                </span>
              </div>
            </CardContent>
          )}
        </Card>
      )}
    </div>
  );
}
