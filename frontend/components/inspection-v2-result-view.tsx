"use client";

import * as React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  EyeOff,
  Info,
  Layers,
  Sliders,
  Tag,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PredictV2Response } from "@/lib/api";

interface InspectionV2ResultViewProps {
  data: PredictV2Response;
  originalImageUrl: string | null;
}

export function InspectionV2ResultView({
  data,
  originalImageUrl,
}: InspectionV2ResultViewProps) {
  const [showOverlay, setShowOverlay] = React.useState(true);
  const [overlayOpacity, setOverlayOpacity] = React.useState(75);
  const [showTechDetails, setShowTechDetails] = React.useState(true);

  const isAnomaly = data.decision === "anomaly";
  const decisionLabel = isAnomaly ? "Anomaly detected" : "No anomaly detected";

  // Defect type display semantics
  let defectTypeDisplay: string;
  let defectTypeNote: string;
  if (!isAnomaly) {
    defectTypeDisplay = "Not run";
    defectTypeNote = "Defect typing is skipped when no anomaly is detected.";
  } else if (!data.typing_available) {
    defectTypeDisplay = "Typing unavailable";
    defectTypeNote =
      "This product category has a single defect class; defect subclassification is unsupported.";
  } else if (data.defect_type) {
    defectTypeDisplay = data.defect_type;
    defectTypeNote =
      data.defect_confidence != null
        ? `Classifier confidence: ${(data.defect_confidence * 100).toFixed(1)}%`
        : "";
  } else {
    defectTypeDisplay = "Not run";
    defectTypeNote = "";
  }

  return (
    <div className="space-y-5">
      {/* 1. Primary Ordered Summary: Predicted Product -> Anomaly Decision -> Defect Type */}
      <Card
        className={
          isAnomaly
            ? "border-alert/50 bg-alert/5 dark:bg-alert/10"
            : "border-success/50 bg-success/5 dark:bg-success/10"
        }
      >
        <CardContent className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Badge
              variant="outline"
              className="font-mono text-[11px] border-accent/40 text-accent"
            >
              Closed-set routing (15 known products; cannot reject unfamiliar products)
            </Badge>
            <span className="font-mono text-xs text-muted-foreground">
              {data.latency_ms.toFixed(0)} ms
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {/* Step 1: Predicted Product */}
            <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-accent" />
                1. Predicted Product
              </div>
              <div className="text-lg font-heading font-bold text-foreground capitalize">
                {data.predicted_product.replace(/_/g, " ")}
              </div>
              <div className="text-[11px] font-mono text-muted-foreground">
                Routing confidence: {(data.routing_confidence * 100).toFixed(1)}%
              </div>
            </div>

            {/* Step 2: Anomaly Decision */}
            <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                {isAnomaly ? (
                  <AlertTriangle className="h-3.5 w-3.5 text-alert" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                )}
                2. Anomaly Decision
              </div>
              <div
                className={`text-lg font-heading font-bold ${
                  isAnomaly ? "text-alert" : "text-success"
                }`}
              >
                {decisionLabel}
              </div>
              <div className="text-[11px] font-mono text-muted-foreground">
                Stage 2 P0 1-NN detector
              </div>
            </div>

            {/* Step 3: Defect Type */}
            <div className="rounded-lg border border-border bg-surface p-3.5 space-y-1">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-1.5">
                <Tag className="h-3.5 w-3.5 text-accent" />
                3. Defect Type
              </div>
              <div className="text-lg font-heading font-bold text-foreground">
                {defectTypeDisplay}
              </div>
              {defectTypeNote && (
                <div className="text-[11px] font-mono text-muted-foreground">
                  {defectTypeNote}
                </div>
              )}
            </div>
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
              Localization evidence only (display-normalized raw P0 distance; not a probability and not an explanation of the defect-type classifier).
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
                <img
                  src={originalImageUrl}
                  alt="Original uploaded specimen"
                  className="block max-h-[420px] w-auto h-auto object-contain"
                />
                {showOverlay && data.anomaly_map_overlay && (
                  <img
                    src={data.anomaly_map_overlay}
                    alt="Aligned anomaly localization overlay"
                    style={{ opacity: overlayOpacity / 100 }}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity duration-150"
                  />
                )}
              </>
            ) : (
              <img
                src={data.anomaly_map_overlay}
                alt="Aligned anomaly localization overlay"
                className="block max-h-[420px] w-auto h-auto object-contain"
              />
            )}
          </div>
        </CardContent>
      </Card>

      {/* 3. Technical Details (Raw Anomaly Distance & Threshold Together) */}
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
            onClick={() => setShowTechDetails((v) => !v)}
            className="h-7 font-mono text-[11px]"
          >
            {showTechDetails ? "Hide" : "Show"}
          </Button>
        </CardHeader>
        {showTechDetails && (
          <CardContent className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Raw Anomaly Distance:</span>
              <span className="font-bold text-foreground">
                {data.detector_score.toFixed(4)}
              </span>
            </div>
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Category Threshold (&ge;):</span>
              <span className="font-bold text-foreground">
                {data.detector_threshold.toFixed(4)}
              </span>
            </div>
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Routing Mode:</span>
              <span className="text-foreground">{data.routing_mode}</span>
            </div>
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Stage Timings (ms):</span>
              <span className="text-foreground">
                S1 {data.stage_timings_ms.stage1_ms?.toFixed(1)} / S2{" "}
                {data.stage_timings_ms.stage2_ms?.toFixed(1)} / S3{" "}
                {data.stage_timings_ms.stage3_ms?.toFixed(1)}
              </span>
            </div>
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Stage 1 / Stage 2:</span>
              <span className="text-foreground truncate max-w-[240px]">
                {data.model_versions.stage1_router} / {data.model_versions.stage2_detector}
              </span>
            </div>
            <div className="flex justify-between border-b border-border/50 pb-1.5">
              <span className="text-muted-foreground">Credits / ID:</span>
              <span className="text-foreground">
                -{data.credits_consumed} CR ({data.credits_remaining} left) •{" "}
                {data.prediction_id.slice(0, 8)}
              </span>
            </div>
            <div className="sm:col-span-2 flex items-start gap-2 text-[11px] text-muted-foreground pt-1">
              <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-accent" />
              <span>
                Raw P0 Euclidean 1-NN distance is unbounded and not calibrated as a probability percentage.
              </span>
            </div>
          </CardContent>
        )}
      </Card>
    </div>
  );
}

