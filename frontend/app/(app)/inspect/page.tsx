"use client";

import * as React from "react";
import Link from "next/link";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  Crosshair,
  Upload,
  Play,
  RefreshCw,
  Coins,
  AlertCircle,
  CreditCard,
  ImageIcon,
  CheckCircle2,
  Sliders,
  Sparkles,
  Info,
  Clock,
  Layers,
  ArrowRight,
  ShieldAlert,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  predict,
  predictV2,
  predictV3,
  predictV3Auto,
  PredictResponse,
  PredictV2Response,
  PredictV3Response,
  PredictV3AutoResponse,
  ENABLE_V3_PREVIEW,
  ENABLE_V3_AUTO_PREVIEW,
  S0_58_ELIGIBLE_PRODUCTS,
  ApiError,
  PREDICT_BASE_CREDITS,
  REASONING_ADDITIONAL_CREDITS,
} from "@/lib/api";
import {
  InspectionResultView,
  InspectionResultData,
} from "@/components/inspection-result-view";
import { InspectionV2ResultView } from "@/components/inspection-v2-result-view";
import { InspectionV3ResultView } from "@/components/inspection-v3-result-view";

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10MB limit
const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"];

// Sample dataset presets for immediate optical inspection testing
const SAMPLE_PRESETS = [
  {
    label: "Broken Large",
    path: "/samples/broken_large.png",
    type: "broken_large",
    filename: "sample_broken_large_000.png",
  },
  {
    label: "Broken Small",
    path: "/samples/broken_small.png",
    type: "broken_small",
    filename: "sample_broken_small_006.png",
  },
  {
    label: "Contamination",
    path: "/samples/contamination.png",
    type: "contamination",
    filename: "sample_contamination_001.png",
  },
  {
    label: "Conformant Bottle",
    path: "/samples/good.png",
    type: "good",
    filename: "sample_good_000.png",
  },
];

type InspectionStep =
  | "idle"
  | "uploading"
  | "localization"
  | "explainability"
  | "reasoning"
  | "complete";

export default function InspectPage() {
  const shouldReduceMotion = useReducedMotion();

  // State (preserve v2 as default when v3 auto preview flag is off)
  const [pipelineMode, setPipelineMode] = React.useState<"v2" | "v1" | "v3" | "v3_auto">(
    ENABLE_V3_AUTO_PREVIEW ? "v3_auto" : "v2"
  );
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [includeReasoning, setIncludeReasoning] = React.useState(true);
  const [category, setCategory] = React.useState("bottle");
  const [v3ProductId, setV3ProductId] = React.useState<string>("");
  const [changeProductNotice, setChangeProductNotice] = React.useState<string | null>(null);

  // Loading & Execution State
  const [isRunning, setIsRunning] = React.useState(false);
  const [currentStep, setCurrentStep] = React.useState<InspectionStep>("idle");
  const [elapsedTime, setElapsedTime] = React.useState(0);

  // Result & Error State
  const [result, setResult] = React.useState<PredictResponse | null>(null);
  const [v2Result, setV2Result] = React.useState<PredictV2Response | null>(null);
  const [v3Result, setV3Result] = React.useState<PredictV3Response | null>(null);
  const [v3AutoResult, setV3AutoResult] = React.useState<PredictV3AutoResponse | null>(null);
  const [creditsRemaining, setCreditsRemaining] = React.useState<number | null>(null);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const [isInsufficientCreditsError, setIsInsufficientCreditsError] = React.useState(false);

  // Race-safety & abort refs (prevents stale/out-of-order responses and duplicate submits)
  const requestSeqRef = React.useRef(0);
  const abortControllerRef = React.useRef<AbortController | null>(null);

  // Drag and Drop State
  const [isDragOver, setIsDragOver] = React.useState(false);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);

  // Dynamic credit cost calculation
  const totalCost =
    pipelineMode === "v2" || pipelineMode === "v3" || pipelineMode === "v3_auto"
      ? PREDICT_BASE_CREDITS
      : PREDICT_BASE_CREDITS + (includeReasoning ? REASONING_ADDITIONAL_CREDITS : 0);

  // Timer effect for execution duration
  React.useEffect(() => {
    let interval: NodeJS.Timeout;
    if (isRunning) {
      const startTime = Date.now();
      interval = setInterval(() => {
        setElapsedTime(Math.floor((Date.now() - startTime) / 100) / 10);
      }, 100);
    }
    return () => clearInterval(interval);
  }, [isRunning]);

  // Clean up preview object URL on change/unmount
  React.useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  // Handle client-side file validation & selection
  const handleFileSelect = (file: File) => {
    setErrorMessage(null);
    setIsInsufficientCreditsError(false);

    // 1. Validate MIME type
    if (!ALLOWED_MIME_TYPES.includes(file.type)) {
      setErrorMessage(
        `Unsupported file format (${file.type || "unknown"}). Please select a JPEG, PNG, or WebP image.`
      );
      return;
    }

    // 2. Validate File Size
    if (file.size > MAX_FILE_SIZE_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      setErrorMessage(
        `File is too large (${sizeMb} MB). Maximum supported size is 10 MB.`
      );
      return;
    }

    // Cancel any in-flight request and invalidate stale sequence
    requestSeqRef.current += 1;
    abortControllerRef.current?.abort();
    setIsRunning(false);

    // Clean up previous blob URL
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    // Clear previous inspection result when new file is staged
    setResult(null);
    setV2Result(null);
    setV3Result(null);
    setV3AutoResult(null);
    setChangeProductNotice(null);
  };

  // Drag & drop handlers
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  // Preset sample loader
  const handleLoadSample = async (preset: typeof SAMPLE_PRESETS[0]) => {
    try {
      setErrorMessage(null);
      setIsInsufficientCreditsError(false);

      // Fetch the preset image from sample API/public route or local base
      const response = await fetch(preset.path);
      if (!response.ok) {
        // Fallback: If not hosted at /api-sample/, load sample via fallback synthetic blob or direct upload
        throw new Error("Sample file not accessible");
      }
      const blob = await response.blob();
      const file = new File([blob], preset.filename, { type: blob.type || "image/png" });
      handleFileSelect(file);
    } catch {
      // In case static asset path isn't mapped, simulate or notify
      setErrorMessage(
        "To run with genuine test specimens, click 'Select File' to stage an image from the mvtec_anomaly_detection dataset."
      );
    }
  };

  // Primary Run Inspection Handler (with duplicate-submit & out-of-order protection)
  const handleExecuteInspection = async () => {
    if (isRunning) return;
    if (!selectedFile) {
      setErrorMessage("Please stage an image before executing inspection.");
      return;
    }
    if (pipelineMode === "v3" && !v3ProductId) {
      setErrorMessage("Please select an explicit product category before running S0_58 preview.");
      return;
    }

    const reqSeq = ++requestSeqRef.current;
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;
    let didTimeout = false;
    const timeoutId = setTimeout(() => {
      didTimeout = true;
      controller.abort();
    }, 60000);

    setIsRunning(true);
    setErrorMessage(null);
    setChangeProductNotice(null);
    setIsInsufficientCreditsError(false);
    setResult(null);
    setV2Result(null);
    setV3Result(null);
    setV3AutoResult(null);
    setCurrentStep("uploading");

    const stepTimer1 = setTimeout(() => setCurrentStep("localization"), 500);
    const stepTimer2 = setTimeout(() => setCurrentStep("explainability"), 1500);
    const stepTimer3 = setTimeout(() => {
      if (pipelineMode === "v1" && includeReasoning) {
        setCurrentStep("reasoning");
      }
    }, 2800);

    try {
      if (pipelineMode === "v2") {
        const response = await predictV2(selectedFile, controller.signal);
        if (reqSeq !== requestSeqRef.current) return;
        setV2Result(response);
        setCreditsRemaining(response.credits_remaining);
        setCurrentStep("complete");
      } else if (pipelineMode === "v3") {
        const response = await predictV3(selectedFile, v3ProductId, controller.signal);
        if (reqSeq !== requestSeqRef.current) return;
        setV3Result(response);
        setCreditsRemaining(response.credits_remaining);
        setCurrentStep("complete");
      } else if (pipelineMode === "v3_auto") {
        const response = await predictV3Auto(selectedFile, controller.signal);
        if (reqSeq !== requestSeqRef.current) return;
        setV3AutoResult(response);
        setCreditsRemaining(response.credits_remaining);
        setCurrentStep("complete");
      } else {
        const response = await predict(selectedFile, includeReasoning, category, controller.signal);
        if (reqSeq !== requestSeqRef.current) return;
        setResult(response);
        setCreditsRemaining(response.credits_remaining);
        setCurrentStep("complete");
      }
    } catch (err: unknown) {
      if (reqSeq !== requestSeqRef.current) return;
      if (err instanceof DOMException && err.name === "AbortError") {
        if (didTimeout) {
          setErrorMessage(
            "Request timed out before a response was received. If the request reached the server, credits may still have been consumed."
          );
        }
        return;
      }
      console.error("Inspection error:", err);
      setResult(null);
      setV2Result(null);
      setV3Result(null);
      setV3AutoResult(null);
      if (err instanceof ApiError) {
        if (err.status === 402) {
          setIsInsufficientCreditsError(true);
          setErrorMessage(
            "Insufficient credits to execute this inspection. Please purchase additional credits to continue."
          );
        } else if (err.status === 404) {
          setErrorMessage(
            err.message || "Selected inspection endpoint is disabled or unavailable (HTTP 404)."
          );
        } else if (err.status === 413) {
          setErrorMessage(
            err.message || "Uploaded image exceeds the maximum allowed payload size (10 MB)."
          );
        } else if (err.status === 400 || err.status === 422) {
          setErrorMessage(
            err.message || "Invalid upload parameters or unsupported product category."
          );
        } else if (err.status === 401 || err.status === 403) {
          setErrorMessage("Authentication required or session expired. Please log in again.");
        } else if (err.status === 429 || err.status === 503) {
          setErrorMessage(
            err.message || "Inspection service is busy or model artifacts are unavailable."
          );
        } else if (err.status >= 500) {
          setErrorMessage(
            err.message ||
              `Server inference error (HTTP ${err.status}). Credits may still have been consumed if deduction occurred before failure.`
          );
        } else {
          setErrorMessage(
            err.message || `Inspection pipeline returned error code ${err.status}.`
          );
        }
      } else if (err instanceof Error) {
        setErrorMessage(
          `${err.message || "Network communication error during inference."} (If the request reached the server, credits may still have been consumed.)`
        );
      } else {
        setErrorMessage("An unexpected error occurred during inspection.");
      }
    } finally {
      clearTimeout(timeoutId);
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
      clearTimeout(stepTimer3);
      if (reqSeq === requestSeqRef.current) {
        setIsRunning(false);
      }
    }
  };

  // Convert response to normalized view structure
  const resultViewData: InspectionResultData | null = result
    ? {
        id: result.prediction_id,
        decision: result.class,
        confidence: result.confidence,
        severity: result.severity,
        defect_type: result.defect_type,
        defect_confidence: result.defect_confidence,
        anomaly_map_overlay: result.anomaly_map_overlay,
        gradcam_overlay: result.gradcam_overlay,
        attention_overlay: result.attention_overlay,
        fusion_importance: result.fusion_importance_weights,
        reasoning_text: result.reasoning?.text,
        reasoning_source: result.reasoning?.source,
        reasoning_steps: result.reasoning?.steps,
        thumbnail: previewUrl || undefined,
        credits_consumed: result.credits_consumed,
        latency_ms: result.latency_ms,
      }
    : null;

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header & Navigation Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <Crosshair className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              DefectLens Inspection Station
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                {isRunning ? "PROCESSING // BUSY" : "STATION-01 // READY"}
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              Dual-Branch CNN+ViT Adaptive Gating • Multimodal Explainability
            </p>
          </div>
        </div>

        {/* Live Balance / Credits telemetry */}
        <div className="flex items-center gap-3">
          {creditsRemaining !== null && (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md border border-border bg-surface font-mono text-xs">
              <Coins className="h-4 w-4 text-accent" />
              <span className="text-muted-foreground">Remaining:</span>
              <span className="font-bold text-foreground">{creditsRemaining} credits</span>
            </div>
          )}

          <Link href="/history">
            <Button variant="outline" size="sm" className="font-mono text-xs gap-1.5 h-9">
              <Clock className="h-3.5 w-3.5" />
              View History
            </Button>
          </Link>
        </div>
      </div>

      {/* 2. Error Display Banners */}
      <AnimatePresence>
        {errorMessage && (
          <motion.div
            initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            className={`p-4 rounded-lg border flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
              isInsufficientCreditsError
                ? "border-alert/50 bg-alert/10 text-alert-foreground"
                : "border-destructive/40 bg-destructive/10 text-destructive-foreground"
            }`}
          >
            <div className="flex items-start gap-3">
              <AlertCircle className="h-5 w-5 shrink-0 mt-0.5 text-alert" />
              <div className="space-y-0.5 text-sm">
                <div className="font-semibold font-mono uppercase tracking-wider text-xs">
                  {isInsufficientCreditsError
                    ? "HTTP 402 // PAYMENT REQUIRED"
                    : "INSPECTION ERROR"}
                </div>
                <p className="text-foreground">{errorMessage}</p>
              </div>
            </div>

            {isInsufficientCreditsError && (
              <Link href="/billing">
                <Button
                  size="sm"
                  className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider shrink-0 gap-1.5"
                >
                  <CreditCard className="h-3.5 w-3.5" />
                  Top Up Credits
                </Button>
              </Link>
            )}
          </motion.div>
        )}
      </AnimatePresence>

      {/* 3. Main Workspace Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Input Stage & Staging Viewport */}
        <div className="lg:col-span-1 space-y-4">
          <Card className="border-border bg-surface">
            <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border">
              <CardTitle className="text-sm font-mono flex items-center justify-between">
                <span className="flex items-center gap-2">
                  <ImageIcon className="h-4 w-4 text-accent" />
                  Specimen Staging
                </span>
                <span className="text-[10px] text-muted-foreground font-mono">
                  {selectedFile ? `${(selectedFile.size / 1024).toFixed(0)} KB` : "NO FILE"}
                </span>
              </CardTitle>
            </CardHeader>
            <CardContent className="p-4 space-y-4">
              {/* Drag & Drop Dropzone (keyboard-accessible) */}
              <div
                role="button"
                tabIndex={0}
                aria-label="Upload industrial specimen image"
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`relative group cursor-pointer border-2 border-dashed rounded-lg p-5 flex flex-col items-center justify-center text-center transition-all ${
                  isDragOver
                    ? "border-accent bg-accent/10"
                    : previewUrl
                    ? "border-border hover:border-accent/60 bg-secondary/20"
                    : "border-border hover:border-accent/50 bg-secondary/30"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      handleFileSelect(e.target.files[0]);
                    }
                  }}
                />

                {previewUrl ? (
                  <div className="w-full space-y-3">
                    <div className="relative aspect-square max-h-56 mx-auto rounded-md overflow-hidden bg-black/40 border border-border flex items-center justify-center">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={previewUrl}
                        alt="Staged specimen preview"
                        className="w-full h-full object-contain"
                      />
                    </div>
                    <div className="font-mono text-xs text-muted-foreground truncate">
                      <span className="text-foreground font-medium">{selectedFile?.name}</span>
                      <p className="text-[10px] text-accent mt-0.5">Click or drop to replace</p>
                    </div>
                  </div>
                ) : (
                  <div className="py-6 space-y-3">
                    <div className="flex h-12 w-12 items-center justify-center rounded-full bg-accent/10 text-accent mx-auto border border-accent/20 group-hover:scale-105 transition-transform">
                      <Upload className="h-5 w-5" />
                    </div>
                    <div className="space-y-1">
                      <p className="text-sm font-medium text-foreground">
                        Drop industrial specimen image here
                      </p>
                      <p className="font-mono text-xs text-muted-foreground">
                        JPEG, PNG, or WebP up to 10MB
                      </p>
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      type="button"
                      className="font-mono text-xs h-8 pointer-events-none"
                    >
                      Browse Files
                    </Button>
                  </div>
                )}
              </div>

              {/* Quick Test Specimens Selector */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] font-mono text-muted-foreground">
                  <span>Quick Test Specimens:</span>
                  <span className="text-[10px]">Bottle Dataset</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {SAMPLE_PRESETS.map((preset) => (
                    <Button
                      key={preset.type}
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => handleLoadSample(preset)}
                      disabled={isRunning}
                      className="h-8 font-mono text-[11px] truncate text-left justify-start px-2 bg-surface hover:border-accent/50"
                    >
                      <ImageIcon className="h-3 w-3 shrink-0 text-accent mr-1.5" />
                      <span className="truncate">{preset.label}</span>
                    </Button>
                  ))}
                </div>
              </div>

              {/* Execution Controls & Settings */}
              <div className="space-y-3 pt-2 border-t border-border">
                {/* Pipeline Version Selector (v2 Multi-Category vs Legacy v1 Bottle vs opt-in v3 S0_58 Previews) */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-mono text-muted-foreground">
                    Inspection Pipeline
                  </div>
                  <div
                    className={`grid gap-1.5 ${
                      ENABLE_V3_PREVIEW && ENABLE_V3_AUTO_PREVIEW
                        ? "grid-cols-2"
                        : ENABLE_V3_PREVIEW || ENABLE_V3_AUTO_PREVIEW
                        ? "grid-cols-3"
                        : "grid-cols-2"
                    }`}
                  >
                    <Button
                      type="button"
                      variant={pipelineMode === "v2" ? "default" : "outline"}
                      size="sm"
                      disabled={isRunning}
                      onClick={() => {
                        requestSeqRef.current += 1;
                        abortControllerRef.current?.abort();
                        setPipelineMode("v2");
                        setResult(null);
                        setV2Result(null);
                        setV3Result(null);
                        setV3AutoResult(null);
                        setChangeProductNotice(null);
                        setErrorMessage(null);
                      }}
                      className="h-8 font-mono text-[11px]"
                    >
                      Auto-Route 15 (v2)
                    </Button>
                    <Button
                      type="button"
                      variant={pipelineMode === "v1" ? "default" : "outline"}
                      size="sm"
                      disabled={isRunning}
                      onClick={() => {
                        requestSeqRef.current += 1;
                        abortControllerRef.current?.abort();
                        setPipelineMode("v1");
                        setResult(null);
                        setV2Result(null);
                        setV3Result(null);
                        setV3AutoResult(null);
                        setChangeProductNotice(null);
                        setErrorMessage(null);
                      }}
                      className="h-8 font-mono text-[11px]"
                    >
                      Legacy Bottle (v1)
                    </Button>
                    {ENABLE_V3_PREVIEW && (
                      <Button
                        type="button"
                        data-testid="pipeline-mode-v3"
                        variant={pipelineMode === "v3" ? "default" : "outline"}
                        size="sm"
                        disabled={isRunning}
                        onClick={() => {
                          requestSeqRef.current += 1;
                          abortControllerRef.current?.abort();
                          setPipelineMode("v3");
                          setResult(null);
                          setV2Result(null);
                          setV3Result(null);
                          setV3AutoResult(null);
                          setChangeProductNotice(null);
                          setErrorMessage(null);
                        }}
                        className="h-8 font-mono text-[11px]"
                      >
                        S0_58 Preview (v3)
                      </Button>
                    )}
                    {ENABLE_V3_AUTO_PREVIEW && (
                      <Button
                        type="button"
                        data-testid="pipeline-mode-v3-auto"
                        variant={pipelineMode === "v3_auto" ? "default" : "outline"}
                        size="sm"
                        disabled={isRunning}
                        onClick={() => {
                          requestSeqRef.current += 1;
                          abortControllerRef.current?.abort();
                          setPipelineMode("v3_auto");
                          setResult(null);
                          setV2Result(null);
                          setV3Result(null);
                          setV3AutoResult(null);
                          setChangeProductNotice(null);
                          setErrorMessage(null);
                        }}
                        className="h-8 font-mono text-[11px]"
                      >
                        S0_58 Auto (v3)
                      </Button>
                    )}
                  </div>
                </div>

                {/* Supported Products & Closed-Set Caveat (v3 S0_58 Auto mode) */}
                {ENABLE_V3_AUTO_PREVIEW && pipelineMode === "v3_auto" && (
                  <div
                    data-testid="v3-auto-supported-products"
                    className="space-y-1.5 p-3 rounded-lg border border-border bg-secondary/20 text-[11px] font-mono text-muted-foreground"
                  >
                    <div className="font-medium text-foreground">
                      14 Supported Products (S0_58 Auto):
                    </div>
                    <div className="leading-relaxed">
                      {S0_58_ELIGIBLE_PRODUCTS.join(", ")}
                    </div>
                    <p className="text-[10px]">
                      Automatic routing chooses among known products and cannot reliably reject unknown objects. Defect typing is disabled (typing_status=not_run).
                    </p>
                  </div>
                )}

                {/* Explicit User-Supplied Product Selector (v3 S0_58 Manual mode) */}
                {(ENABLE_V3_PREVIEW || ENABLE_V3_AUTO_PREVIEW) && pipelineMode === "v3" && (
                  <div className="space-y-1.5 p-3 rounded-lg border border-border bg-secondary/20">
                    {changeProductNotice && (
                      <p
                        data-testid="v3-change-product-notice"
                        className="text-[11px] font-mono text-accent bg-accent/10 border border-accent/30 rounded p-2"
                      >
                        {changeProductNotice}
                      </p>
                    )}
                    <label
                      htmlFor="v3-product-select"
                      className="block text-xs font-mono font-medium text-foreground"
                    >
                      Product Category (Required, 14 eligible)
                    </label>
                    <select
                      id="v3-product-select"
                      data-testid="v3-product-select"
                      value={v3ProductId}
                      onChange={(e) => {
                        requestSeqRef.current += 1;
                        abortControllerRef.current?.abort();
                        setIsRunning(false);
                        setV3ProductId(e.target.value);
                        setV3Result(null);
                        setV3AutoResult(null);
                        setErrorMessage(null);
                      }}
                      className="w-full h-9 rounded-md border border-border bg-surface px-2.5 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-accent"
                    >
                      <option value="">Select a product...</option>
                      {S0_58_ELIGIBLE_PRODUCTS.map((prod) => (
                        <option key={prod} value={prod}>
                          {prod}
                        </option>
                      ))}
                    </select>
                    <p className="text-[11px] text-muted-foreground font-mono">
                      User-supplied product ID; toothbrush is excluded and no automatic routing is run.
                    </p>
                  </div>
                )}

                {/* AI Reasoning Toggle (v1 only) */}
                {pipelineMode === "v1" && (
                  <div className="flex items-center justify-between p-3 rounded-lg border border-border bg-secondary/20">
                    <div className="space-y-0.5 pr-2">
                      <label
                        htmlFor="reasoning-toggle"
                        className="text-xs font-mono font-medium text-foreground flex items-center gap-1.5 cursor-pointer"
                      >
                        <Sparkles className="h-3.5 w-3.5 text-accent" />
                        Include AI Reasoning
                      </label>
                      <p className="text-[11px] text-muted-foreground font-mono">
                        Gemini diagnostic synthesis (+{REASONING_ADDITIONAL_CREDITS} credit)
                      </p>
                    </div>
                    <input
                      id="reasoning-toggle"
                      type="checkbox"
                      checked={includeReasoning}
                      onChange={(e) => setIncludeReasoning(e.target.checked)}
                      disabled={isRunning}
                      className="h-4 w-4 rounded border-border text-accent focus:ring-accent accent-accent cursor-pointer"
                    />
                  </div>
                )}

                {/* Total Cost Telemetry */}
                <div className="flex items-center justify-between text-xs font-mono text-muted-foreground px-1">
                  <span>Required Credit Cost:</span>
                  <span className="font-bold text-accent">{totalCost} Credits</span>
                </div>

                {/* Run Inspection Action Button */}
                <Button
                  data-testid="execute-inspection-btn"
                  onClick={handleExecuteInspection}
                  disabled={!selectedFile || isRunning || (pipelineMode === "v3" && !v3ProductId)}
                  className="w-full h-11 bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider font-bold gap-2 shadow-sm transition-all"
                >
                  {isRunning ? (
                    <>
                      <RefreshCw className="h-4 w-4 animate-spin" />
                      Analyzing Specimen ({elapsedTime.toFixed(1)}s)...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4 fill-current" />
                      Execute Run ({totalCost} CR)
                    </>
                  )}
                </Button>
              </div>
            </CardContent>
          </Card>

          {/* Quick Inspection Guide */}
          <Card className="border-border bg-surface">
            <CardHeader className="py-2.5 px-4 bg-secondary/20 border-b border-border">
              <CardTitle className="text-xs font-mono text-muted-foreground flex items-center gap-1.5">
                <Info className="h-3.5 w-3.5 text-accent" />
                Pipeline Parameters
              </CardTitle>
            </CardHeader>
            <CardContent className="p-3 text-xs font-mono space-y-1 text-muted-foreground">
              <div className="flex justify-between">
                <span>Target Model:</span>
                <span className="text-foreground">ResNet34 + Swin-B</span>
              </div>
              <div className="flex justify-between">
                <span>Sub-Classifier:</span>
                <span className="text-foreground">Linear SVM (5-View TTA)</span>
              </div>
              <div className="flex justify-between">
                <span>Decision Threshold:</span>
                <span className="text-foreground">0.617 Calibrated</span>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Right Column: Execution Viewport & Results Display */}
        <div className="lg:col-span-2 space-y-4">
          {/* Active Processing Loading Overlay */}
          {isRunning && (
            <Card className="border-accent/40 bg-surface overflow-hidden">
              <CardContent className="p-8 flex flex-col items-center justify-center space-y-6">
                <div className="relative flex h-16 w-16 items-center justify-center rounded-xl border border-accent/40 bg-accent/10 text-accent">
                  <Crosshair className="h-8 w-8 animate-spin text-accent" />
                </div>

                <div className="text-center space-y-2 max-w-md">
                  <h3 className="font-heading font-bold text-base text-foreground">
                    Deep Vision Pipeline Executing
                  </h3>
                  <p className="font-mono text-xs text-muted-foreground">
                    Multi-scale optical tensor processing across GPU forward pass. Please wait.
                  </p>
                </div>

                {/* Progress Indicators */}
                <div className="w-full max-w-sm space-y-2 font-mono text-xs">
                  <div className="flex items-center justify-between text-muted-foreground">
                    <span>Active Stage:</span>
                    <span className="text-accent uppercase font-bold">{currentStep}</span>
                  </div>

                  <div className="space-y-1.5">
                    <div
                      className={`flex items-center gap-2 p-2 rounded border text-[11px] ${
                        currentStep === "uploading" ||
                        currentStep === "localization" ||
                        currentStep === "explainability" ||
                        currentStep === "reasoning"
                          ? "border-accent/40 bg-accent/10 text-foreground"
                          : "border-border text-muted-foreground"
                      }`}
                    >
                      <Layers className="h-3.5 w-3.5 text-accent" />
                      <span>Stage 2: Multi-Scale Pyramid Localization</span>
                    </div>

                    <div
                      className={`flex items-center gap-2 p-2 rounded border text-[11px] ${
                        currentStep === "explainability" || currentStep === "reasoning"
                          ? "border-accent/40 bg-accent/10 text-foreground"
                          : "border-border text-muted-foreground"
                      }`}
                    >
                      <Sliders className="h-3.5 w-3.5 text-accent" />
                      <span>Stage 3: 5-View TTA Subclassifier & Grad-CAM</span>
                    </div>

                    {includeReasoning && (
                      <div
                        className={`flex items-center gap-2 p-2 rounded border text-[11px] ${
                          currentStep === "reasoning"
                            ? "border-accent/40 bg-accent/10 text-foreground"
                            : "border-border text-muted-foreground"
                        }`}
                      >
                        <Sparkles className="h-3.5 w-3.5 text-accent" />
                        <span>Gemini 2.5 Flash Lite Multimodal Diagnostic</span>
                      </div>
                    )}
                  </div>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Results Panel */}
          {!isRunning && pipelineMode === "v2" && v2Result && (
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3 }}
            >
              <InspectionV2ResultView data={v2Result} originalImageUrl={previewUrl} />
            </motion.div>
          )}

          {!isRunning && pipelineMode === "v3" && v3Result && (
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3 }}
            >
              <InspectionV3ResultView data={v3Result} originalImageUrl={previewUrl} />
            </motion.div>
          )}

          {!isRunning && pipelineMode === "v3_auto" && v3AutoResult && (
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3 }}
            >
              <InspectionV3ResultView
                data={v3AutoResult}
                originalImageUrl={previewUrl}
                onChangeProduct={() => {
                  requestSeqRef.current += 1;
                  abortControllerRef.current?.abort();
                  setIsRunning(false);
                  setV3AutoResult(null);
                  setV3Result(null);
                  setV3ProductId("");
                  setPipelineMode("v3");
                  setChangeProductNotice(
                    "Previous automatic result cleared. Select a product and click Execute Run to run manual S0_58 inference (uses 1 credit)."
                  );
                }}
              />
            </motion.div>
          )}

          {!isRunning && pipelineMode === "v1" && resultViewData && (
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3 }}
            >
              <InspectionResultView data={resultViewData} />
            </motion.div>
          )}

          {/* Empty State / Standby Screen */}
          {!isRunning &&
            !(pipelineMode === "v2"
              ? v2Result
              : pipelineMode === "v3"
              ? v3Result
              : pipelineMode === "v3_auto"
              ? v3AutoResult
              : resultViewData) && (
            <Card className="border-border bg-surface border-dashed">
              <CardContent className="p-12 flex flex-col items-center justify-center text-center space-y-4">
                <div className="flex h-14 w-14 items-center justify-center rounded-xl border border-border bg-secondary/40 text-muted-foreground">
                  <ImageIcon className="h-7 w-7" />
                </div>
                <div className="space-y-1 max-w-sm">
                  <h3 className="font-heading font-semibold text-foreground text-base">
                    Inspection Station Standby
                  </h3>
                  <p className="font-mono text-xs text-muted-foreground leading-relaxed">
                    Stage an industrial sample on the left panel and click &quot;Execute Run&quot; to perform defect localization, classification, and explainable AI synthesis.
                  </p>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
