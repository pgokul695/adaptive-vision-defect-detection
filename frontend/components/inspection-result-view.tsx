"use client";

import * as React from "react";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Check,
  Cpu,
  Layers,
  Sparkles,
  Bot,
  Eye,
  Sliders,
  Clock,
  Coins,
  FileText,
  Activity,
  Maximize2,
  ArrowRight,
  ShieldAlert,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";

export interface InspectionResultData {
  id?: string;
  decision: "anomalous" | "normal" | "anomaly" | string;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical" | string;
  defect_type?: string | null;
  defect_confidence?: number | null;
  anomaly_map_overlay: string;
  gradcam_overlay: string;
  attention_overlay: string;
  fusion_importance: {
    cnn_weight: number;
    vit_weight: number;
  };
  reasoning_text?: string | null;
  reasoning_source?: string | null;
  reasoning_steps?: string[];
  thumbnail?: string;
  created_at?: string;
  credits_consumed?: number;
  latency_ms?: number;
}

interface InspectionResultViewProps {
  data: InspectionResultData;
  className?: string;
  showHeaderDetails?: boolean;
}

type TabType = "anomaly_map" | "gradcam" | "attention" | "fusion" | "reasoning";

export function InspectionResultView({
  data,
  className = "",
  showHeaderDetails = true,
}: InspectionResultViewProps) {
  const shouldReduceMotion = useReducedMotion();
  const [activeTab, setActiveTab] = React.useState<TabType>("anomaly_map");
  const [copiedId, setCopiedId] = React.useState(false);
  const [showOriginal, setShowOriginal] = React.useState(false);

  const isAnomalous =
    data.decision.toLowerCase() === "anomalous" ||
    data.decision.toLowerCase() === "anomaly";

  const confidencePct = Math.round(data.confidence * 1000) / 10;
  const defectConfPct = data.defect_confidence
    ? Math.round(data.defect_confidence * 1000) / 10
    : null;

  const cnnWeightPct = Math.round(data.fusion_importance.cnn_weight * 1000) / 10;
  const vitWeightPct = Math.round(data.fusion_importance.vit_weight * 1000) / 10;

  const isGeminiReasoning =
    data.reasoning_source?.toLowerCase().includes("gemini") ?? false;
  const isTemplateFallback =
    data.reasoning_source?.toLowerCase().includes("template") ?? false;

  const handleCopyId = () => {
    if (data.id) {
      navigator.clipboard.writeText(data.id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    }
  };

  const getSeverityBadgeClass = (severity: string) => {
    switch (severity.toLowerCase()) {
      case "critical":
        return "bg-alert/15 text-alert border-alert/30";
      case "high":
        return "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30";
      case "medium":
        return "bg-yellow-500/15 text-yellow-700 dark:text-yellow-400 border-yellow-500/30";
      default:
        return "bg-success/15 text-success border-success/30";
    }
  };

  const tabs: { id: TabType; label: string; icon: React.ReactNode; count?: string }[] = [
    {
      id: "anomaly_map",
      label: "Anomaly Map",
      icon: <Eye className="h-4 w-4" />,
    },
    {
      id: "gradcam",
      label: "Grad-CAM",
      icon: <Layers className="h-4 w-4" />,
    },
    {
      id: "attention",
      label: "Attention",
      icon: <Cpu className="h-4 w-4" />,
    },
    {
      id: "fusion",
      label: "Fusion Importance",
      icon: <Sliders className="h-4 w-4" />,
    },
    {
      id: "reasoning",
      label: "AI Reasoning",
      icon: <Sparkles className="h-4 w-4" />,
      count: data.reasoning_text ? undefined : "N/A",
    },
  ];

  return (
    <div className={`space-y-6 ${className}`}>
      {/* 1. Primary Verdict Banner */}
      <div
        className={`relative overflow-hidden rounded-lg border p-5 transition-all ${
          isAnomalous
            ? "border-alert/40 bg-alert/5 dark:bg-alert/10"
            : "border-success/40 bg-success/5 dark:bg-success/10"
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-4">
            <div
              className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-lg border ${
                isAnomalous
                  ? "border-alert/40 bg-alert/15 text-alert"
                  : "border-success/40 bg-success/15 text-success"
              }`}
            >
              {isAnomalous ? (
                <ShieldAlert className="h-6 w-6" />
              ) : (
                <CheckCircle2 className="h-6 w-6" />
              )}
            </div>

            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <Badge
                  className={`font-mono text-xs uppercase tracking-wider font-bold px-2.5 py-0.5 ${
                    isAnomalous
                      ? "bg-alert text-alert-foreground border-transparent"
                      : "bg-success text-success-foreground border-transparent"
                  }`}
                >
                  {isAnomalous ? "DEFECT DETECTED // ANOMALOUS" : "SPECIFICATION PASSED // NORMAL"}
                </Badge>

                <Badge
                  variant="outline"
                  className={`font-mono text-xs uppercase ${getSeverityBadgeClass(
                    data.severity
                  )}`}
                >
                  Severity: {data.severity}
                </Badge>

                {data.defect_type && (
                  <Badge
                    variant="outline"
                    className="font-mono text-xs border-accent/40 bg-accent/10 text-accent font-semibold uppercase"
                  >
                    Type: {data.defect_type.replace(/_/g, " ")}
                    {defectConfPct ? ` (${defectConfPct}%)` : ""}
                  </Badge>
                )}
              </div>

              <p className="text-sm font-medium text-foreground">
                {isAnomalous
                  ? `Automated vision flagged anomalous specimen with ${confidencePct}% confidence.`
                  : `Specimen conforms to nominal baseline standards (${confidencePct}% confidence).`}
              </p>
            </div>
          </div>

          {/* Telemetry chips */}
          <div className="flex flex-wrap sm:flex-col items-start sm:items-end gap-2 font-mono text-xs text-muted-foreground">
            {data.credits_consumed !== undefined && (
              <span className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-surface border border-border">
                <Coins className="h-3.5 w-3.5 text-accent" />
                <span>{data.credits_consumed} credits billed</span>
              </span>
            )}
            {data.latency_ms !== undefined && (
              <span className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-surface border border-border">
                <Clock className="h-3.5 w-3.5 text-muted-foreground" />
                <span>{Math.round(data.latency_ms)} ms latency</span>
              </span>
            )}
          </div>
        </div>

        {/* Header Details (ID & Date) */}
        {showHeaderDetails && (data.id || data.created_at) && (
          <div className="mt-4 pt-3 border-t border-border/60 flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-muted-foreground">
            {data.id && (
              <div className="flex items-center gap-2">
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">
                  Inspection ID:
                </span>
                <code className="text-foreground bg-surface px-1.5 py-0.5 rounded border border-border">
                  {data.id}
                </code>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleCopyId}
                  className="h-6 w-6 p-0 text-muted-foreground hover:text-foreground"
                  title="Copy Inspection UUID"
                >
                  {copiedId ? (
                    <Check className="h-3 w-3 text-success" />
                  ) : (
                    <Copy className="h-3 w-3" />
                  )}
                </Button>
              </div>
            )}

            {data.created_at && (
              <div>
                <span>Timestamp: </span>
                <span className="text-foreground">
                  {new Date(data.created_at).toLocaleString()}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 2. Interactive Explainability Visualizer Tabs */}
      <div className="space-y-4">
        {/* Tab Controls Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
          <div className="flex flex-wrap items-center gap-1 sm:gap-2">
            {tabs.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`relative flex items-center gap-2 px-3 py-2 text-xs sm:text-sm font-medium rounded-md transition-all font-mono ${
                    isActive
                      ? "bg-accent/15 text-accent border border-accent/40 font-semibold"
                      : "text-muted-foreground hover:text-foreground hover:bg-surface border border-transparent"
                  }`}
                >
                  {tab.icon}
                  <span>{tab.label}</span>
                  {tab.count && (
                    <span className="text-[10px] px-1 py-0.5 rounded bg-muted text-muted-foreground">
                      {tab.count}
                    </span>
                  )}
                  {isActive && !shouldReduceMotion && (
                    <motion.div
                      layoutId="activeTabPill"
                      className="absolute inset-0 rounded-md border border-accent/30 pointer-events-none"
                      transition={{ type: "spring", stiffness: 400, damping: 30 }}
                    />
                  )}
                </button>
              );
            })}
          </div>

          {/* Toggle original specimen comparison (available for optical tabs) */}
          {(activeTab === "anomaly_map" ||
            activeTab === "gradcam" ||
            activeTab === "attention") &&
            data.thumbnail && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowOriginal(!showOriginal)}
                className="font-mono text-xs gap-1.5 h-8 bg-surface"
              >
                <Maximize2 className="h-3.5 w-3.5 text-accent" />
                <span>{showOriginal ? "View Overlay" : "Compare Original"}</span>
              </Button>
            )}
        </div>

        {/* Tab Contents Frame */}
        <AnimatePresence mode="wait">
          {activeTab === "anomaly_map" && (
            <motion.div
              key="anomaly_map"
              initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -6 }}
              transition={{ duration: 0.2 }}
            >
              <Card className="border-border bg-surface overflow-hidden">
                <CardHeader className="py-3 px-4 bg-secondary/40 border-b border-border">
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle className="text-sm font-mono flex items-center gap-2">
                        <Eye className="h-4 w-4 text-accent" />
                        Stage 2: Optical Anomaly Density Heatmap
                      </CardTitle>
                      <CardDescription className="text-xs font-mono">
                        Per-pixel deviation reconstructed from multi-scale feature pyramids.
                      </CardDescription>
                    </div>
                    <Badge variant="outline" className="font-mono text-xs">
                      Threshold: 0.617
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="p-4 sm:p-6 flex flex-col items-center">
                  <div className="relative max-w-xl w-full aspect-square rounded-lg border border-border overflow-hidden bg-black/40 flex items-center justify-center shadow-inner">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={showOriginal && data.thumbnail ? data.thumbnail : data.anomaly_map_overlay}
                      alt="Optical Anomaly Heatmap Overlay"
                      className="w-full h-full object-contain"
                    />
                    {showOriginal && (
                      <div className="absolute top-3 left-3 bg-black/70 text-white font-mono text-xs px-2 py-1 rounded border border-white/20">
                        ORIGINAL SAMPLE
                      </div>
                    )}
                  </div>

                  <div className="mt-4 w-full max-w-xl flex items-center justify-between text-xs font-mono text-muted-foreground border-t border-border pt-3">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-blue-500" />
                      Low Deviation
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-yellow-500" />
                      Marginal
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-red-500" />
                      Defect Peak
                    </span>
                  </div>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {activeTab === "gradcam" && (
            <motion.div
              key="gradcam"
              initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -6 }}
              transition={{ duration: 0.2 }}
            >
              <Card className="border-border bg-surface overflow-hidden">
                <CardHeader className="py-3 px-4 bg-secondary/40 border-b border-border">
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle className="text-sm font-mono flex items-center gap-2">
                        <Layers className="h-4 w-4 text-accent" />
                        Convolutional Grad-CAM Saliency
                      </CardTitle>
                      <CardDescription className="text-xs font-mono">
                        Targeted layer activations highlighting spatial defect evidence in CNN pyramids.
                      </CardDescription>
                    </div>
                    <Badge variant="outline" className="font-mono text-xs">
                      ResNet-34 Feature Pyramid
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="p-4 sm:p-6 flex flex-col items-center">
                  <div className="relative max-w-xl w-full aspect-square rounded-lg border border-border overflow-hidden bg-black/40 flex items-center justify-center shadow-inner">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={showOriginal && data.thumbnail ? data.thumbnail : data.gradcam_overlay}
                      alt="CNN Grad-CAM Activation Overlay"
                      className="w-full h-full object-contain"
                    />
                    {showOriginal && (
                      <div className="absolute top-3 left-3 bg-black/70 text-white font-mono text-xs px-2 py-1 rounded border border-white/20">
                        ORIGINAL SAMPLE
                      </div>
                    )}
                  </div>
                  <p className="mt-3 text-xs font-mono text-muted-foreground text-center">
                    Visualizes localized gradient responses that influenced the subclassifier decision.
                  </p>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {activeTab === "attention" && (
            <motion.div
              key="attention"
              initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -6 }}
              transition={{ duration: 0.2 }}
            >
              <Card className="border-border bg-surface overflow-hidden">
                <CardHeader className="py-3 px-4 bg-secondary/40 border-b border-border">
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle className="text-sm font-mono flex items-center gap-2">
                        <Cpu className="h-4 w-4 text-accent" />
                        Vision Transformer Attention Rollout
                      </CardTitle>
                      <CardDescription className="text-xs font-mono">
                        Global Swin Transformer contextual attention across multi-head patch tokens.
                      </CardDescription>
                    </div>
                    <Badge variant="outline" className="font-mono text-xs">
                      Swin-B Self-Attention
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="p-4 sm:p-6 flex flex-col items-center">
                  <div className="relative max-w-xl w-full aspect-square rounded-lg border border-border overflow-hidden bg-black/40 flex items-center justify-center shadow-inner">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={showOriginal && data.thumbnail ? data.thumbnail : data.attention_overlay}
                      alt="Transformer Attention Rollout Overlay"
                      className="w-full h-full object-contain"
                    />
                    {showOriginal && (
                      <div className="absolute top-3 left-3 bg-black/70 text-white font-mono text-xs px-2 py-1 rounded border border-white/20">
                        ORIGINAL SAMPLE
                      </div>
                    )}
                  </div>
                  <p className="mt-3 text-xs font-mono text-muted-foreground text-center">
                    Shows structural global alignment tokens and multi-head attention focus areas.
                  </p>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {activeTab === "fusion" && (
            <motion.div
              key="fusion"
              initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -6 }}
              transition={{ duration: 0.2 }}
            >
              <Card className="border-border bg-surface">
                <CardHeader className="py-3 px-4 bg-secondary/40 border-b border-border">
                  <CardTitle className="text-sm font-mono flex items-center gap-2">
                    <Sliders className="h-4 w-4 text-accent" />
                    Adaptive Gating Fusion Weights
                  </CardTitle>
                  <CardDescription className="text-xs font-mono">
                    Learned feature weighting dynamically balanced between CNN localized geometry and ViT global context.
                  </CardDescription>
                </CardHeader>
                <CardContent className="p-6 space-y-6">
                  {/* Dynamic Bar Charts */}
                  <div className="space-y-4 max-w-xl mx-auto">
                    {/* CNN Bar */}
                    <div className="space-y-1.5">
                      <div className="flex justify-between items-center font-mono text-xs">
                        <span className="flex items-center gap-2 font-medium text-foreground">
                          <Layers className="h-3.5 w-3.5 text-accent" />
                          CNN Feature Pyramid (Localized Texture)
                        </span>
                        <span className="font-bold text-accent">{cnnWeightPct}%</span>
                      </div>
                      <div className="h-4 w-full bg-secondary rounded-full overflow-hidden border border-border p-0.5">
                        <div
                          className="h-full bg-accent rounded-full transition-all duration-700 ease-out"
                          style={{ width: `${cnnWeightPct}%` }}
                        />
                      </div>
                    </div>

                    {/* ViT Bar */}
                    <div className="space-y-1.5">
                      <div className="flex justify-between items-center font-mono text-xs">
                        <span className="flex items-center gap-2 font-medium text-foreground">
                          <Cpu className="h-3.5 w-3.5 text-blue-500" />
                          ViT Attention Context (Global Structure)
                        </span>
                        <span className="font-bold text-blue-500">{vitWeightPct}%</span>
                      </div>
                      <div className="h-4 w-full bg-secondary rounded-full overflow-hidden border border-border p-0.5">
                        <div
                          className="h-full bg-blue-500 rounded-full transition-all duration-700 ease-out"
                          style={{ width: `${vitWeightPct}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Architecture explanation */}
                  <div className="rounded-lg border border-border bg-secondary/30 p-4 text-xs font-mono space-y-2 max-w-xl mx-auto">
                    <div className="flex items-center gap-2 font-semibold text-foreground">
                      <Activity className="h-4 w-4 text-accent" />
                      Dynamic Gate Formulation:
                    </div>
                    <p className="text-muted-foreground leading-relaxed">
                      The cross-attention fusion gate applies adaptive sigmoid weighing:
                      <code className="text-foreground mx-1 px-1 bg-surface rounded border border-border">
                        F = w_cnn · Φ_cnn(x) + w_vit · Ψ_vit(x)
                      </code>.
                      For sharp surface cracks or point contamination, CNN weight dominates. For macroscopic deformation or neck distortion, ViT context dominates.
                    </p>
                  </div>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {activeTab === "reasoning" && (
            <motion.div
              key="reasoning"
              initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -6 }}
              transition={{ duration: 0.2 }}
            >
              <Card className="border-border bg-surface">
                <CardHeader className="py-3 px-4 bg-secondary/40 border-b border-border">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <CardTitle className="text-sm font-mono flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-accent" />
                      Multimodal Diagnostic Synthesis
                    </CardTitle>

                    {/* Source Indicator */}
                    {isGeminiReasoning ? (
                      <Badge className="font-mono text-[11px] bg-accent/15 text-accent border-accent/40 flex items-center gap-1.5">
                        <Sparkles className="h-3 w-3" />
                        Gemini 2.5 Flash Lite
                      </Badge>
                    ) : isTemplateFallback ? (
                      <Badge
                        variant="outline"
                        className="font-mono text-[11px] text-muted-foreground border-border flex items-center gap-1.5"
                        title="Inference generated via rule-based template synthesizer"
                      >
                        <Bot className="h-3 w-3 text-muted-foreground" />
                        Rule Template Fallback
                      </Badge>
                    ) : (
                      <Badge variant="outline" className="font-mono text-[11px]">
                        {data.reasoning_source || "Unspecified Engine"}
                      </Badge>
                    )}
                  </div>
                </CardHeader>
                <CardContent className="p-6 space-y-5">
                  {data.reasoning_text ? (
                    <>
                      {/* Diagnostic Paragraph */}
                      <div className="rounded-lg border border-border bg-surface p-4 text-sm leading-relaxed text-foreground">
                        <p className="whitespace-pre-line">{data.reasoning_text}</p>
                      </div>

                      {/* Diagnostic Steps if present */}
                      {data.reasoning_steps && data.reasoning_steps.length > 0 && (
                        <div className="space-y-2">
                          <h4 className="text-xs font-mono uppercase tracking-wider text-muted-foreground font-semibold flex items-center gap-2">
                            <ArrowRight className="h-3.5 w-3.5 text-accent" />
                            Diagnostic Trace:
                          </h4>
                          <ul className="space-y-1.5">
                            {data.reasoning_steps.map((step, idx) => (
                              <li
                                key={idx}
                                className="flex items-start gap-2.5 text-xs font-mono text-muted-foreground bg-secondary/30 p-2 rounded border border-border/60"
                              >
                                <span className="font-bold text-accent shrink-0">
                                  0{idx + 1}.
                                </span>
                                <span className="text-foreground">{step}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Small Non-Alarming Fallback Notice */}
                      {isTemplateFallback && (
                        <div className="flex items-center gap-2 text-xs font-mono text-muted-foreground bg-secondary/30 p-2.5 rounded border border-border">
                          <Bot className="h-4 w-4 text-muted-foreground shrink-0" />
                          <span>
                            Multimodal external reasoning was unavailable or timed out; deterministic rule synthesis was utilized as safety fallback.
                          </span>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="text-center py-8 font-mono text-xs text-muted-foreground space-y-2">
                      <Sparkles className="h-8 w-8 text-muted-foreground/40 mx-auto" />
                      <p>No reasoning synthesis requested for this inspection.</p>
                      <p className="text-[11px] text-muted-foreground/70">
                        Enable &quot;Include AI reasoning (+1 credit)&quot; on future runs for diagnostic narratives.
                      </p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
