"use client";

import * as React from "react";
import Link from "next/link";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  Clock,
  History,
  Eye,
  CheckCircle2,
  ShieldAlert,
  Coins,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Search,
  Filter,
  X,
  ArrowUpRight,
  Calendar,
  AlertCircle,
  Maximize2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  listInspections,
  getInspection,
  InspectionListItem,
  InspectionDetail,
  ApiError,
} from "@/lib/api";
import {
  InspectionResultView,
  InspectionResultData,
} from "@/components/inspection-result-view";

const PAGE_SIZE = 12;

export default function HistoryPage() {
  const shouldReduceMotion = useReducedMotion();

  // State
  const [items, setItems] = React.useState<InspectionListItem[]>([]);
  const [total, setTotal] = React.useState(0);
  const [page, setPage] = React.useState(1);
  const [totalPages, setTotalPages] = React.useState(1);
  const [isLoading, setIsLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  // Selected Detail Modal State
  const [selectedInspectionId, setSelectedInspectionId] = React.useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = React.useState<InspectionDetail | null>(null);
  const [isLoadingDetail, setIsLoadingDetail] = React.useState(false);
  const [detailError, setDetailError] = React.useState<string | null>(null);

  // Filter state
  const [decisionFilter, setDecisionFilter] = React.useState<"all" | "anomalous" | "normal">("all");

  // Load inspection history list
  const loadHistory = React.useCallback(async (targetPage: number) => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await listInspections(targetPage, PAGE_SIZE);
      setItems(response.items);
      setTotal(response.total);
      setPage(response.page);
      setTotalPages(response.total_pages);
    } catch (err: unknown) {
      console.error("Failed to load inspections:", err);
      if (err instanceof ApiError) {
        setError(err.message || "Failed to load inspection history from server.");
      } else {
        setError("Network error while retrieving inspection history.");
      }
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    loadHistory(page);
  }, [loadHistory, page]);

  // Open inspection detail
  const handleSelectItem = async (item: InspectionListItem) => {
    setSelectedInspectionId(item.id);
    setIsLoadingDetail(true);
    setDetailError(null);
    setSelectedDetail(null);

    try {
      const detail = await getInspection(item.id);
      setSelectedDetail(detail);
    } catch (err: unknown) {
      console.error("Failed to load inspection detail:", err);
      if (err instanceof ApiError) {
        setDetailError(err.message || "Inspection details could not be retrieved.");
      } else {
        setDetailError("Failed to fetch inspection details from server.");
      }
    } finally {
      setIsLoadingDetail(false);
    }
  };

  const handleCloseDetail = () => {
    setSelectedInspectionId(null);
    setSelectedDetail(null);
    setDetailError(null);
  };

  // Filter items client-side if selected
  const filteredItems = items.filter((item) => {
    if (decisionFilter === "all") return true;
    return item.decision.toLowerCase() === decisionFilter;
  });

  // Convert selected detail to shared result view data
  const detailViewData: InspectionResultData | null = selectedDetail
    ? {
        id: selectedDetail.id,
        decision: selectedDetail.decision,
        confidence: selectedDetail.confidence,
        severity: selectedDetail.severity,
        defect_type: selectedDetail.defect_type,
        defect_confidence: selectedDetail.defect_confidence,
        anomaly_map_overlay: selectedDetail.anomaly_map_overlay,
        gradcam_overlay: selectedDetail.gradcam_overlay,
        attention_overlay: selectedDetail.attention_overlay,
        fusion_importance: selectedDetail.fusion_importance,
        reasoning_text: selectedDetail.reasoning_text,
        reasoning_source: selectedDetail.reasoning_source,
        thumbnail: selectedDetail.thumbnail,
        created_at: selectedDetail.created_at,
        credits_consumed: selectedDetail.credits_consumed,
      }
    : null;

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header & Telemetry Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <History className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              Inspection History & Audit Log
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                AUDIT LEDGER
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              Persisted inspection telemetry, anomaly overlays, and AI diagnostic records
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            onClick={() => loadHistory(page)}
            disabled={isLoading}
            className="font-mono text-xs gap-1.5 h-9"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            Refresh
          </Button>

          <Link href="/inspect">
            <Button
              size="sm"
              className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider font-bold gap-1.5 h-9"
            >
              New Inspection
            </Button>
          </Link>
        </div>
      </div>

      {/* 2. Filters & Metrics Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 p-3 rounded-lg border border-border bg-surface">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs text-muted-foreground">Filter Decision:</span>
          <div className="inline-flex rounded-md border border-border p-0.5 bg-secondary/30 font-mono text-xs">
            <button
              onClick={() => setDecisionFilter("all")}
              className={`px-2.5 py-1 rounded transition-colors ${
                decisionFilter === "all"
                  ? "bg-accent text-accent-foreground font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              All ({total})
            </button>
            <button
              onClick={() => setDecisionFilter("anomalous")}
              className={`px-2.5 py-1 rounded transition-colors ${
                decisionFilter === "anomalous"
                  ? "bg-alert text-alert-foreground font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Anomalous
            </button>
            <button
              onClick={() => setDecisionFilter("normal")}
              className={`px-2.5 py-1 rounded transition-colors ${
                decisionFilter === "normal"
                  ? "bg-success text-success-foreground font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Normal
            </button>
          </div>
        </div>

        <div className="flex items-center gap-4 font-mono text-xs text-muted-foreground">
          <span>
            Showing <strong className="text-foreground">{filteredItems.length}</strong> of{" "}
            <strong className="text-foreground">{total}</strong> runs
          </span>
          <span>
            Page <strong className="text-foreground">{page}</strong> of{" "}
            <strong className="text-foreground">{totalPages}</strong>
          </span>
        </div>
      </div>

      {/* 3. Error State */}
      {error && (
        <div className="p-4 rounded-lg border border-destructive/40 bg-destructive/10 text-destructive-foreground flex items-center gap-3">
          <AlertCircle className="h-5 w-5 shrink-0 text-destructive" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      )}

      {/* 4. Inspection Grid / Cards */}
      {isLoading ? (
        <div className="py-20 flex flex-col items-center justify-center space-y-4">
          <div className="flex h-12 w-12 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <RefreshCw className="h-6 w-6 animate-spin text-accent" />
          </div>
          <p className="font-mono text-xs text-muted-foreground">
            Loading historical audit ledger...
          </p>
        </div>
      ) : filteredItems.length === 0 ? (
        <Card className="border-border bg-surface border-dashed">
          <CardContent className="p-16 flex flex-col items-center justify-center text-center space-y-4">
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-border bg-secondary/40 text-muted-foreground">
              <Clock className="h-8 w-8" />
            </div>
            <div className="space-y-1 max-w-sm">
              <h3 className="font-heading font-semibold text-foreground text-base">
                No Inspections Found
              </h3>
              <p className="font-mono text-xs text-muted-foreground leading-relaxed">
                {decisionFilter !== "all"
                  ? `No inspection runs matched the "${decisionFilter}" filter.`
                  : "No surface inspections have been recorded yet for your operator account."}
              </p>
            </div>
            <Link href="/inspect">
              <Button size="sm" className="bg-accent text-accent-foreground font-mono text-xs uppercase tracking-wider">
                Run First Inspection
              </Button>
            </Link>
          </CardContent>
        </Card>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
          {filteredItems.map((item) => {
            const isAnomalous = item.decision.toLowerCase() === "anomalous";
            const confidencePct = Math.round(item.confidence * 1000) / 10;
            const dateStr = new Date(item.created_at).toLocaleDateString(undefined, {
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
            });

            return (
              <motion.div
                key={item.id}
                whileHover={shouldReduceMotion ? undefined : { y: -2 }}
                transition={{ duration: 0.15 }}
              >
                <Card
                  onClick={() => handleSelectItem(item)}
                  className="group cursor-pointer border-border hover:border-accent/60 bg-surface transition-all overflow-hidden shadow-xs hover:shadow-md"
                >
                  {/* Thumbnail Container */}
                  <div className="relative aspect-square w-full bg-black/40 overflow-hidden flex items-center justify-center border-b border-border">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={item.thumbnail}
                      alt={`Inspection specimen ${item.id.slice(0, 8)}`}
                      className="w-full h-full object-contain group-hover:scale-105 transition-transform duration-300"
                    />

                    {/* Status Badge Tag */}
                    <div className="absolute top-2 left-2">
                      <Badge
                        className={`font-mono text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 shadow-sm ${
                          isAnomalous
                            ? "bg-alert text-alert-foreground border-transparent"
                            : "bg-success text-success-foreground border-transparent"
                        }`}
                      >
                        {isAnomalous ? "ANOMALOUS" : "NORMAL"}
                      </Badge>
                    </div>

                    {/* Hover Prompt */}
                    <div className="absolute inset-0 bg-black/50 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-1.5 text-white font-mono text-xs">
                      <Eye className="h-4 w-4 text-accent" />
                      <span>View Telemetry</span>
                    </div>
                  </div>

                  {/* Card Content Details */}
                  <CardContent className="p-3.5 space-y-2">
                    <div className="flex items-center justify-between font-mono text-xs">
                      <span className="font-semibold text-foreground">
                        {item.defect_type
                          ? item.defect_type.replace(/_/g, " ")
                          : isAnomalous
                          ? "Anomaly"
                          : "Conformant"}
                      </span>
                      <span className="text-muted-foreground">{confidencePct}%</span>
                    </div>

                    <div className="flex items-center justify-between text-[11px] font-mono text-muted-foreground pt-1 border-t border-border/60">
                      <span className="flex items-center gap-1">
                        <Calendar className="h-3 w-3 text-muted-foreground" />
                        {dateStr}
                      </span>
                      <span className="flex items-center gap-1 text-accent">
                        <Coins className="h-3 w-3" />
                        {item.credits_consumed} CR
                      </span>
                    </div>
                  </CardContent>
                </Card>
              </motion.div>
            );
          })}
        </div>
      )}

      {/* 5. Pagination Bar */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between border-t border-border pt-4">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            disabled={page <= 1 || isLoading}
            className="font-mono text-xs gap-1 h-8"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            Previous
          </Button>

          <span className="font-mono text-xs text-muted-foreground">
            Page {page} of {totalPages}
          </span>

          <Button
            variant="outline"
            size="sm"
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            disabled={page >= totalPages || isLoading}
            className="font-mono text-xs gap-1 h-8"
          >
            Next
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
        </div>
      )}

      {/* 6. Inspection Detail Modal / Drawer */}
      <AnimatePresence>
        {selectedInspectionId && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 overflow-y-auto bg-black/60 backdrop-blur-xs">
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              transition={{ duration: 0.2 }}
              className="relative w-full max-w-4xl max-h-[90vh] bg-background border border-border rounded-xl shadow-2xl overflow-y-auto p-6 space-y-4"
            >
              {/* Modal Top Bar */}
              <div className="flex items-center justify-between border-b border-border pb-3">
                <div className="flex items-center gap-2">
                  <div className="flex h-8 w-8 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent">
                    <Eye className="h-4 w-4" />
                  </div>
                  <h2 className="font-heading font-bold text-lg text-foreground">
                    Historical Inspection Detail
                  </h2>
                </div>

                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleCloseDetail}
                  className="h-8 w-8 p-0 rounded-full text-muted-foreground hover:text-foreground"
                >
                  <X className="h-4 w-4" />
                </Button>
              </div>

              {/* Loading Detail State */}
              {isLoadingDetail && (
                <div className="py-20 flex flex-col items-center justify-center space-y-4">
                  <RefreshCw className="h-8 w-8 animate-spin text-accent" />
                  <p className="font-mono text-xs text-muted-foreground">
                    Retrieving full explainability matrices & overlays...
                  </p>
                </div>
              )}

              {/* Detail Error State */}
              {detailError && (
                <div className="p-4 rounded-lg border border-destructive/40 bg-destructive/10 text-destructive-foreground">
                  <p className="text-sm font-medium">{detailError}</p>
                </div>
              )}

              {/* Rendered Shared Results View Component */}
              {!isLoadingDetail && detailViewData && (
                <div className="space-y-4">
                  <InspectionResultView data={detailViewData} showHeaderDetails={true} />

                  <div className="pt-4 border-t border-border flex justify-end">
                    <Button
                      variant="outline"
                      onClick={handleCloseDetail}
                      className="font-mono text-xs"
                    >
                      Close Telemetry
                    </Button>
                  </div>
                </div>
              )}
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
