"use client";

import * as React from "react";
import Link from "next/link";
import { motion, useReducedMotion } from "motion/react";
import {
  Activity,
  Coins,
  Clock,
  Key,
  Layers,
  BarChart3,
  RefreshCw,
  AlertCircle,
  CheckCircle2,
  Lock,
  ArrowUpRight,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { PaginationControls } from "@/components/pagination-controls";
import {
  getUsage,
  UserUsageResponse,
  UsageSummary,
  UsageLogItem,
  ApiError,
} from "@/lib/api";

const PAGE_SIZE = 25;

export default function UsagePage() {
  const shouldReduceMotion = useReducedMotion();

  // State
  const [data, setData] = React.useState<UserUsageResponse | null>(null);
  const [page, setPage] = React.useState(1);
  const [isLoading, setIsLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  const loadUsage = React.useCallback(async (targetPage: number) => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await getUsage(targetPage, PAGE_SIZE);
      setData(response);
      setPage(response.page);
    } catch (err: unknown) {
      console.error("Failed to load usage ledger:", err);
      if (err instanceof ApiError) {
        setError(err.message || "Failed to load usage data.");
      } else {
        setError("Network error retrieving usage telemetry.");
      }
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    loadUsage(page);
  }, [loadUsage, page]);

  const summary = data?.summary;
  const logs = data?.logs || [];
  const totalLogs = data?.total_logs || 0;
  const totalPages = Math.max(1, Math.ceil(totalLogs / PAGE_SIZE));

  // Compute daily aggregates from visible logs for the timeline chart
  const timelineData = React.useMemo(() => {
    if (!logs.length) return [];

    const map = new Map<string, { requests: number; credits: number }>();
    // Group newest to oldest
    logs.forEach((log) => {
      const d = new Date(log.created_at);
      const dateKey = d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
      const current = map.get(dateKey) || { requests: 0, credits: 0 };
      current.requests += 1;
      current.credits += log.credits_consumed;
      map.set(dateKey, current);
    });

    const entries = Array.from(map.entries()).reverse(); // chronological
    const maxCredits = Math.max(...entries.map(([, v]) => v.credits), 1);
    return entries.map(([date, val]) => ({
      date,
      requests: val.requests,
      credits: val.credits,
      pct: Math.min(100, Math.round((val.credits / maxCredits) * 100)),
    }));
  }, [logs]);

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header & Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              Usage Ledger & Metering
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                AUDIT TELEMETRY
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              Granular breakdown of inference consumption, credit burn rates, and endpoint latency
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => loadUsage(page)}
            disabled={isLoading}
            className="font-mono text-xs gap-1.5 h-9"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            Refresh
          </Button>

          <Link href="/account/billing">
            <Button
              size="sm"
              className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider font-bold gap-1.5 h-9"
            >
              <Coins className="h-4 w-4" />
              Manage Credits
            </Button>
          </Link>
        </div>
      </div>

      {/* 2. Account Sub-Navigation Bar */}
      <div className="flex border-b border-border font-mono text-xs gap-1">
        <Link
          href="/account/api-keys"
          className="border-b-2 border-transparent text-muted-foreground hover:text-foreground px-4 py-2.5 flex items-center gap-1.5 transition-colors"
        >
          <Key className="h-3.5 w-3.5" />
          API Keys
        </Link>
        <Link
          href="/account/usage"
          className="border-b-2 border-accent text-accent font-semibold px-4 py-2.5 flex items-center gap-1.5"
        >
          <Clock className="h-3.5 w-3.5" />
          Usage Ledger
        </Link>
        <Link
          href="/account/billing"
          className="border-b-2 border-transparent text-muted-foreground hover:text-foreground px-4 py-2.5 flex items-center gap-1.5 transition-colors"
        >
          <Lock className="h-3.5 w-3.5" />
          Billing & Credits
        </Link>
      </div>

      {/* 3. Error Banner */}
      {error && (
        <div className="p-4 rounded-lg border border-destructive/40 bg-destructive/10 text-destructive-foreground flex items-center gap-3">
          <AlertCircle className="h-5 w-5 shrink-0 text-destructive" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      )}

      {/* 4. Metric Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Card 1: All-Time Requests */}
        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>All-Time Inferences</span>
              <Activity className="h-4 w-4 text-accent" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary ? summary.total_requests_all_time.toLocaleString() : "--"}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              30-day: {summary ? summary.total_requests_last_30_days.toLocaleString() : "--"} runs
            </p>
          </CardContent>
        </Card>

        {/* Card 2: All-Time Credits Burned */}
        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Total Credits Burned</span>
              <Coins className="h-4 w-4 text-amber-500" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary ? summary.total_credits_consumed_all_time.toLocaleString() : "--"}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              30-day: {summary ? summary.total_credits_consumed_last_30_days.toLocaleString() : "--"} credits
            </p>
          </CardContent>
        </Card>

        {/* Card 3: Avg Request Cost */}
        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Average Run Cost</span>
              <Zap className="h-4 w-4 text-blue-500" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary && summary.total_requests_all_time > 0
                ? (summary.total_credits_consumed_all_time / summary.total_requests_all_time).toFixed(2)
                : "1.00"}{" "}
              <span className="text-xs font-mono font-normal text-muted-foreground">CR / run</span>
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              Base 1 CR + Reasoning 1 CR
            </p>
          </CardContent>
        </Card>

        {/* Card 4: Active Endpoints */}
        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Active Endpoints</span>
              <Layers className="h-4 w-4 text-accent" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary?.breakdown_by_endpoint.length || 0}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              POST /v1/predict
            </p>
          </CardContent>
        </Card>
      </div>

      {/* 5. Chart & Breakdown Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left 2 Cols: Usage Timeline Bar Chart */}
        <div className="lg:col-span-2">
          <Card className="border-border bg-surface h-full">
            <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
              <div>
                <CardTitle className="text-sm font-mono flex items-center gap-2">
                  <BarChart3 className="h-4 w-4 text-accent" />
                  Consumption Timeline
                </CardTitle>
                <CardDescription className="text-xs font-mono">
                  Daily credits billed across recent inspection activity.
                </CardDescription>
              </div>
            </CardHeader>
            <CardContent className="p-5">
              {timelineData.length === 0 ? (
                <div className="py-16 text-center font-mono text-xs text-muted-foreground space-y-2">
                  <BarChart3 className="h-8 w-8 text-muted-foreground/30 mx-auto" />
                  <p>No logged activity in the selected window.</p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex items-end gap-3 h-44 pt-6 pb-2 border-b border-border">
                    {timelineData.map((item, idx) => (
                      <div
                        key={idx}
                        className="flex-1 flex flex-col items-center gap-1 group relative h-full justify-end"
                      >
                        {/* Tooltip on hover */}
                        <div className="absolute -top-8 bg-black/80 text-white font-mono text-[10px] px-2 py-1 rounded opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none whitespace-nowrap z-10 border border-white/20">
                          {item.credits} CR ({item.requests} runs)
                        </div>

                        {/* Bar */}
                        <div
                          className="w-full max-w-[28px] bg-accent/80 group-hover:bg-accent rounded-t transition-all"
                          style={{
                            height: `${Math.max(8, item.pct)}%`,
                          }}
                        />

                        {/* Date label */}
                        <span className="font-mono text-[10px] text-muted-foreground truncate w-full text-center">
                          {item.date}
                        </span>
                      </div>
                    ))}
                  </div>

                  <div className="flex items-center justify-between font-mono text-[11px] text-muted-foreground">
                    <span>Recent activity intervals</span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded bg-accent" />
                      Credits Consumed
                    </span>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Right Col: Endpoint Breakdown */}
        <div className="lg:col-span-1">
          <Card className="border-border bg-surface h-full">
            <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border">
              <CardTitle className="text-sm font-mono flex items-center gap-2">
                <Layers className="h-4 w-4 text-accent" />
                Endpoint Consumption
              </CardTitle>
              <CardDescription className="text-xs font-mono">
                Burn rate distributed by API URI.
              </CardDescription>
            </CardHeader>
            <CardContent className="p-4 space-y-4">
              {summary?.breakdown_by_endpoint.length === 0 ? (
                <p className="font-mono text-xs text-muted-foreground py-8 text-center">
                  No endpoint records logged yet.
                </p>
              ) : (
                summary?.breakdown_by_endpoint.map((ep) => {
                  const pct =
                    summary.total_credits_consumed_all_time > 0
                      ? Math.round((ep.credits_consumed / summary.total_credits_consumed_all_time) * 100)
                      : 0;
                  return (
                    <div key={ep.endpoint} className="space-y-1.5 font-mono text-xs">
                      <div className="flex justify-between items-center">
                        <span className="font-medium text-foreground truncate max-w-[160px]">
                          {ep.endpoint}
                        </span>
                        <span className="text-accent font-semibold">
                          {ep.credits_consumed} CR ({ep.requests} req)
                        </span>
                      </div>
                      <div className="h-2 w-full bg-secondary rounded-full overflow-hidden border border-border">
                        <div
                          className="h-full bg-accent rounded-full transition-all duration-500"
                          style={{ width: `${Math.max(3, pct)}%` }}
                        />
                      </div>
                    </div>
                  );
                })
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* 6. Paginated Raw Audit Log Table */}
      <Card className="border-border bg-surface overflow-hidden">
        <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
          <div>
            <CardTitle className="text-sm font-mono flex items-center gap-2">
              <Clock className="h-4 w-4 text-accent" />
              Granular Usage Log
            </CardTitle>
            <CardDescription className="text-xs font-mono">
              Immutable ledger entries logged per HTTP inference execution.
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono text-xs">
            {totalLogs} {totalLogs === 1 ? "Event" : "Events"}
          </Badge>
        </CardHeader>
        <CardContent className="p-0">
          {isLoading ? (
            <div className="py-16 flex flex-col items-center justify-center space-y-3">
              <RefreshCw className="h-6 w-6 animate-spin text-accent" />
              <p className="font-mono text-xs text-muted-foreground">Loading audit log...</p>
            </div>
          ) : logs.length === 0 ? (
            <div className="p-12 text-center space-y-2 font-mono text-xs text-muted-foreground">
              <Activity className="h-8 w-8 text-muted-foreground/40 mx-auto" />
              <p className="text-foreground font-semibold">No usage logs recorded yet</p>
              <p>Run a defect inspection to record your first usage event.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead>
                  <tr className="border-b border-border bg-secondary/20 text-muted-foreground text-[11px] uppercase tracking-wider">
                    <th className="py-2.5 px-4 font-semibold">Timestamp</th>
                    <th className="py-2.5 px-4 font-semibold">Endpoint</th>
                    <th className="py-2.5 px-4 font-semibold">Credits Billed</th>
                    <th className="py-2.5 px-4 font-semibold">Latency</th>
                    <th className="py-2.5 px-4 font-semibold">Auth Path</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {logs.map((log) => {
                    const isSuccess = log.status.toLowerCase() === "success";
                    const dateStr = new Date(log.created_at).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                      hour: "2-digit",
                      minute: "2-digit",
                      second: "2-digit",
                    });

                    return (
                      <tr key={log.id} className="hover:bg-secondary/15 transition-colors">
                        <td className="py-3 px-4 text-muted-foreground">{dateStr}</td>
                        <td className="py-3 px-4 font-semibold text-foreground">
                          {log.endpoint}
                        </td>
                        <td className="py-3 px-4">
                          <span className="font-bold text-accent">
                            {log.credits_consumed} CR
                          </span>
                        </td>
                        <td className="py-3 px-4 text-muted-foreground">
                          {Math.round(log.latency_ms)} ms
                        </td>
                        <td className="py-3 px-4">
                          {log.api_key_id ? (
                            <Badge variant="outline" className="font-mono text-[10px]">
                              API Key
                            </Badge>
                          ) : (
                            <Badge variant="outline" className="font-mono text-[10px] text-muted-foreground">
                              Web Session
                            </Badge>
                          )}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {isSuccess ? (
                            <Badge className="bg-success text-success-foreground font-mono text-[10px] uppercase">
                              Success
                            </Badge>
                          ) : (
                            <Badge className="bg-destructive text-destructive-foreground font-mono text-[10px] uppercase">
                              Failed
                            </Badge>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Shared Pagination Controls */}
          <div className="p-4">
            <PaginationControls
              currentPage={page}
              totalPages={totalPages}
              onPageChange={(newPage) => setPage(newPage)}
              totalItems={totalLogs}
              pageSize={PAGE_SIZE}
              isLoading={isLoading}
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
