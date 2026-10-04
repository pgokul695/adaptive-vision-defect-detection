"use client";

import * as React from "react";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  Shield,
  Users,
  Coins,
  Activity,
  Plus,
  Minus,
  RefreshCw,
  Search,
  CheckCircle2,
  AlertTriangle,
  X,
  Clock,
  Layers,
  Sparkles,
  Zap,
  Sliders,
  Filter,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { PaginationControls } from "@/components/pagination-controls";
import {
  listAllUsers,
  adjustUserCredits,
  getAdminUsage,
  AdminUserItem,
  AdminUsageResponse,
  ApiError,
} from "@/lib/api";

const USERS_PAGE_SIZE = 10;
const LOGS_PAGE_SIZE = 15;

export default function AdminPage() {
  const shouldReduceMotion = useReducedMotion();

  // Users State
  const [users, setUsers] = React.useState<AdminUserItem[]>([]);
  const [isLoadingUsers, setIsLoadingUsers] = React.useState(true);
  const [userSearchQuery, setUserSearchQuery] = React.useState("");
  const [usersPage, setUsersPage] = React.useState(1);

  // Platform Usage State
  const [usageData, setUsageData] = React.useState<AdminUsageResponse | null>(null);
  const [isLoadingUsage, setIsLoadingUsage] = React.useState(true);
  const [logsPage, setLogsPage] = React.useState(1);

  // Credit Adjustment Modal State
  const [selectedUserForAdjustment, setSelectedUserForAdjustment] = React.useState<AdminUserItem | null>(null);
  const [adjustAmount, setAdjustAmount] = React.useState<number>(100);
  const [adjustReference, setAdjustReference] = React.useState("");
  const [isAdjusting, setIsAdjusting] = React.useState(false);
  const [adjustError, setAdjustError] = React.useState<string | null>(null);
  const [adjustSuccessMsg, setAdjustSuccessMsg] = React.useState<string | null>(null);

  // Load All Users
  const loadUsers = React.useCallback(async () => {
    setIsLoadingUsers(true);
    try {
      const data = await listAllUsers();
      setUsers(data);
    } catch (err: unknown) {
      console.error("Failed to load users:", err);
    } finally {
      setIsLoadingUsers(false);
    }
  }, []);

  // Load Platform Usage
  const loadUsage = React.useCallback(async (targetPage: number) => {
    setIsLoadingUsage(true);
    try {
      const data = await getAdminUsage(targetPage, LOGS_PAGE_SIZE);
      setUsageData(data);
      setLogsPage(data.page);
    } catch (err: unknown) {
      console.error("Failed to load admin usage:", err);
    } finally {
      setIsLoadingUsage(false);
    }
  }, []);

  React.useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  React.useEffect(() => {
    loadUsage(logsPage);
  }, [loadUsage, logsPage]);

  // Filtered Users
  const filteredUsers = React.useMemo(() => {
    if (!userSearchQuery.trim()) return users;
    const q = userSearchQuery.toLowerCase();
    return users.filter(
      (u) =>
        u.email.toLowerCase().includes(q) ||
        u.role.toLowerCase().includes(q) ||
        u.id.toLowerCase().includes(q)
    );
  }, [users, userSearchQuery]);

  const totalFilteredUsers = filteredUsers.length;
  const totalUserPages = Math.max(1, Math.ceil(totalFilteredUsers / USERS_PAGE_SIZE));
  const paginatedUsers = React.useMemo(() => {
    const start = (usersPage - 1) * USERS_PAGE_SIZE;
    return filteredUsers.slice(start, start + USERS_PAGE_SIZE);
  }, [filteredUsers, usersPage]);

  // Handle Adjustment Submit
  const handlePerformAdjustment = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedUserForAdjustment) return;

    if (adjustAmount === 0 || isNaN(adjustAmount)) {
      setAdjustError("Adjustment amount must be a non-zero integer.");
      return;
    }

    setIsAdjusting(true);
    setAdjustError(null);
    try {
      const note = adjustReference.trim() || undefined;
      const res = await adjustUserCredits(selectedUserForAdjustment.id, adjustAmount, note);

      // Update in state
      setUsers((prev) =>
        prev.map((u) =>
          u.id === selectedUserForAdjustment.id ? { ...u, credit_balance: res.new_balance } : u
        )
      );

      setAdjustSuccessMsg(
        `Successfully adjusted ${adjustAmount > 0 ? `+${adjustAmount}` : adjustAmount} credits for ${
          selectedUserForAdjustment.email
        }. New balance: ${res.new_balance} CR.`
      );
      setSelectedUserForAdjustment(null);
      setAdjustAmount(100);
      setAdjustReference("");
      // Refresh platform usage logs
      loadUsage(1);
    } catch (err: unknown) {
      console.error("Adjustment failed:", err);
      if (err instanceof ApiError) {
        setAdjustError(err.message || "Failed to adjust credits.");
      } else {
        setAdjustError("An unexpected error occurred during credit adjustment.");
      }
    } finally {
      setIsAdjusting(false);
    }
  };

  const summary = usageData?.summary;
  const logs = usageData?.logs || [];
  const totalLogs = usageData?.total_logs || 0;
  const totalLogPages = Math.max(1, Math.ceil(totalLogs / LOGS_PAGE_SIZE));

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <Shield className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              System Administration Console
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                SUPERUSER PRIVILEGED
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              User ledger management, credit grants & adjustments, and platform-wide telemetry
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              loadUsers();
              loadUsage(logsPage);
            }}
            disabled={isLoadingUsers || isLoadingUsage}
            className="font-mono text-xs gap-1.5 h-9"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${
                isLoadingUsers || isLoadingUsage ? "animate-spin" : ""
              }`}
            />
            Refresh Telemetry
          </Button>
        </div>
      </div>

      {/* 2. Success Banner */}
      <AnimatePresence>
        {adjustSuccessMsg && (
          <motion.div
            initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            className="p-4 rounded-lg border border-success/40 bg-success/10 text-foreground flex items-center justify-between gap-3 font-mono text-xs"
          >
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-success shrink-0" />
              <span>{adjustSuccessMsg}</span>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setAdjustSuccessMsg(null)}
              className="h-7 text-xs text-muted-foreground hover:text-foreground"
            >
              Dismiss
            </Button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* 3. Platform Metric Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Registered Operators</span>
              <Users className="h-4 w-4 text-accent" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {users.length}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              Admins: {users.filter((u) => u.role === "admin").length} • Standard:{" "}
              {users.filter((u) => u.role !== "admin").length}
            </p>
          </CardContent>
        </Card>

        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Platform Requests (All-Time)</span>
              <Activity className="h-4 w-4 text-blue-500" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary ? summary.total_requests_all_time.toLocaleString() : "--"}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              30-day: {summary ? summary.total_requests_last_30_days.toLocaleString() : "--"}
            </p>
          </CardContent>
        </Card>

        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Platform Credits Burned</span>
              <Coins className="h-4 w-4 text-amber-500" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {summary ? summary.total_credits_consumed_all_time.toLocaleString() : "--"}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              30-day: {summary ? summary.total_credits_consumed_last_30_days.toLocaleString() : "--"}
            </p>
          </CardContent>
        </Card>

        <Card className="border-border bg-surface">
          <CardContent className="p-4 space-y-1">
            <div className="flex items-center justify-between text-muted-foreground font-mono text-xs">
              <span>Cumulative Ledger Pool</span>
              <Coins className="h-4 w-4 text-success" />
            </div>
            <div className="text-2xl font-bold font-heading text-foreground">
              {users.reduce((acc, u) => acc + (u.credit_balance || 0), 0).toLocaleString()}
            </div>
            <p className="font-mono text-[11px] text-muted-foreground">
              Active circulating credits across all users
            </p>
          </CardContent>
        </Card>
      </div>

      {/* 4. User Directory & Credit Adjustments Table */}
      <Card className="border-border bg-surface overflow-hidden">
        <CardHeader className="py-3.5 px-4 bg-secondary/30 border-b border-border flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <CardTitle className="text-sm font-mono flex items-center gap-2">
              <Users className="h-4 w-4 text-accent" />
              Registered User Directory
            </CardTitle>
            <CardDescription className="text-xs font-mono">
              Live balances calculated from transaction ledger with instant admin credit adjustment.
            </CardDescription>
          </div>

          {/* Search Box */}
          <div className="relative w-full sm:w-64">
            <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-muted-foreground" />
            <Input
              placeholder="Search by email or role..."
              value={userSearchQuery}
              onChange={(e) => {
                setUserSearchQuery(e.target.value);
                setUsersPage(1);
              }}
              className="pl-8 h-8 text-xs font-mono bg-background"
            />
          </div>
        </CardHeader>
        <CardContent className="p-0">
          {isLoadingUsers ? (
            <div className="py-16 flex flex-col items-center justify-center space-y-3">
              <RefreshCw className="h-6 w-6 animate-spin text-accent" />
              <p className="font-mono text-xs text-muted-foreground">Loading directory...</p>
            </div>
          ) : paginatedUsers.length === 0 ? (
            <div className="p-12 text-center space-y-2 font-mono text-xs text-muted-foreground">
              <Users className="h-8 w-8 text-muted-foreground/40 mx-auto" />
              <p className="text-foreground font-semibold">No users found</p>
              <p>No operator accounts match the query.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead>
                  <tr className="border-b border-border bg-secondary/20 text-muted-foreground text-[11px] uppercase tracking-wider">
                    <th className="py-2.5 px-4 font-semibold">User Email</th>
                    <th className="py-2.5 px-4 font-semibold">Role</th>
                    <th className="py-2.5 px-4 font-semibold">Email Verified</th>
                    <th className="py-2.5 px-4 font-semibold">Created</th>
                    <th className="py-2.5 px-4 font-semibold">Credit Balance</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {paginatedUsers.map((u) => {
                    const isAdm = u.role.toLowerCase() === "admin";
                    const createdDate = new Date(u.created_at).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                      year: "numeric",
                    });

                    return (
                      <tr key={u.id} className="hover:bg-secondary/15 transition-colors">
                        <td className="py-3 px-4 font-medium text-foreground">
                          {u.email}
                        </td>
                        <td className="py-3 px-4">
                          <Badge
                            className={`font-mono text-[10px] uppercase font-bold ${
                              isAdm
                                ? "bg-accent text-accent-foreground"
                                : "bg-secondary text-foreground"
                            }`}
                          >
                            {u.role}
                          </Badge>
                        </td>
                        <td className="py-3 px-4">
                          {u.email_verified ? (
                            <span className="text-success flex items-center gap-1">
                              <CheckCircle2 className="h-3.5 w-3.5" />
                              Verified
                            </span>
                          ) : (
                            <span className="text-muted-foreground">Unverified</span>
                          )}
                        </td>
                        <td className="py-3 px-4 text-muted-foreground">{createdDate}</td>
                        <td className="py-3 px-4">
                          <span className="font-bold text-accent">
                            {u.credit_balance.toLocaleString()} CR
                          </span>
                        </td>
                        <td className="py-3 px-4 text-right">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => {
                              setSelectedUserForAdjustment(u);
                              setAdjustAmount(100);
                              setAdjustReference("");
                              setAdjustError(null);
                            }}
                            className="h-7 text-xs font-mono gap-1"
                          >
                            <Sliders className="h-3.5 w-3.5 text-accent" />
                            Adjust Credits
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* User Directory Pagination */}
          <div className="p-4">
            <PaginationControls
              currentPage={usersPage}
              totalPages={totalUserPages}
              onPageChange={(p) => setUsersPage(p)}
              totalItems={totalFilteredUsers}
              pageSize={USERS_PAGE_SIZE}
              isLoading={isLoadingUsers}
            />
          </div>
        </CardContent>
      </Card>

      {/* 5. System-Wide Telemetry Logs Table */}
      <Card className="border-border bg-surface overflow-hidden">
        <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
          <div>
            <CardTitle className="text-sm font-mono flex items-center gap-2">
              <Activity className="h-4 w-4 text-accent" />
              Platform-Wide Inference Audit Logs
            </CardTitle>
            <CardDescription className="text-xs font-mono">
              Complete stream of all inference requests executed across the platform.
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono text-xs">
            {totalLogs} Events
          </Badge>
        </CardHeader>
        <CardContent className="p-0">
          {isLoadingUsage ? (
            <div className="py-16 flex flex-col items-center justify-center space-y-3">
              <RefreshCw className="h-6 w-6 animate-spin text-accent" />
              <p className="font-mono text-xs text-muted-foreground">Loading audit telemetry...</p>
            </div>
          ) : logs.length === 0 ? (
            <div className="p-12 text-center space-y-2 font-mono text-xs text-muted-foreground">
              <Activity className="h-8 w-8 text-muted-foreground/40 mx-auto" />
              <p className="text-foreground font-semibold">No platform usage recorded</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead>
                  <tr className="border-b border-border bg-secondary/20 text-muted-foreground text-[11px] uppercase tracking-wider">
                    <th className="py-2.5 px-4 font-semibold">Timestamp</th>
                    <th className="py-2.5 px-4 font-semibold">User ID</th>
                    <th className="py-2.5 px-4 font-semibold">Endpoint</th>
                    <th className="py-2.5 px-4 font-semibold">Credits Billed</th>
                    <th className="py-2.5 px-4 font-semibold">Latency</th>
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
                        <td className="py-3 px-4">
                          <code className="text-[11px] bg-secondary/60 text-foreground px-1.5 py-0.5 rounded border border-border">
                            {log.user_id.slice(0, 8)}...
                          </code>
                        </td>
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

          {/* Audit Logs Pagination */}
          <div className="p-4">
            <PaginationControls
              currentPage={logsPage}
              totalPages={totalLogPages}
              onPageChange={(p) => setLogsPage(p)}
              totalItems={totalLogs}
              pageSize={LOGS_PAGE_SIZE}
              isLoading={isLoadingUsage}
            />
          </div>
        </CardContent>
      </Card>

      {/* MODAL: Credit Adjustment Dialog */}
      <AnimatePresence>
        {selectedUserForAdjustment && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs">
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              className="w-full max-w-md bg-background border border-border rounded-xl shadow-2xl overflow-hidden p-6 space-y-4"
            >
              <div className="flex items-center justify-between border-b border-border pb-3">
                <div className="flex items-center gap-2">
                  <Coins className="h-5 w-5 text-accent" />
                  <h3 className="font-heading font-bold text-base text-foreground">
                    Adjust User Credits
                  </h3>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setSelectedUserForAdjustment(null)}
                  className="h-8 w-8 p-0 rounded-full text-muted-foreground"
                >
                  <X className="h-4 w-4" />
                </Button>
              </div>

              {adjustError && (
                <div className="p-3 rounded border border-destructive/40 bg-destructive/10 text-xs text-destructive">
                  {adjustError}
                </div>
              )}

              <form onSubmit={handlePerformAdjustment} className="space-y-4">
                <div className="p-3 rounded-lg border border-border bg-secondary/30 text-xs font-mono space-y-1">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Target Account:</span>
                    <span className="font-semibold text-foreground truncate max-w-[200px]">
                      {selectedUserForAdjustment.email}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Current Balance:</span>
                    <span className="font-bold text-accent">
                      {selectedUserForAdjustment.credit_balance} CR
                    </span>
                  </div>
                </div>

                <div className="space-y-1.5 font-mono text-xs">
                  <label htmlFor="adjust-amount" className="font-semibold text-foreground">
                    Credit Adjustment Amount
                  </label>
                  <div className="flex items-center gap-2">
                    <Input
                      id="adjust-amount"
                      type="number"
                      value={adjustAmount}
                      onChange={(e) => setAdjustAmount(parseInt(e.target.value, 10) || 0)}
                      required
                      className="font-mono text-xs"
                    />
                    <div className="flex gap-1 shrink-0">
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => setAdjustAmount((a) => a + 100)}
                        className="h-9 px-2 text-xs"
                      >
                        +100
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => setAdjustAmount((a) => a - 100)}
                        className="h-9 px-2 text-xs"
                      >
                        -100
                      </Button>
                    </div>
                  </div>
                  <p className="text-[11px] text-muted-foreground">
                    Positive number to grant credits, negative number to deduct.
                  </p>
                </div>

                <div className="space-y-1.5 font-mono text-xs">
                  <label htmlFor="adjust-reference" className="font-semibold text-foreground">
                    Audit Note / Reason (Optional)
                  </label>
                  <Input
                    id="adjust-reference"
                    placeholder="e.g. Compensation grant, pilot trial credits"
                    value={adjustReference}
                    onChange={(e) => setAdjustReference(e.target.value)}
                    maxLength={255}
                    className="font-mono text-xs"
                  />
                  <p className="text-[11px] text-muted-foreground">
                    Recorded in the ledger reference column and visible in user transaction history.
                  </p>
                </div>

                <div className="pt-2 flex items-center justify-end gap-2 border-t border-border">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => setSelectedUserForAdjustment(null)}
                    disabled={isAdjusting}
                    className="font-mono text-xs"
                  >
                    Cancel
                  </Button>
                  <Button
                    type="submit"
                    disabled={isAdjusting || adjustAmount === 0}
                    className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase font-bold"
                  >
                    {isAdjusting ? "Recording..." : `Confirm ${adjustAmount >= 0 ? `+${adjustAmount}` : adjustAmount} CR`}
                  </Button>
                </div>
              </form>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
