"use client";

import * as React from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  Coins,
  CreditCard,
  Key,
  Clock,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Info,
  Calendar,
  Layers,
  ArrowUpRight,
  ShieldCheck,
  Lock,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { PricingCard } from "@/components/pricing-card";
import { PaginationControls } from "@/components/pagination-controls";
import {
  getUserCredits,
  getBillingPackages,
  getCreditTransactions,
  createCheckoutSession,
  CreditPackage,
  CreditTransactionItem,
  UserCreditTransactionsResponse,
  ApiError,
} from "@/lib/api";

const PAGE_SIZE = 15;

function BillingPageContent() {
  const shouldReduceMotion = useReducedMotion();
  const searchParams = useSearchParams();

  // State
  const [balance, setBalance] = React.useState<number | null>(null);
  const [packages, setPackages] = React.useState<CreditPackage[]>([]);
  const [transactions, setTransactions] = React.useState<CreditTransactionItem[]>([]);
  const [totalTransactions, setTotalTransactions] = React.useState(0);
  const [page, setPage] = React.useState(1);
  const [totalPages, setTotalPages] = React.useState(1);

  // Loading States
  const [isLoadingBalance, setIsLoadingBalance] = React.useState(true);
  const [isLoadingPackages, setIsLoadingPackages] = React.useState(true);
  const [isLoadingTransactions, setIsLoadingTransactions] = React.useState(true);
  const [buyingPackageId, setBuyingPackageId] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  // Stripe Checkout Return Handling
  const checkoutStatus = searchParams.get("checkout"); // "success" or "canceled"
  const checkoutSessionId = searchParams.get("session_id");
  const [isConfirmingPayment, setIsConfirmingPayment] = React.useState(checkoutStatus === "success");
  const [paymentSuccessMessage, setPaymentSuccessMessage] = React.useState<string | null>(null);
  const [showCanceledNotice, setShowCanceledNotice] = React.useState(checkoutStatus === "canceled");

  // Fetch initial credit balance
  const loadBalance = React.useCallback(async () => {
    setIsLoadingBalance(true);
    try {
      const res = await getUserCredits();
      setBalance(res.credit_balance);
      return res.credit_balance;
    } catch (err: unknown) {
      console.error("Failed to load user credits:", err);
      return null;
    } finally {
      setIsLoadingBalance(false);
    }
  }, []);

  // Fetch credit purchase packages
  const loadPackages = React.useCallback(async () => {
    setIsLoadingPackages(true);
    try {
      const res = await getBillingPackages();
      setPackages(res);
    } catch (err: unknown) {
      console.error("Failed to load packages:", err);
    } finally {
      setIsLoadingPackages(false);
    }
  }, []);

  // Fetch paginated transaction history
  const loadTransactions = React.useCallback(async (targetPage: number) => {
    setIsLoadingTransactions(true);
    try {
      const res = await getCreditTransactions(targetPage, PAGE_SIZE);
      setTransactions(res.items);
      setTotalTransactions(res.total);
      setPage(res.page);
      setTotalPages(res.total_pages);
    } catch (err: unknown) {
      console.error("Failed to load credit transactions:", err);
    } finally {
      setIsLoadingTransactions(false);
    }
  }, []);

  // Initialize data
  React.useEffect(() => {
    loadBalance();
    loadPackages();
  }, [loadBalance, loadPackages]);

  React.useEffect(() => {
    loadTransactions(page);
  }, [loadTransactions, page]);

  // Handle return from Stripe (checkout=success polling logic)
  React.useEffect(() => {
    if (checkoutStatus === "success") {
      let attempts = 0;
      const maxAttempts = 7; // ~10 seconds at 1.5s interval
      let baselineBalance: number | null = null;

      const runPolling = async () => {
        setIsConfirmingPayment(true);
        const initial = await loadBalance();
        baselineBalance = initial;

        const interval = setInterval(async () => {
          attempts += 1;
          const current = await loadBalance();

          // Stop if balance visibly increased or max attempts reached
          if (
            (current !== null && baselineBalance !== null && current > baselineBalance) ||
            attempts >= maxAttempts
          ) {
            clearInterval(interval);
            setIsConfirmingPayment(false);
            setPaymentSuccessMessage(
              `Payment confirmed! Your credit balance has been updated to ${current ?? "--"} credits.`
            );
            loadTransactions(1);
            // Clean URL query params without reloading
            if (typeof window !== "undefined") {
              window.history.replaceState({}, "", "/account/billing");
            }
          }
        }, 1500);

        return () => clearInterval(interval);
      };

      runPolling();
    }
  }, [checkoutStatus, loadBalance, loadTransactions]);

  // Initiate Stripe Checkout session
  const handleBuyPackage = async (pkg: CreditPackage) => {
    setBuyingPackageId(pkg.package_id);
    setError(null);
    try {
      const res = await createCheckoutSession(pkg.package_id);
      if (res.checkout_url) {
        window.location.href = res.checkout_url;
      } else {
        throw new Error("Stripe checkout URL was not received.");
      }
    } catch (err: unknown) {
      console.error("Checkout initiation error:", err);
      if (err instanceof ApiError) {
        setError(err.message || "Failed to create checkout session.");
      } else {
        setError("Network error while connecting to Stripe Checkout.");
      }
      setBuyingPackageId(null);
    }
  };

  const getTierFeatures = (packageId: string) => {
    switch (packageId) {
      case "starter":
        return [
          "Stage 2 defect bounding box reticles",
          "Stage 3 Linear SVM classification",
          "Web inspector dashboard access",
          "Postgres usage ledger audit",
        ];
      case "standard":
        return [
          "Full 3-stage inspection pipeline",
          "5-View Test-Time Augmentation (TTA)",
          "Grad-CAM explainability heatmaps",
          "High-priority inference execution queue",
          "REST API & Python SDK access",
        ];
      case "bulk":
        return [
          "Continuous factory line deployment",
          "Sub-45ms dedicated inference priority",
          "Automated Stripe credit top-up support",
          "Multi-seat team operator management",
          "Exportable CSV/JSON audit history",
        ];
      default:
        return [
          "Stage 2 Localization & Bbox",
          "Stage 3 SVM classification",
          "API & Web Dashboard access",
        ];
    }
  };

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header & Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <Coins className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              Billing & Inspection Credits
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                POSTGRES LEDGER
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              Purchase credit packages for real-time vision inference and view transaction logs
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              loadBalance();
              loadTransactions(page);
            }}
            disabled={isLoadingBalance || isLoadingTransactions}
            className="font-mono text-xs gap-1.5 h-9"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${
                isLoadingBalance || isLoadingTransactions ? "animate-spin" : ""
              }`}
            />
            Refresh
          </Button>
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
          className="border-b-2 border-transparent text-muted-foreground hover:text-foreground px-4 py-2.5 flex items-center gap-1.5 transition-colors"
        >
          <Clock className="h-3.5 w-3.5" />
          Usage Ledger
        </Link>
        <Link
          href="/account/billing"
          className="border-b-2 border-accent text-accent font-semibold px-4 py-2.5 flex items-center gap-1.5"
        >
          <Lock className="h-3.5 w-3.5" />
          Billing & Credits
        </Link>
      </div>

      {/* 3. Notification Banners */}
      {/* Stripe Confirming Banner */}
      <AnimatePresence>
        {isConfirmingPayment && (
          <motion.div
            initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            className="p-4 rounded-lg border border-accent/50 bg-accent/10 text-foreground flex items-center gap-3 font-mono text-xs"
          >
            <RefreshCw className="h-5 w-5 animate-spin text-accent shrink-0" />
            <div>
              <div className="font-semibold text-accent uppercase tracking-wider">
                Confirming Your Payment With Stripe...
              </div>
              <p className="text-muted-foreground">
                Awaiting webhook delivery and ledger credit minting. This normally completes in 1-3 seconds.
              </p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Payment Success Banner */}
      <AnimatePresence>
        {paymentSuccessMessage && (
          <motion.div
            initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            className="p-4 rounded-lg border border-success/50 bg-success/10 text-foreground flex items-center justify-between gap-3 font-mono text-xs"
          >
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="h-5 w-5 text-success shrink-0" />
              <span className="font-semibold">{paymentSuccessMessage}</span>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setPaymentSuccessMessage(null)}
              className="h-7 text-xs text-muted-foreground hover:text-foreground"
            >
              Dismiss
            </Button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Stripe Canceled Neutral Notice (no error styling) */}
      <AnimatePresence>
        {showCanceledNotice && (
          <motion.div
            initial={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : -8 }}
            className="p-4 rounded-lg border border-border bg-secondary/30 text-foreground flex items-center justify-between gap-3 font-mono text-xs"
          >
            <div className="flex items-center gap-2.5 text-muted-foreground">
              <Info className="h-4 w-4 shrink-0 text-accent" />
              <span>Checkout canceled. No charges were made to your account.</span>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setShowCanceledNotice(false)}
              className="h-7 text-xs text-muted-foreground hover:text-foreground"
            >
              Dismiss
            </Button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error Banner */}
      {error && (
        <div className="p-4 rounded-lg border border-destructive/40 bg-destructive/10 text-destructive-foreground flex items-center gap-3">
          <AlertCircle className="h-5 w-5 shrink-0 text-destructive" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      )}

      {/* 4. Current Balance Telemetry Card */}
      <Card className="border-border bg-surface shadow-xs">
        <CardContent className="p-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="text-xs font-mono uppercase tracking-wider text-muted-foreground flex items-center gap-2">
                <Coins className="h-4 w-4 text-accent" />
                Available Inference Balance
              </div>
              <div className="text-4xl font-extrabold font-heading text-foreground flex items-baseline gap-2">
                {isLoadingBalance ? (
                  <span className="text-muted-foreground animate-pulse">--</span>
                ) : (
                  <span>{balance?.toLocaleString()}</span>
                )}
                <span className="text-sm font-mono font-normal text-muted-foreground">
                  Credits Remaining
                </span>
              </div>
              <p className="text-xs font-mono text-muted-foreground">
                Inference deductions: 1 credit per base inspection, +1 credit for Gemini reasoning.
              </p>
            </div>

            <div className="flex items-center gap-2">
              <Link href="/inspect">
                <Button size="sm" className="bg-accent text-accent-foreground font-mono text-xs uppercase font-bold">
                  Launch Inspector
                </Button>
              </Link>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* 5. Purchase Package Cards (reusing PricingCard component) */}
      <div className="space-y-3">
        <div>
          <h2 className="font-heading font-bold text-lg text-foreground flex items-center gap-2">
            <CreditCard className="h-5 w-5 text-accent" />
            Top Up Credits
          </h2>
          <p className="font-mono text-xs text-muted-foreground">
            Hosted Stripe Checkout • Instant cryptographic ledger reconciliation
          </p>
        </div>

        {isLoadingPackages ? (
          <div className="py-12 flex justify-center">
            <RefreshCw className="h-6 w-6 animate-spin text-accent" />
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {packages.map((pkg) => (
              <PricingCard
                key={pkg.package_id}
                pkg={pkg}
                features={getTierFeatures(pkg.package_id)}
                isPopular={pkg.package_id === "standard"}
                buttonLabel={`Buy ${pkg.name} (${pkg.price_display})`}
                isBuying={buyingPackageId === pkg.package_id}
                onBuy={handleBuyPackage}
              />
            ))}
          </div>
        )}
      </div>

      {/* 6. Paginated Transaction History */}
      <Card className="border-border bg-surface overflow-hidden">
        <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
          <div>
            <CardTitle className="text-sm font-mono flex items-center gap-2">
              <Calendar className="h-4 w-4 text-accent" />
              Ledger Transaction History
            </CardTitle>
            <CardDescription className="text-xs font-mono">
              Complete audit records of credit purchases, deductions, and adjustments.
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono text-xs">
            {totalTransactions} {totalTransactions === 1 ? "Record" : "Records"}
          </Badge>
        </CardHeader>
        <CardContent className="p-0">
          {isLoadingTransactions ? (
            <div className="py-16 flex flex-col items-center justify-center space-y-3">
              <RefreshCw className="h-6 w-6 animate-spin text-accent" />
              <p className="font-mono text-xs text-muted-foreground">Loading transaction ledger...</p>
            </div>
          ) : transactions.length === 0 ? (
            <div className="p-12 text-center space-y-2 font-mono text-xs text-muted-foreground">
              <Coins className="h-8 w-8 text-muted-foreground/40 mx-auto" />
              <p className="text-foreground font-semibold">No ledger transactions found</p>
              <p>Purchases and inspection deductions will be logged here.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead>
                  <tr className="border-b border-border bg-secondary/20 text-muted-foreground text-[11px] uppercase tracking-wider">
                    <th className="py-2.5 px-4 font-semibold">Date & Time</th>
                    <th className="py-2.5 px-4 font-semibold">Amount</th>
                    <th className="py-2.5 px-4 font-semibold">Transaction Type</th>
                    <th className="py-2.5 px-4 font-semibold">Reference / Notes</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Transaction ID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {transactions.map((tx) => {
                    const isPositive = tx.amount > 0;
                    const dateStr = new Date(tx.created_at).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                      year: "numeric",
                      hour: "2-digit",
                      minute: "2-digit",
                    });

                    const getTypeBadge = (type: string) => {
                      switch (type.toLowerCase()) {
                        case "purchase":
                          return "bg-success text-success-foreground";
                        case "consumption":
                          return "bg-secondary text-foreground";
                        case "admin_adjustment":
                          return "bg-accent text-accent-foreground";
                        case "refund":
                          return "bg-destructive text-destructive-foreground";
                        default:
                          return "bg-secondary text-muted-foreground";
                      }
                    };

                    return (
                      <tr key={tx.id} className="hover:bg-secondary/15 transition-colors">
                        <td className="py-3 px-4 text-muted-foreground">{dateStr}</td>
                        <td className="py-3 px-4 font-bold">
                          <span
                            className={
                              isPositive
                                ? "text-success"
                                : "text-amber-600 dark:text-amber-400"
                            }
                          >
                            {isPositive ? `+${tx.amount}` : tx.amount} CR
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          <Badge
                            className={`font-mono text-[10px] uppercase font-semibold ${getTypeBadge(
                              tx.type
                            )}`}
                          >
                            {tx.type.replace(/_/g, " ")}
                          </Badge>
                        </td>
                        <td className="py-3 px-4 text-muted-foreground truncate max-w-xs">
                          {tx.reference || "None"}
                        </td>
                        <td className="py-3 px-4 text-right">
                          <code className="text-[11px] text-muted-foreground bg-secondary/50 px-1.5 py-0.5 rounded border border-border">
                            {tx.id.slice(0, 8)}...
                          </code>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Shared Pagination */}
          <div className="p-4">
            <PaginationControls
              currentPage={page}
              totalPages={totalPages}
              onPageChange={(newPage) => setPage(newPage)}
              totalItems={totalTransactions}
              pageSize={PAGE_SIZE}
              isLoading={isLoadingTransactions}
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export default function BillingPage() {
  return (
    <React.Suspense
      fallback={
        <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-12 flex justify-center">
          <RefreshCw className="h-6 w-6 animate-spin text-accent" />
        </div>
      }
    >
      <BillingPageContent />
    </React.Suspense>
  );
}
