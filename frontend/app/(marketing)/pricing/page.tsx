"use client";

import * as React from "react";
import Link from "next/link";
import { Check, ArrowRight, Zap, RefreshCw, Layers } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { getBillingPackages, CreditPackage } from "@/lib/api";
import { PricingCard } from "@/components/pricing-card";

export default function PricingPage() {
  const [packages, setPackages] = React.useState<CreditPackage[]>([]);
  const [isLoading, setIsLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  const fetchPackages = React.useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await getBillingPackages();
      setPackages(data);
    } catch (err: any) {
      setError(err.message || "Failed to load pricing packages");
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    fetchPackages();
  }, [fetchPackages]);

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
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-12 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="text-center max-w-3xl mx-auto mb-12">
        <Badge variant="outline" className="font-mono text-xs text-accent border-accent/40 mb-3">
          USAGE-METERED INFERENCE
        </Badge>
        <h1 className="font-heading text-3xl sm:text-4xl font-extrabold tracking-tight text-foreground">
          Transparent Inspection Credits
        </h1>
        <p className="mt-3 text-sm sm:text-base text-muted-foreground">
          Purchase credit packages for real-time vision inference. Every API call
          or dashboard run is metered 1-for-1 directly via our Postgres transaction ledger.
        </p>
      </div>

      {/* Loading Skeleton */}
      {isLoading && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-5xl mx-auto">
          {[1, 2, 3].map((i) => (
            <Card key={i} className="border-border bg-surface animate-pulse">
              <CardHeader className="space-y-3">
                <div className="h-4 w-24 bg-secondary rounded" />
                <div className="h-8 w-20 bg-secondary rounded" />
                <div className="h-3 w-32 bg-secondary rounded" />
              </CardHeader>
              <CardContent className="space-y-2">
                <div className="h-3 w-full bg-secondary rounded" />
                <div className="h-3 w-3/4 bg-secondary rounded" />
                <div className="h-3 w-5/6 bg-secondary rounded" />
              </CardContent>
              <CardFooter>
                <div className="h-9 w-full bg-secondary rounded" />
              </CardFooter>
            </Card>
          ))}
        </div>
      )}

      {/* Error State */}
      {error && !isLoading && (
        <div className="max-w-md mx-auto p-6 rounded-lg border border-destructive/40 bg-surface text-center space-y-3">
          <div className="text-sm font-semibold text-destructive font-heading">
            Unable to Retrieve Pricing Packages
          </div>
          <p className="text-xs text-muted-foreground">{error}</p>
          <Button
            size="sm"
            variant="outline"
            onClick={fetchPackages}
            className="font-mono text-xs gap-1.5"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Connection
          </Button>
        </div>
      )}

      {/* Pricing Cards */}
      {!isLoading && !error && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-5xl mx-auto">
          {packages.map((pkg) => (
            <PricingCard
              key={pkg.package_id}
              pkg={pkg}
              features={getTierFeatures(pkg.package_id)}
              isPopular={pkg.package_id === "standard"}
              buttonLabel="Get Started"
              href="/signup"
            />
          ))}
        </div>
      )}

      <div className="mt-12 text-center text-xs font-mono text-muted-foreground">
        All purchases are cryptographically logged in the PostgreSQL ledger • Stripe Checkout integration active
      </div>
    </div>
  );
}
