import Link from "next/link";
import { Crosshair, ArrowRight, ShieldCheck, Zap, Activity, Cpu } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function LandingPage() {
  return (
    <div className="flex-1 w-full flex flex-col justify-center items-center">
      {/* Hero Section */}
      <section className="w-full max-w-7xl mx-auto px-4 py-16 sm:py-24 sm:px-6 lg:px-8 flex flex-col items-center text-center">
        {/* Telemetry pill */}
        <div className="inline-flex items-center gap-2 rounded-full border border-accent/40 bg-accent/10 px-3 py-1 font-mono text-xs text-accent mb-6 animate-pulse">
          <Activity className="h-3.5 w-3.5" />
          <span>INSPECTION CORE ONLINE</span>
          <span className="text-accent/60">•</span>
          <span>SVM-FUSION 5-VIEW TTA</span>
        </div>

        {/* Hero headline */}
        <h1 className="font-heading text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-foreground max-w-4xl">
          Adaptive Industrial Vision &{" "}
          <span className="text-accent underline decoration-accent/40 underline-offset-8">
            Defect Detection
          </span>
        </h1>

        <p className="mt-6 text-base sm:text-lg text-muted-foreground max-w-2xl leading-relaxed">
          High-precision automated optical inspection. DefectLens localizes
          surface anomalies across 4 feature pyramid levels, with multi-view
          fusion classification and instant telemetry.
        </p>

        {/* CTA Buttons */}
        <div className="mt-8 flex flex-wrap items-center justify-center gap-4">
          <Link href="/inspect">
            <Button size="lg" className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 px-6">
              Launch Inspector
              <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
          <Link href="/pricing">
            <Button size="lg" variant="outline" className="font-mono text-xs uppercase tracking-wider px-6">
              Inference Pricing
            </Button>
          </Link>
          <Link href="/dev/design-system">
            <Button size="lg" variant="secondary" className="font-mono text-xs uppercase tracking-wider px-6">
              Design System Spec
            </Button>
          </Link>
        </div>

        {/* Industrial Telemetry Strip */}
        <div className="mt-16 w-full max-w-4xl grid grid-cols-2 sm:grid-cols-4 gap-3 text-left font-mono">
          <div className="rounded-md border border-border bg-surface p-4">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
              LOOCV Accuracy
            </div>
            <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
              84.0%
            </div>
            <div className="text-[10px] text-success mt-0.5">Winning Variant</div>
          </div>

          <div className="rounded-md border border-border bg-surface p-4">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
              Pyramid Levels
            </div>
            <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
              4 Levels
            </div>
            <div className="text-[10px] text-accent mt-0.5">Fusion Features</div>
          </div>

          <div className="rounded-md border border-border bg-surface p-4">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
              Inference Mode
            </div>
            <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
              5-View TTA
            </div>
            <div className="text-[10px] text-muted-foreground mt-0.5">Ensemble Avg</div>
          </div>

          <div className="rounded-md border border-border bg-surface p-4">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
              Inspection Latency
            </div>
            <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
              &lt; 45ms
            </div>
            <div className="text-[10px] text-success mt-0.5">Real-time Stream</div>
          </div>
        </div>

        {/* Feature Cards Skeleton */}
        <div className="mt-12 w-full max-w-5xl grid grid-cols-1 md:grid-cols-3 gap-6 text-left">
          <Card className="border-border bg-surface">
            <CardHeader>
              <div className="h-9 w-9 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent mb-2">
                <Crosshair className="h-4 w-4" />
              </div>
              <CardTitle className="font-heading text-lg font-bold">
                Stage 2 Localization
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Automated bounding box detection and surface segmentation reticles.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <span className="font-mono text-[11px] text-muted-foreground">
                Wire-up coming in future prompt.
              </span>
            </CardContent>
          </Card>

          <Card className="border-border bg-surface">
            <CardHeader>
              <div className="h-9 w-9 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent mb-2">
                <Cpu className="h-4 w-4" />
              </div>
              <CardTitle className="font-heading text-lg font-bold">
                Stage 3 SVM Classifier
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Multi-level pyramid fusion feature embeddings with calibrated confidence.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <span className="font-mono text-[11px] text-muted-foreground">
                Wire-up coming in future prompt.
              </span>
            </CardContent>
          </Card>

          <Card className="border-border bg-surface">
            <CardHeader>
              <div className="h-9 w-9 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent mb-2">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <CardTitle className="font-heading text-lg font-bold">
                Telemetry & Audits
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Metered usage ledger, session RBAC, and developer API key access.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <span className="font-mono text-[11px] text-muted-foreground">
                Wire-up coming in future prompt.
              </span>
            </CardContent>
          </Card>
        </div>
      </section>
    </div>
  );
}
