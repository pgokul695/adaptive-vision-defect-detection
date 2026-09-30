"use client";

import Link from "next/link";
import {
  Crosshair,
  ArrowRight,
  ShieldCheck,
  Zap,
  Activity,
  Cpu,
  Layers,
  Terminal,
  ScanEye,
  CheckCircle2,
  FileCode2,
} from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useAuth } from "@/context/auth-context";

export default function LandingPage() {
  const shouldReduceMotion = useReducedMotion();
  const { isAuthenticated } = useAuth();

  const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: shouldReduceMotion
        ? { duration: 0.2 }
        : { staggerChildren: 0.1, delayChildren: 0.05 },
    },
  };

  const itemVariants = {
    hidden: shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: 15 },
    visible: {
      opacity: 1,
      y: 0,
      transition: { duration: 0.35, ease: "easeOut" as const },
    },
  };

  return (
    <div className="flex-1 w-full flex flex-col justify-center items-center">
      {/* Hero Section */}
      <section className="w-full max-w-7xl mx-auto px-4 py-16 sm:py-24 sm:px-6 lg:px-8 flex flex-col items-center text-center">
        <motion.div
          variants={containerVariants}
          initial="hidden"
          animate="visible"
          className="flex flex-col items-center w-full"
        >
          {/* Telemetry pill */}
          <motion.div variants={itemVariants} className="inline-flex items-center gap-2 rounded-full border border-accent/40 bg-accent/10 px-3.5 py-1 font-mono text-xs text-accent mb-6">
            <Activity className="h-3.5 w-3.5" />
            <span>INSPECTION CORE ACTIVE</span>
            <span className="text-accent/60">•</span>
            <span>SVM-FUSION 5-VIEW TTA</span>
          </motion.div>

          {/* Hero headline */}
          <motion.h1
            variants={itemVariants}
            className="font-heading text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-foreground max-w-4xl"
          >
            Real-Time Industrial Defect Detection with{" "}
            <span className="text-accent underline decoration-accent/40 underline-offset-8">
              Adaptive Vision Fusion
            </span>
          </motion.h1>

          <motion.p
            variants={itemVariants}
            className="mt-6 text-base sm:text-lg text-muted-foreground max-w-2xl leading-relaxed font-sans"
          >
            Automated optical surface inspection engineered for high-throughput
            manufacturing lines. Combines multi-level feature pyramid fusion,
            calibrated SVM classification, and explainable defect telemetry.
          </motion.p>

          {/* Dual Delivery Badges */}
          <motion.div variants={itemVariants} className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <span className="rounded bg-secondary/80 border border-border px-2.5 py-1 font-mono text-xs text-muted-foreground">
              OPERATOR WEB CONSOLE
            </span>
            <span className="text-muted-foreground font-mono">•</span>
            <span className="rounded bg-secondary/80 border border-border px-2.5 py-1 font-mono text-xs text-muted-foreground">
              VERSIONED REST API (POST /v1/predict)
            </span>
            <span className="text-muted-foreground font-mono">•</span>
            <span className="rounded bg-secondary/80 border border-border px-2.5 py-1 font-mono text-xs text-muted-foreground">
              PYTHON SDK (defectlens-sdk)
            </span>
          </motion.div>

          {/* CTA Buttons */}
          <motion.div variants={itemVariants} className="mt-8 flex flex-wrap items-center justify-center gap-4">
            <Link href={isAuthenticated ? "/inspect" : "/signup"}>
              <Button size="lg" className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 px-6 h-11">
                {isAuthenticated ? "Launch Station" : "Get Started Free"}
                <ArrowRight className="h-4 w-4" />
              </Button>
            </Link>
            <Link href="/pricing">
              <Button size="lg" variant="outline" className="font-mono text-xs uppercase tracking-wider px-6 h-11">
                View Credit Tiers
              </Button>
            </Link>
            <Link href="/inspect">
              <Button size="lg" variant="secondary" className="font-mono text-xs uppercase tracking-wider px-6 h-11">
                Live Console Demo
              </Button>
            </Link>
          </motion.div>

          {/* Industrial Benchmark Telemetry Bar */}
          <motion.div
            variants={itemVariants}
            className="mt-16 w-full max-w-4xl grid grid-cols-2 sm:grid-cols-4 gap-3 text-left font-mono"
          >
            <div className="rounded-md border border-border bg-surface p-4 shadow-xs">
              <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
                LOOCV Accuracy
              </div>
              <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
                84.0%
              </div>
              <div className="text-[10px] text-success mt-0.5 font-semibold">Winning SVM Variant</div>
            </div>

            <div className="rounded-md border border-border bg-surface p-4 shadow-xs">
              <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
                Pyramid Levels
              </div>
              <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
                4 Levels
              </div>
              <div className="text-[10px] text-accent mt-0.5">Fusion Embeddings</div>
            </div>

            <div className="rounded-md border border-border bg-surface p-4 shadow-xs">
              <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
                Inference Mode
              </div>
              <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
                5-View TTA
              </div>
              <div className="text-[10px] text-muted-foreground mt-0.5">Test-Time Ensemble</div>
            </div>

            <div className="rounded-md border border-border bg-surface p-4 shadow-xs">
              <div className="text-[10px] text-muted-foreground uppercase tracking-wider">
                Pipeline Latency
              </div>
              <div className="text-xl sm:text-2xl font-bold text-foreground mt-1">
                &lt; 45ms
              </div>
              <div className="text-[10px] text-success mt-0.5 font-semibold">Sub-Second Stream</div>
            </div>
          </motion.div>
        </motion.div>

        {/* Feature Highlights Grid */}
        <div className="mt-20 w-full max-w-6xl text-left">
          <div className="text-center max-w-2xl mx-auto mb-12">
            <Badge variant="outline" className="font-mono text-xs text-accent border-accent/40 mb-3">
              CORE CAPABILITIES
            </Badge>
            <h2 className="font-heading text-3xl font-bold tracking-tight text-foreground">
              Precision Inspection Architecture
            </h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Three-stage vision pipeline trained on industrial manufacturing benchmarks.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <Card className="border-border bg-surface shadow-xs">
              <CardHeader className="space-y-2">
                <div className="h-10 w-10 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent">
                  <ScanEye className="h-5 w-5" />
                </div>
                <CardTitle className="font-heading text-lg font-bold">
                  Stage 2 Reticle Localization
                </CardTitle>
                <CardDescription className="text-xs text-muted-foreground leading-relaxed">
                  Automatically pinpoints surface defects with sub-millimeter bounding box coordinates and IoU confidence scores.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs font-mono text-muted-foreground">
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>Real-time BBox overlay</span>
                </div>
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>Grad-CAM attention heatmaps</span>
                </div>
              </CardContent>
            </Card>

            <Card className="border-border bg-surface shadow-xs">
              <CardHeader className="space-y-2">
                <div className="h-10 w-10 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent">
                  <Cpu className="h-5 w-5" />
                </div>
                <CardTitle className="font-heading text-lg font-bold">
                  Stage 3 Fusion Classifier
                </CardTitle>
                <CardDescription className="text-xs text-muted-foreground leading-relaxed">
                  Extracts feature embeddings from 4 pyramid levels, evaluated through a Linear SVM subclassifier with 5-view TTA averaging.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs font-mono text-muted-foreground">
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>84% LOOCV validated</span>
                </div>
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>Defect subclass probability distribution</span>
                </div>
              </CardContent>
            </Card>

            <Card className="border-border bg-surface shadow-xs">
              <CardHeader className="space-y-2">
                <div className="h-10 w-10 rounded-md bg-accent/15 border border-accent/30 flex items-center justify-center text-accent">
                  <FileCode2 className="h-5 w-5" />
                </div>
                <CardTitle className="font-heading text-lg font-bold">
                  Versioned API & SDK
                </CardTitle>
                <CardDescription className="text-xs text-muted-foreground leading-relaxed">
                  Seamlessly integrates with automated manufacturing lines via Python SDK client and Bearer token authentication.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs font-mono text-muted-foreground">
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>pip install defectlens-sdk</span>
                </div>
                <div className="flex items-center gap-1.5 text-foreground/80">
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span>Metered ledger transactions</span>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>

        {/* Bottom CTA Banner */}
        <div className="mt-20 w-full max-w-4xl rounded-lg border border-accent/40 bg-accent/10 p-8 sm:p-10 text-center space-y-4">
          <h3 className="font-heading text-2xl font-bold text-foreground">
            Deploy Automated Defect Inspection in Minutes
          </h3>
          <p className="text-sm text-muted-foreground max-w-xl mx-auto">
            Create an operator profile to receive 100 complimentary inspection credits.
            Deploy into production with session-authenticated dashboard access or programmatic API keys.
          </p>
          <div className="pt-2 flex justify-center gap-3">
            <Link href="/signup">
              <Button className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider px-6">
                Register Operator Profile
              </Button>
            </Link>
            <Link href="/pricing">
              <Button variant="outline" className="font-mono text-xs uppercase tracking-wider px-6">
                Explore Pricing
              </Button>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
