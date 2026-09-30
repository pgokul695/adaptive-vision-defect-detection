"use client";

import * as React from "react";
import { useTheme } from "next-themes";
import { useReducedMotion, motion } from "motion/react";
import {
  Crosshair,
  Sliders,
  Terminal,
  Activity,
  Check,
  AlertTriangle,
  Layers,
  Sparkles,
  ArrowRight,
  ShieldCheck,
  Search,
  Eye,
  Key,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { ThemeToggle } from "@/components/theme-toggle";

interface TokenDefinition {
  name: string;
  variable: string;
  darkHex: string;
  lightHex: string;
  description: string;
  cssClass: string;
}

const tokens: TokenDefinition[] = [
  {
    name: "Background",
    variable: "--background",
    darkHex: "#1B1C1E",
    lightHex: "#FAFAF8",
    description: "Canvas base foundation (graphite dark / warm paper light)",
    cssClass: "bg-background border border-border text-foreground",
  },
  {
    name: "Surface / Card",
    variable: "--surface",
    darkHex: "#212327",
    lightHex: "#FFFFFF",
    description: "Inspection cards, control panels, modal surfaces",
    cssClass: "bg-surface border border-border text-foreground",
  },
  {
    name: "Surface Elevated",
    variable: "--surface-elevated",
    darkHex: "#282A30",
    lightHex: "#F4F3EE",
    description: "Popovers, dropdown menus, floating tooltips",
    cssClass: "bg-surface-elevated border border-border text-foreground",
  },
  {
    name: "Border / Input",
    variable: "--border",
    darkHex: "#33353A",
    lightHex: "#E4E2DD",
    description: "Hairline precision dividers and component borders",
    cssClass: "bg-border text-foreground",
  },
  {
    name: "Foreground (Primary)",
    variable: "--foreground",
    darkHex: "#ECE9E2",
    lightHex: "#1C1B19",
    description: "High-contrast headings, primary text, key values",
    cssClass: "bg-foreground text-background",
  },
  {
    name: "Muted / Secondary Text",
    variable: "--muted-foreground",
    darkHex: "#9B9994",
    lightHex: "#6B6862",
    description: "Secondary labels, telemetry units, timestamps",
    cssClass: "bg-muted-foreground text-background",
  },
  {
    name: "Muted Container",
    variable: "--muted",
    darkHex: "#272A30",
    lightHex: "#F0EFEA",
    description: "Secondary button fills, disabled controls, pills",
    cssClass: "bg-muted text-foreground border border-border",
  },
  {
    name: "Accent / Primary (Amber)",
    variable: "--accent",
    darkHex: "#F2A619",
    lightHex: "#B45F06",
    description: "Industrial amber CTAs, active crosshairs, highlights",
    cssClass: "bg-accent text-accent-foreground",
  },
  {
    name: "Success",
    variable: "--success",
    darkHex: "#34D399",
    lightHex: "#0F766E",
    description: "Nominal telemetry, defect-free passes, engine online",
    cssClass: "bg-success text-success-foreground",
  },
  {
    name: "Alert / Destructive",
    variable: "--alert",
    darkHex: "#FB7185",
    lightHex: "#BE123C",
    description: "Surface defect localized, anomaly flags, critical warnings",
    cssClass: "bg-alert text-alert-foreground",
  },
  {
    name: "Focus Ring",
    variable: "--ring",
    darkHex: "#F2A619",
    lightHex: "#B45F06",
    description: "Accessible keyboard focus reticle",
    cssClass: "bg-ring text-accent-foreground",
  },
];

export default function DesignSystemDevPage() {
  const { theme, resolvedTheme } = useTheme();
  const shouldReduceMotion = useReducedMotion();
  const [mounted, setMounted] = React.useState(false);

  React.useEffect(() => {
    setMounted(true);
  }, []);

  const isDark = mounted ? resolvedTheme === "dark" : true;

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8 space-y-12">
      {/* Workbench Header */}
      <div className="border-b border-border pb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 font-mono text-xs text-accent uppercase tracking-wider mb-1">
            <Terminal className="h-3.5 w-3.5" />
            <span>Verification Workbench // Non-production route</span>
          </div>
          <h1 className="font-heading text-3xl font-extrabold text-foreground">
            DefectLens Design System Spec
          </h1>
          <p className="text-sm text-muted-foreground mt-1 max-w-2xl">
            Live token verification, typography hierarchy, Motion configuration, and
            accessible component primitives in both Dark and Light themes.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="font-mono text-xs text-muted-foreground flex items-center gap-2 rounded border border-border bg-secondary/40 px-3 py-1.5">
            <span>ACTIVE THEME:</span>
            <span className="font-bold text-accent uppercase">{mounted ? resolvedTheme : "..."}</span>
          </div>
          <ThemeToggle />
        </div>
      </div>

      {/* Reduced Motion Status */}
      <Card className="border-border bg-surface">
        <CardHeader className="pb-3">
          <div className="flex items-center justify-between">
            <CardTitle className="font-heading text-base font-bold flex items-center gap-2">
              <Activity className="h-4 w-4 text-accent" />
              Motion & Accessibility Gating Policy
            </CardTitle>
            <Badge variant={shouldReduceMotion ? "destructive" : "outline"} className="font-mono text-[10px]">
              {shouldReduceMotion ? "REDUCED MOTION: ON" : "STANDARD MOTION: ENABLED"}
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="font-mono text-xs space-y-2 text-muted-foreground">
          <p>
            • System Reduced-Motion Preference: <span className="text-foreground font-semibold">{shouldReduceMotion ? "Active (Fades Only)" : "Inactive (Full Micro-interactions)"}</span>
          </p>
          <p>
            • Motion conventions: 150–250ms for micro-interactions (ease-out), 300–400ms for section transitions.
          </p>
          <p>
            • All translations, rotations, scale transforms, and parallax are disabled when reduced-motion is requested.
          </p>
        </CardContent>
      </Card>

      {/* 1. Color Tokens Swatches */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
            <Layers className="h-5 w-5 text-accent" />
            1. Color Tokens & Theme Swatches
          </h2>
          <span className="font-mono text-xs text-muted-foreground">
            Current mode: {isDark ? "DARK (#1B1C1E)" : "LIGHT (#FAFAF8)"}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {tokens.map((token) => (
            <Card key={token.name} className="border-border bg-surface overflow-hidden">
              <div className={`h-20 w-full ${token.cssClass} flex items-center justify-center p-2 font-mono text-xs font-bold transition-colors`}>
                <span className="rounded px-2 py-0.5 bg-background/80 text-foreground backdrop-blur-xs text-[10px]">
                  {isDark ? token.darkHex : token.lightHex}
                </span>
              </div>
              <CardContent className="p-4 space-y-1.5 font-mono text-xs">
                <div className="flex items-center justify-between font-heading font-semibold text-foreground text-sm">
                  <span>{token.name}</span>
                </div>
                <div className="text-[11px] text-accent font-mono">
                  {token.variable}
                </div>
                <div className="text-[10px] text-muted-foreground pt-1">
                  Dark: <span className="text-foreground">{token.darkHex}</span> | Light: <span className="text-foreground">{token.lightHex}</span>
                </div>
                <p className="text-[11px] text-muted-foreground font-sans line-clamp-2 pt-1">
                  {token.description}
                </p>
              </CardContent>
            </Card>
          ))}
        </div>
      </section>

      {/* 2. Typography Scale */}
      <section className="space-y-4">
        <h2 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-accent" />
          2. Typography Scale & Font Roles
        </h2>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Space Grotesk Headings */}
          <Card className="border-border bg-surface">
            <CardHeader className="pb-3 border-b border-border/60">
              <CardTitle className="font-heading text-sm font-bold uppercase tracking-wider text-accent">
                Space Grotesk (Headings)
              </CardTitle>
              <CardDescription className="text-xs">
                Engineered technical display headings
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-4 space-y-4 font-heading">
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">H1 Display — 36px</span>
                <div className="text-3xl font-extrabold text-foreground tracking-tight">
                  Defect Detection
                </div>
              </div>
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">H2 Section — 24px</span>
                <div className="text-2xl font-bold text-foreground tracking-tight">
                  Optical Surface Matrix
                </div>
              </div>
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">H3 Component — 20px</span>
                <div className="text-xl font-semibold text-foreground tracking-tight">
                  Feature Pyramid Fusion
                </div>
              </div>
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">H4 Subtitle — 16px</span>
                <div className="text-base font-semibold text-foreground">
                  Real-Time Latency Telemetry
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Inter Body */}
          <Card className="border-border bg-surface">
            <CardHeader className="pb-3 border-b border-border/60">
              <CardTitle className="font-sans text-sm font-bold uppercase tracking-wider text-accent">
                Inter (Body & UI Copy)
              </CardTitle>
              <CardDescription className="text-xs">
                Clean, neutral UI readability
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-4 space-y-4 font-sans text-foreground">
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">Base Body — 16px</span>
                <p className="text-base leading-relaxed text-foreground/90">
                  DefectLens leverages high-throughput deep neural networks coupled with an SVM linear classifier to segment structural anomalies.
                </p>
              </div>
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">Small Body — 14px</span>
                <p className="text-sm leading-relaxed text-muted-foreground">
                  The session-based authentication flow issues signed HTTP-only cookies while programmatic requests utilize Bearer token authorization.
                </p>
              </div>
              <div>
                <span className="font-mono text-[10px] text-muted-foreground uppercase">Micro UI — 12px</span>
                <p className="text-xs text-muted-foreground">
                  System operational • Database pool healthy • 5 workers standing by
                </p>
              </div>
            </CardContent>
          </Card>

          {/* JetBrains Mono Data & Telemetry */}
          <Card className="border-border bg-surface">
            <CardHeader className="pb-3 border-b border-border/60">
              <CardTitle className="font-mono text-sm font-bold uppercase tracking-wider text-accent">
                JetBrains Mono (Telemetry)
              </CardTitle>
              <CardDescription className="text-xs">
                Numerical data, bounding boxes, scores, and hashes
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-4 space-y-3 font-mono text-xs">
              <div className="rounded border border-border bg-secondary/40 p-2.5 space-y-1">
                <div className="text-[10px] uppercase text-muted-foreground">CONFIDENCE SCORE</div>
                <div className="text-lg font-bold text-accent">98.42% ±0.14</div>
              </div>
              <div className="rounded border border-border bg-secondary/40 p-2.5 space-y-1">
                <div className="text-[10px] uppercase text-muted-foreground">BOUNDING BOX COORDINATES</div>
                <div className="text-xs text-foreground font-semibold">[142, 88, 310, 290]</div>
              </div>
              <div className="rounded border border-border bg-secondary/40 p-2.5 space-y-1">
                <div className="text-[10px] uppercase text-muted-foreground">INFERENCE LATENCY</div>
                <div className="text-xs text-success font-semibold">41.8ms (TTA x5 Views)</div>
              </div>
              <div className="rounded border border-border bg-secondary/40 p-2.5 space-y-1">
                <div className="text-[10px] uppercase text-muted-foreground">API KEY HASH</div>
                <div className="text-[11px] text-muted-foreground truncate">
                  dlk_live_9f81a7c3b2e5...
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      </section>

      {/* 3. shadcn Component Primitives */}
      <section className="space-y-4">
        <h2 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
          <Sliders className="h-5 w-5 text-accent" />
          3. Component Primitives (Buttons, Inputs, Badges, Tabs)
        </h2>

        {/* Buttons & Badges */}
        <Card className="border-border bg-surface">
          <CardHeader className="pb-3 border-b border-border/60">
            <CardTitle className="font-heading text-base font-bold">
              Button Variants & Status Badges
            </CardTitle>
            <CardDescription className="text-xs">
              Configured with DefectLens industrial amber primary CTA and precision edges
            </CardDescription>
          </CardHeader>
          <CardContent className="pt-4 space-y-6">
            <div className="space-y-2">
              <div className="font-mono text-xs uppercase text-muted-foreground">Variants</div>
              <div className="flex flex-wrap items-center gap-3">
                <Button className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider">
                  Primary Amber
                </Button>
                <Button variant="secondary" className="font-mono text-xs uppercase tracking-wider">
                  Secondary
                </Button>
                <Button variant="outline" className="font-mono text-xs uppercase tracking-wider">
                  Outline
                </Button>
                <Button variant="ghost" className="font-mono text-xs uppercase tracking-wider">
                  Ghost
                </Button>
                <Button variant="destructive" className="font-mono text-xs uppercase tracking-wider">
                  Destructive
                </Button>
                <Button className="bg-accent text-accent-foreground font-mono text-xs uppercase tracking-wider" disabled>
                  Disabled
                </Button>
              </div>
            </div>

            <div className="space-y-2">
              <div className="font-mono text-xs uppercase text-muted-foreground">Sizes</div>
              <div className="flex flex-wrap items-center gap-3">
                <Button size="xs" className="bg-accent text-accent-foreground font-mono text-[10px] uppercase">
                  Size XS
                </Button>
                <Button size="sm" className="bg-accent text-accent-foreground font-mono text-xs uppercase">
                  Size SM
                </Button>
                <Button size="default" className="bg-accent text-accent-foreground font-mono text-xs uppercase">
                  Size Default
                </Button>
                <Button size="lg" className="bg-accent text-accent-foreground font-mono text-xs uppercase">
                  Size LG
                </Button>
                <Button size="icon" variant="outline" aria-label="Crosshair target">
                  <Crosshair className="h-4 w-4 text-accent" />
                </Button>
              </div>
            </div>

            <div className="space-y-2">
              <div className="font-mono text-xs uppercase text-muted-foreground">Status Badges</div>
              <div className="flex flex-wrap items-center gap-2">
                <Badge className="bg-accent text-accent-foreground font-mono text-[10px]">
                  DEFECT DETECTED
                </Badge>
                <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                  INSPECTOR READY
                </Badge>
                <Badge variant="secondary" className="font-mono text-[10px]">
                  STAGE-3 SVM
                </Badge>
                <Badge className="bg-success text-success-foreground font-mono text-[10px]">
                  NOMINAL (0.01% ERR)
                </Badge>
                <Badge className="bg-alert text-alert-foreground font-mono text-[10px]">
                  CRITICAL DEFECT
                </Badge>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Inputs & Form Elements */}
        <Card className="border-border bg-surface">
          <CardHeader className="pb-3 border-b border-border/60">
            <CardTitle className="font-heading text-base font-bold">
              Form & Telemetry Input Fields
            </CardTitle>
            <CardDescription className="text-xs">
              Hairline 1px border styling with amber focus reticle
            </CardDescription>
          </CardHeader>
          <CardContent className="pt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            <div className="space-y-1.5">
              <label className="font-mono text-xs text-muted-foreground uppercase">
                Standard Input
              </label>
              <Input placeholder="Enter batch identifier..." />
            </div>

            <div className="space-y-1.5">
              <label className="font-mono text-xs text-muted-foreground uppercase">
                Input With Icon
              </label>
              <div className="relative">
                <Search className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input placeholder="Filter defect tags..." className="pl-9" />
              </div>
            </div>

            <div className="space-y-1.5">
              <label className="font-mono text-xs text-muted-foreground uppercase">
                Disabled Field
              </label>
              <Input value="SYSTEM_READ_ONLY_VAL" disabled className="font-mono text-xs" />
            </div>
          </CardContent>
        </Card>

        {/* Tabs Primitive */}
        <Card className="border-border bg-surface">
          <CardHeader className="pb-3 border-b border-border/60">
            <CardTitle className="font-heading text-base font-bold">
              Tab Navigation Primitive
            </CardTitle>
            <CardDescription className="text-xs">
              Inspection subsystem switching (Optical, Heatmap, Telemetry)
            </CardDescription>
          </CardHeader>
          <CardContent className="pt-4">
            <Tabs defaultValue="optical" className="w-full">
              <TabsList className="bg-secondary/60 border border-border p-1 w-full max-w-full flex-wrap sm:flex-nowrap h-auto gap-1">
                <TabsTrigger value="optical" className="font-mono text-[11px] sm:text-xs uppercase flex-1">
                  Optical Matrix
                </TabsTrigger>
                <TabsTrigger value="fusion" className="font-mono text-[11px] sm:text-xs uppercase flex-1">
                  Pyramid Fusion
                </TabsTrigger>
                <TabsTrigger value="telemetry" className="font-mono text-[11px] sm:text-xs uppercase flex-1">
                  Telemetry Ledger
                </TabsTrigger>
              </TabsList>
              <TabsContent value="optical" className="pt-4 text-xs font-mono text-muted-foreground">
                <div className="rounded border border-border bg-secondary/30 p-4">
                  Optical Matrix View: Raw 1024x1024 camera stream with active crosshair reticle overlay.
                </div>
              </TabsContent>
              <TabsContent value="fusion" className="pt-4 text-xs font-mono text-muted-foreground">
                <div className="rounded border border-border bg-secondary/30 p-4">
                  Pyramid Fusion View: 4-level feature representation extracted via pre-trained vision backbone.
                </div>
              </TabsContent>
              <TabsContent value="telemetry" className="pt-4 text-xs font-mono text-muted-foreground">
                <div className="rounded border border-border bg-secondary/30 p-4">
                  Telemetry Ledger View: Real-time execution logs, credit debits, and inference latency benchmarks.
                </div>
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>
      </section>
    </div>
  );
}
