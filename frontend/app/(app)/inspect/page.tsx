import Link from "next/link";
import { Crosshair, Camera, Upload, Sliders, ShieldCheck, Cpu, Activity, Play } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function InspectPage() {
  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* Top Telemetry & Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent">
            <Crosshair className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              DefectLens Inspection Station
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                STATION-01 // READY
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              SVM-Fusion Multi-Pyramid • 5-View TTA Inference Pipeline
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <Button variant="outline" size="sm" className="font-mono text-xs gap-1.5" disabled>
            <Upload className="h-3.5 w-3.5" />
            Upload Sample
          </Button>
          <Button size="sm" className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-1.5" disabled>
            <Play className="h-3.5 w-3.5" />
            Execute Run
          </Button>
        </div>
      </div>

      {/* Main Inspection Grid Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left 2 Cols: Optical Viewport Frame */}
        <div className="lg:col-span-2 space-y-4">
          <Card className="border-border bg-surface overflow-hidden">
            <div className="border-b border-border/80 px-4 py-2.5 flex items-center justify-between bg-secondary/30 font-mono text-xs">
              <div className="flex items-center gap-2 text-muted-foreground">
                <Camera className="h-3.5 w-3.5 text-accent" />
                <span>VIEWPORT 01: OPTICAL MATRIX [1024x1024]</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-success" />
                <span className="text-[11px] text-success">SENSOR ONLINE</span>
              </div>
            </div>

            {/* Viewport Canvas Placeholder */}
            <div className="relative aspect-video w-full bg-background flex flex-col items-center justify-center border-dashed border-2 border-border/60 m-4 max-w-[calc(100%-2rem)] rounded-md">
              <div className="flex flex-col items-center text-center p-6 space-y-3">
                <div className="flex h-12 w-12 items-center justify-center rounded-full bg-secondary/80 border border-border text-accent">
                  <Crosshair className="h-6 w-6" />
                </div>
                <div className="space-y-1">
                  <div className="font-heading text-base font-semibold text-foreground">
                    Inspection Surface Viewport
                  </div>
                  <p className="font-mono text-xs text-muted-foreground max-w-sm">
                    Live inference canvas, bounding box overlays, and attention heatmaps connect here.
                  </p>
                </div>
                <div className="inline-flex items-center gap-2 rounded bg-secondary/80 px-3 py-1 font-mono text-[11px] text-muted-foreground border border-border">
                  <span>PIPELINE: POST /v1/predict</span>
                  <span>•</span>
                  <span>CREDIT COST: 1 CREDIT</span>
                </div>
              </div>

              {/* Viewport Corner Crosshairs */}
              <div className="absolute top-2 left-2 font-mono text-[9px] text-muted-foreground/60">
                [0, 0]
              </div>
              <div className="absolute top-2 right-2 font-mono text-[9px] text-muted-foreground/60">
                [1024, 0]
              </div>
              <div className="absolute bottom-2 left-2 font-mono text-[9px] text-muted-foreground/60">
                [0, 1024]
              </div>
              <div className="absolute bottom-2 right-2 font-mono text-[9px] text-muted-foreground/60">
                [1024, 1024]
              </div>
            </div>
          </Card>
        </div>

        {/* Right 1 Col: Telemetry & Classification Panel */}
        <div className="space-y-4">
          <Card className="border-border bg-surface">
            <CardHeader className="pb-3 border-b border-border/60">
              <div className="flex items-center justify-between">
                <CardTitle className="font-heading text-sm font-bold uppercase tracking-wider flex items-center gap-2">
                  <Cpu className="h-4 w-4 text-accent" />
                  Inference Telemetry
                </CardTitle>
                <Badge variant="secondary" className="font-mono text-[10px]">
                  STUB SKELETON
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-4 pt-4 font-mono text-xs">
              <div className="rounded border border-border bg-secondary/30 p-3 space-y-1.5">
                <div className="text-[10px] uppercase text-muted-foreground tracking-wider">
                  Classification Subclass
                </div>
                <div className="text-sm font-bold text-foreground">
                  AWAITING SAMPLE
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Confidence: --.-%
                </div>
              </div>

              <div className="rounded border border-border bg-secondary/30 p-3 space-y-1.5">
                <div className="text-[10px] uppercase text-muted-foreground tracking-wider">
                  Stage 2 Localization Box
                </div>
                <div className="text-xs text-foreground font-semibold">
                  [x: --, y: --, w: --, h: --]
                </div>
                <div className="text-[11px] text-muted-foreground">
                  IoU Score: ---
                </div>
              </div>

              <div className="rounded border border-border bg-secondary/30 p-3 space-y-1.5">
                <div className="text-[10px] uppercase text-muted-foreground tracking-wider">
                  TTA Ensemble Metrics
                </div>
                <div className="text-xs text-foreground">
                  5-View Average: Standby
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Latency: ~42ms expected
                </div>
              </div>

              <div className="rounded border border-accent/30 bg-accent/10 p-3 text-[11px] text-accent">
                Notice: Pipeline integration and live execution hook will be wired in future prompts.
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
