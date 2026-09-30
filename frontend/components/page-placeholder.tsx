import Link from "next/link";
import { ArrowLeft, Terminal, Cpu, Layers } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";

interface PagePlaceholderProps {
  title: string;
  subtitle: string;
  route: string;
  badge?: string;
  description?: string;
  telemetry?: { label: string; value: string }[];
  actionLabel?: string;
  actionHref?: string;
}

export function PagePlaceholder({
  title,
  subtitle,
  route,
  badge = "SKELETON READY",
  description,
  telemetry = [],
  actionLabel = "Return Home",
  actionHref = "/",
}: PagePlaceholderProps) {
  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-8 sm:px-6 lg:px-8">
      {/* Breadcrumb / Route header */}
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-border pb-4">
        <div className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
          <Terminal className="h-3.5 w-3.5 text-accent" />
          <span className="text-foreground">{route}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded bg-accent/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-accent border border-accent/30">
            {badge}
          </span>
          <span className="rounded bg-secondary px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
            PROMPT 2 WIRE-UP
          </span>
        </div>
      </div>

      {/* Main card */}
      <Card className="border-border bg-surface shadow-sm">
        <CardHeader className="space-y-2 border-b border-border/60 pb-6">
          <div className="flex items-center gap-2 text-xs font-mono text-accent">
            <Cpu className="h-4 w-4" />
            <span>DEFECTLENS SUBSYSTEM</span>
          </div>
          <CardTitle className="font-heading text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
            {title}
          </CardTitle>
          <CardDescription className="text-sm sm:text-base text-muted-foreground max-w-2xl">
            {subtitle}
          </CardDescription>
        </CardHeader>

        <CardContent className="pt-6 space-y-6">
          {description && (
            <p className="text-sm text-foreground/80 leading-relaxed max-w-3xl">
              {description}
            </p>
          )}

          {/* Telemetry info grid */}
          {telemetry.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-2">
              {telemetry.map((item, idx) => (
                <div
                  key={idx}
                  className="rounded-md border border-border bg-secondary/30 p-3 font-mono"
                >
                  <div className="text-[10px] uppercase text-muted-foreground tracking-wider">
                    {item.label}
                  </div>
                  <div className="text-sm font-semibold text-foreground mt-0.5">
                    {item.value}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Status notification */}
          <div className="rounded-md border border-border/80 bg-secondary/40 p-4 flex items-start gap-3">
            <Layers className="h-5 w-5 text-accent shrink-0 mt-0.5" />
            <div className="text-xs space-y-1">
              <div className="font-semibold text-foreground font-heading">
                Route Structure Initialized
              </div>
              <div className="text-muted-foreground leading-relaxed">
                Design system tokens, typography, navigation, and viewport layouts are fully
                scaffolded. Live data bindings, forms, and ML pipeline hooks will be connected in subsequent prompts.
              </div>
            </div>
          </div>

          {/* Action button */}
          <div className="pt-2 flex items-center gap-3">
            <Link href={actionHref}>
              <Button variant="outline" size="sm" className="font-mono text-xs gap-1.5">
                <ArrowLeft className="h-3.5 w-3.5" />
                {actionLabel}
              </Button>
            </Link>
            <Link href="/dev/design-system">
              <Button variant="ghost" size="sm" className="font-mono text-xs text-accent">
                View Design Tokens →
              </Button>
            </Link>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
