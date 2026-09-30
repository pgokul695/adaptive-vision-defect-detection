import Link from "next/link";
import { Crosshair, ShieldCheck, Activity, Terminal } from "lucide-react";

export function Footer() {
  return (
    <footer className="w-full border-t border-border bg-surface/50 text-foreground transition-colors mt-auto">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-8 md:grid-cols-4">
          {/* Brand info */}
          <div className="space-y-3 md:col-span-2">
            <div className="flex items-center gap-2">
              <div className="flex h-7 w-7 items-center justify-center rounded border border-accent/40 bg-accent/10 text-accent">
                <Crosshair className="h-3.5 w-3.5" />
              </div>
              <span className="font-heading text-sm font-bold tracking-tight">
                Defect<span className="text-accent">Lens</span>
              </span>
              <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground uppercase">
                Industrial Vision
              </span>
            </div>
            <p className="text-xs text-muted-foreground max-w-sm leading-relaxed">
              Real-time adaptive vision defect detection, surface anomaly
              segmentation, and automated classification for high-throughput
              manufacturing lines.
            </p>
            {/* System Status Ping */}
            <div className="inline-flex items-center gap-2 rounded-full border border-border bg-secondary/60 px-2.5 py-1 font-mono text-[11px] text-muted-foreground">
              <span className="relative flex h-2 w-2">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-success opacity-75" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-success" />
              </span>
              <span>ENGINE: ONLINE</span>
              <span className="text-border">|</span>
              <span className="text-[10px]">INSPECTION PIPELINE READY</span>
            </div>
          </div>

          {/* Quick links */}
          <div className="space-y-2">
            <div className="font-mono text-xs uppercase tracking-wider text-muted-foreground font-semibold">
              Inspection
            </div>
            <ul className="space-y-1.5 text-xs text-muted-foreground">
              <li>
                <Link href="/inspect" className="hover:text-accent transition-colors">
                  Live Inspector
                </Link>
              </li>
              <li>
                <Link href="/history" className="hover:text-accent transition-colors">
                  Defect History & Logs
                </Link>
              </li>
              <li>
                <Link href="/pricing" className="hover:text-accent transition-colors">
                  Inference Credits & Pricing
                </Link>
              </li>
              <li>
                <Link href="/admin" className="hover:text-accent transition-colors">
                  Admin Analytics
                </Link>
              </li>
            </ul>
          </div>

          {/* Developer / Telemetry */}
          <div className="space-y-2">
            <div className="font-mono text-xs uppercase tracking-wider text-muted-foreground font-semibold">
              Platform & API
            </div>
            <ul className="space-y-1.5 text-xs text-muted-foreground font-mono">
              <li>
                <Link href="/account/api-keys" className="hover:text-accent transition-colors">
                  API Key Management
                </Link>
              </li>
              <li>
                <Link href="/account/usage" className="hover:text-accent transition-colors">
                  Ledger & Metering
                </Link>
              </li>
              <li>
                <Link href="/account/billing" className="hover:text-accent transition-colors">
                  Credit Balances
                </Link>
              </li>
              <li>
                <Link href="/dev/design-system" className="hover:text-accent transition-colors text-accent/90">
                  /dev/design-system ↗
                </Link>
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-8 border-t border-border pt-4 flex flex-col sm:flex-row items-center justify-between gap-3 text-[11px] text-muted-foreground font-mono">
          <div>
            © {new Date().getFullYear()} DefectLens Architecture. High-precision defect telemetry.
          </div>
          <div className="flex items-center gap-4">
            <span>REST API v1</span>
            <span>•</span>
            <span>SVM-Fusion Core</span>
            <span>•</span>
            <span>5-View TTA</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
