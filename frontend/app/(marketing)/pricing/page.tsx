import Link from "next/link";
import { Check, Zap, Shield, ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

const tiers = [
  {
    id: "tier_starter",
    name: "Starter Tier",
    credits: "100 Credits",
    price: "$5",
    description: "Ideal for spot verification and small inspection batches.",
    features: [
      "100 defect inspection inferences",
      "Stage 2 Localization & BBox",
      "Stage 3 SVM classification",
      "API & Web Dashboard access",
    ],
    popular: false,
  },
  {
    id: "tier_standard",
    name: "Standard Tier",
    credits: "500 Credits",
    price: "$20",
    description: "Designed for continuous pilot lines and quality lab stations.",
    features: [
      "500 defect inspection inferences",
      "Stage 2 & Stage 3 full pipeline",
      "5-View Test-Time Augmentation",
      "Full explainability telemetry",
      "Priority inference queue",
    ],
    popular: true,
  },
  {
    id: "tier_bulk",
    name: "Bulk Industrial",
    credits: "2,000 Credits",
    price: "$70",
    description: "Volume package for automated factory line deployments.",
    features: [
      "2,000 defect inspection inferences",
      "Sub-45ms dedicated pipeline",
      "Continuous API streaming keys",
      "Full telemetry ledger exports",
      "Stripe automated credit refills",
    ],
    popular: false,
  },
];

export default function PricingPage() {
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
          or dashboard run is metered directly via our Postgres transaction ledger.
        </p>
      </div>

      {/* Pricing Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-5xl mx-auto">
        {tiers.map((tier) => (
          <Card
            key={tier.id}
            className={`border-border bg-surface flex flex-col justify-between relative ${
              tier.popular ? "border-accent ring-1 ring-accent" : ""
            }`}
          >
            {tier.popular && (
              <div className="absolute -top-3 left-1/2 -translate-x-1/2">
                <span className="rounded bg-accent px-3 py-0.5 font-mono text-[10px] font-bold text-accent-foreground uppercase tracking-wider">
                  RECOMMENDED
                </span>
              </div>
            )}
            <CardHeader className="pt-6">
              <div className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
                {tier.name}
              </div>
              <div className="flex items-baseline gap-2 mt-2">
                <span className="font-heading text-4xl font-extrabold text-foreground">
                  {tier.price}
                </span>
                <span className="font-mono text-xs text-muted-foreground">/ one-time</span>
              </div>
              <div className="mt-1 font-mono text-sm text-accent font-semibold">
                {tier.credits}
              </div>
              <CardDescription className="text-xs text-muted-foreground mt-2">
                {tier.description}
              </CardDescription>
            </CardHeader>

            <CardContent className="space-y-3 pt-2">
              <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground border-b border-border pb-2">
                Includes
              </div>
              <ul className="space-y-2 text-xs text-foreground/80">
                {tier.features.map((feat, idx) => (
                  <li key={idx} className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-accent shrink-0" />
                    <span>{feat}</span>
                  </li>
                ))}
              </ul>
            </CardContent>

            <CardFooter className="pt-4 border-t border-border">
              <Button
                className={`w-full font-mono text-xs uppercase tracking-wider ${
                  tier.popular
                    ? "bg-accent text-accent-foreground hover:bg-accent/90"
                    : "variant-outline"
                }`}
                variant={tier.popular ? "default" : "outline"}
                disabled
              >
                Purchase Credits (Wire-up Next)
              </Button>
            </CardFooter>
          </Card>
        ))}
      </div>

      <div className="mt-12 text-center text-xs font-mono text-muted-foreground">
        Stripe Checkout webhook integration scaffolded on backend • Real purchase flow connects in later prompt
      </div>
    </div>
  );
}
