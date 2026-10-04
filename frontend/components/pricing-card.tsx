"use client";

import * as React from "react";
import Link from "next/link";
import { Check, ArrowRight, RefreshCw, ShoppingCart } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { CreditPackage } from "@/lib/api";

export interface PricingCardProps {
  pkg: CreditPackage;
  features: string[];
  isPopular?: boolean;
  onBuy?: (pkg: CreditPackage) => void;
  isBuying?: boolean;
  disabled?: boolean;
  buttonLabel?: string;
  href?: string;
}

export function PricingCard({
  pkg,
  features,
  isPopular = false,
  onBuy,
  isBuying = false,
  disabled = false,
  buttonLabel = "Buy Package",
  href,
}: PricingCardProps) {
  return (
    <Card
      className={`border-border bg-surface flex flex-col justify-between relative shadow-xs transition-all hover:border-accent/40 ${
        isPopular ? "border-accent ring-1 ring-accent" : ""
      }`}
    >
      {isPopular && (
        <div className="absolute -top-3 left-1/2 -translate-x-1/2">
          <span className="rounded bg-accent px-3 py-0.5 font-mono text-[10px] font-bold text-accent-foreground uppercase tracking-wider">
            RECOMMENDED
          </span>
        </div>
      )}

      <CardHeader className="pt-6">
        <div className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
          {pkg.name}
        </div>
        <div className="flex items-baseline gap-2 mt-2">
          <span className="font-heading text-4xl font-extrabold text-foreground">
            {pkg.price_display}
          </span>
          <span className="font-mono text-xs text-muted-foreground">/ package</span>
        </div>
        <div className="mt-1 font-mono text-sm text-accent font-semibold">
          {pkg.credit_amount.toLocaleString()} Inferences
        </div>
        <CardDescription className="text-xs text-muted-foreground mt-2">
          {pkg.description}
        </CardDescription>
      </CardHeader>

      <CardContent className="space-y-3 pt-2">
        <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground border-b border-border pb-2">
          Includes
        </div>
        <ul className="space-y-2 text-xs text-foreground/80">
          {features.map((feat, idx) => (
            <li key={idx} className="flex items-center gap-2">
              <Check className="h-3.5 w-3.5 text-accent shrink-0" />
              <span>{feat}</span>
            </li>
          ))}
        </ul>
      </CardContent>

      <CardFooter className="pt-4 border-t border-border">
        {href ? (
          <Link href={href} className="w-full">
            <Button
              className={`w-full font-mono text-xs uppercase tracking-wider gap-1.5 ${
                isPopular
                  ? "bg-accent text-accent-foreground hover:bg-accent/90"
                  : "border-border"
              }`}
              variant={isPopular ? "default" : "outline"}
            >
              {buttonLabel}
              <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </Link>
        ) : (
          <Button
            onClick={() => onBuy && onBuy(pkg)}
            disabled={disabled || isBuying}
            className={`w-full font-mono text-xs uppercase tracking-wider gap-1.5 ${
              isPopular
                ? "bg-accent text-accent-foreground hover:bg-accent/90"
                : "border-border"
            }`}
            variant={isPopular ? "default" : "outline"}
          >
            {isBuying ? (
              <>
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                Connecting Stripe...
              </>
            ) : (
              <>
                <ShoppingCart className="h-3.5 w-3.5" />
                {buttonLabel}
              </>
            )}
          </Button>
        )}
      </CardFooter>
    </Card>
  );
}
