"use client";

import * as React from "react";
import { useRouter, usePathname } from "next/navigation";
import { Crosshair } from "lucide-react";
import { useAuth } from "@/context/auth-context";

export default function AppProtectedLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const { isAuthenticated, isLoading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  React.useEffect(() => {
    if (!isLoading && !isAuthenticated) {
      router.replace(`/login?next=${encodeURIComponent(pathname)}`);
    }
  }, [isLoading, isAuthenticated, router, pathname]);

  if (isLoading) {
    return (
      <div className="flex-1 w-full flex flex-col items-center justify-center p-8 space-y-4">
        <div className="relative flex h-12 w-12 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
          <Crosshair className="h-6 w-6 animate-spin text-accent" />
        </div>
        <div className="text-center font-mono text-xs space-y-1">
          <div className="text-foreground font-semibold uppercase tracking-wider">
            Verifying Operator Authentication
          </div>
          <div className="text-muted-foreground text-[11px]">
            Checking session cookie & cryptographic credentials...
          </div>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return null; // Will redirect via useEffect
  }

  return <>{children}</>;
}
