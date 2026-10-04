"use client";

import * as React from "react";
import { useRouter, usePathname } from "next/navigation";
import { Crosshair, ShieldAlert, ArrowLeft } from "lucide-react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { useAuth } from "@/context/auth-context";

export default function AdminProtectedLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const { isAuthenticated, isAdmin, isLoading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  React.useEffect(() => {
    if (!isLoading) {
      if (!isAuthenticated) {
        router.replace(`/login?next=${encodeURIComponent(pathname)}`);
      } else if (!isAdmin) {
        router.replace("/inspect");
      }
    }
  }, [isLoading, isAuthenticated, isAdmin, router, pathname]);

  if (isLoading || !isAuthenticated || !isAdmin) {
    return (
      <div className="flex-1 w-full flex flex-col items-center justify-center p-8 space-y-4">
        <div className="relative flex h-12 w-12 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
          <Crosshair className="h-6 w-6 animate-spin text-accent" />
        </div>
        <div className="text-center font-mono text-xs space-y-1">
          <div className="text-foreground font-semibold uppercase tracking-wider">
            Verifying Administrator Privileges
          </div>
          <div className="text-muted-foreground text-[11px]">
            Checking role-based authorization tokens...
          </div>
        </div>
      </div>
    );
  }

  return <>{children}</>;
}
