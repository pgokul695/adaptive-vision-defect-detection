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
            Authenticating Admin Privileges
          </div>
          <div className="text-muted-foreground text-[11px]">
            Verifying role-based access control tokens...
          </div>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return null;
  }

  if (!isAdmin) {
    return (
      <div className="flex-1 w-full max-w-2xl mx-auto px-4 py-16 flex items-center justify-center">
        <Card className="border-destructive/40 bg-surface shadow-sm">
          <CardHeader className="text-center space-y-2">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-destructive/15 text-destructive border border-destructive/30">
              <ShieldAlert className="h-6 w-6" />
            </div>
            <CardTitle className="font-heading text-xl font-bold text-foreground">
              Privileged Access Restricted
            </CardTitle>
            <CardDescription className="text-xs text-muted-foreground">
              Your account does not possess administrator role permissions to view the system telemetry console.
            </CardDescription>
          </CardHeader>
          <CardContent className="pt-2 flex justify-center">
            <Link href="/inspect">
              <Button variant="outline" size="sm" className="font-mono text-xs gap-1.5">
                <ArrowLeft className="h-3.5 w-3.5" />
                Return to Inspection Station
              </Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    );
  }

  return <>{children}</>;
}
