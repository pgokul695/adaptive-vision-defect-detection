"use client";

import * as React from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  CheckCircle2,
  XCircle,
  Loader2,
  ArrowRight,
  MailCheck,
  RefreshCw,
  Crosshair,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { verifyEmail, resendVerification } from "@/lib/api";

type VerifyState = "verifying" | "success" | "error" | "missing_token";

function VerifyContent() {
  const searchParams = useSearchParams();
  const token = searchParams.get("token");

  const [state, setState] = React.useState<VerifyState>(
    token ? "verifying" : "missing_token"
  );
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);

  // Resend state
  const [resendEmail, setResendEmail] = React.useState("");
  const [isResending, setIsResending] = React.useState(false);
  const [resendMessage, setResendMessage] = React.useState<string | null>(null);

  const executedRef = React.useRef(false);

  React.useEffect(() => {
    if (!token) {
      setState("missing_token");
      return;
    }

    if (executedRef.current) return;
    executedRef.current = true;

    const executeVerification = async () => {
      setState("verifying");
      setErrorMessage(null);
      try {
        await verifyEmail({ token });
        setState("success");
      } catch (err: any) {
        setErrorMessage(
          err.message || "Invalid, expired, or already redeemed verification token."
        );
        setState("error");
      }
    };

    executeVerification();
  }, [token]);

  const handleResend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resendEmail.trim()) return;

    setIsResending(true);
    setResendMessage(null);
    try {
      const res = await resendVerification({ email: resendEmail.trim() });
      setResendMessage(res.message || "A new verification email has been sent.");
    } catch (err: any) {
      setResendMessage(err.message || "Unable to resend verification email.");
    } finally {
      setIsResending(false);
    }
  };

  return (
    <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
      <Card className="w-full max-w-md border-border bg-surface shadow-sm">
        {state === "verifying" && (
          <>
            <CardHeader className="space-y-2 text-center pb-6">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-accent/40 bg-accent/10 text-accent mb-2">
                <Loader2 className="h-6 w-6 animate-spin" />
              </div>
              <CardTitle className="font-heading text-2xl font-bold tracking-tight">
                Verifying Email Address
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Authenticating one-time cryptographic confirmation token with backend...
              </CardDescription>
            </CardHeader>
            <CardContent className="text-center font-mono text-xs text-muted-foreground pb-6">
              Please wait while your session credentials are provisioned.
            </CardContent>
          </>
        )}

        {state === "success" && (
          <>
            <CardHeader className="space-y-2 text-center pb-6">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-success/40 bg-success/10 text-success mb-2">
                <CheckCircle2 className="h-6 w-6" />
              </div>
              <CardTitle className="font-heading text-2xl font-bold tracking-tight text-foreground">
                Email Address Verified
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Your account is active. 100 complimentary inspection credits have been credited to your ledger.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="rounded border border-success/30 bg-success/10 p-3 font-mono text-xs text-success space-y-1">
                <div className="font-semibold uppercase">CREDENTIALS ACTIVATED</div>
                <div className="text-[11px] text-foreground/80">
                  You can now authenticate and launch the DefectLens live inspection station.
                </div>
              </div>
            </CardContent>
            <CardFooter className="pt-2">
              <Link href="/login" className="w-full">
                <Button className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 h-10">
                  Proceed to Sign In
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </Link>
            </CardFooter>
          </>
        )}

        {state === "error" && (
          <>
            <CardHeader className="space-y-2 text-center pb-6">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-destructive/40 bg-destructive/10 text-destructive mb-2">
                <XCircle className="h-6 w-6" />
              </div>
              <CardTitle className="font-heading text-2xl font-bold tracking-tight text-foreground">
                Verification Failed
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                {errorMessage || "The confirmation token is invalid, expired, or has already been used."}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <form onSubmit={handleResend} className="space-y-2 border-t border-border pt-3">
                <label className="font-mono text-xs text-muted-foreground uppercase">
                  Request New Verification Link
                </label>
                <div className="flex gap-2">
                  <input
                    type="email"
                    placeholder="Enter your email..."
                    value={resendEmail}
                    onChange={(e) => setResendEmail(e.target.value)}
                    className="flex-1 rounded-md border border-border bg-background px-3 py-1.5 text-xs font-sans text-foreground"
                    required
                  />
                  <Button
                    type="submit"
                    size="sm"
                    variant="outline"
                    className="font-mono text-xs"
                    disabled={isResending}
                  >
                    {isResending ? "Sending..." : "Resend"}
                  </Button>
                </div>
                {resendMessage && (
                  <p className="font-mono text-[11px] text-accent pt-1">{resendMessage}</p>
                )}
              </form>
            </CardContent>
            <CardFooter className="flex flex-col gap-2 pt-2">
              <Link href="/login" className="w-full">
                <Button variant="outline" className="w-full font-mono text-xs uppercase tracking-wider">
                  Back to Sign In
                </Button>
              </Link>
            </CardFooter>
          </>
        )}

        {state === "missing_token" && (
          <>
            <CardHeader className="space-y-2 text-center pb-6">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent mb-2">
                <MailCheck className="h-6 w-6" />
              </div>
              <CardTitle className="font-heading text-2xl font-bold tracking-tight">
                Email Verification
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                No verification token was detected in the URL query parameters.
              </CardDescription>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground font-sans space-y-2">
              <p>
                Please verify that you opened the full link provided in the confirmation email dispatched by DefectLens.
              </p>
            </CardContent>
            <CardFooter className="pt-2">
              <Link href="/login" className="w-full">
                <Button variant="outline" className="w-full font-mono text-xs uppercase tracking-wider">
                  Return to Sign In
                </Button>
              </Link>
            </CardFooter>
          </>
        )}
      </Card>
    </div>
  );
}

export default function VerifyPage() {
  return (
    <React.Suspense
      fallback={
        <div className="flex-1 w-full flex items-center justify-center p-8">
          <Loader2 className="h-6 w-6 animate-spin text-accent" />
        </div>
      }
    >
      <VerifyContent />
    </React.Suspense>
  );
}
