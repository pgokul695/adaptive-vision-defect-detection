"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  KeyRound,
  Mail,
  Lock,
  ArrowRight,
  ArrowLeft,
  AlertCircle,
  CheckCircle2,
  Loader2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { requestPasswordReset, resetPassword } from "@/lib/api";

function ResetPasswordContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const token = searchParams.get("token");

  // Mode 1: Request reset email
  const [email, setEmail] = React.useState("");
  const [requestSubmitted, setRequestSubmitted] = React.useState(false);
  const [requestMessage, setRequestMessage] = React.useState("");

  // Mode 2: Reset with token
  const [newPassword, setNewPassword] = React.useState("");
  const [confirmPassword, setConfirmPassword] = React.useState("");
  const [resetSuccess, setResetSuccess] = React.useState(false);

  // Common form state
  const [isSubmitting, setIsSubmitting] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);

  // Handle Request Reset Form
  const handleRequestSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setErrorMessage("Please enter your account email address.");
      return;
    }

    setIsSubmitting(true);
    try {
      const res = await requestPasswordReset({ email: trimmedEmail });
      setRequestMessage(
        res.message ||
          "If that email is registered, a password reset link has been dispatched to it."
      );
      setRequestSubmitted(true);
    } catch (err: any) {
      setErrorMessage(err.message || "Failed to submit password reset request.");
    } finally {
      setIsSubmitting(false);
    }
  };

  // Handle Set New Password Form
  const handleResetSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);

    if (newPassword.length < 8) {
      setErrorMessage("New password must be at least 8 characters long.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setErrorMessage("Passwords do not match.");
      return;
    }

    setIsSubmitting(true);
    try {
      await resetPassword({
        token: token!,
        new_password: newPassword,
      });
      setResetSuccess(true);
    } catch (err: any) {
      setErrorMessage(
        err.message || "Invalid, expired, or already redeemed reset token."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  // Mode 2: Token Present -> New Password Reset Form
  if (token) {
    if (resetSuccess) {
      return (
        <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
          <Card className="w-full max-w-md border-border bg-surface shadow-sm">
            <CardHeader className="space-y-2 text-center pb-6">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-success/40 bg-success/10 text-success mb-2">
                <CheckCircle2 className="h-6 w-6" />
              </div>
              <CardTitle className="font-heading text-2xl font-bold tracking-tight text-foreground">
                Password Successfully Reset
              </CardTitle>
              <CardDescription className="text-xs text-muted-foreground">
                Your credentials have been updated and existing sessions were revoked for security.
              </CardDescription>
            </CardHeader>
            <CardFooter className="pt-2">
              <Link href="/login" className="w-full">
                <Button className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 h-10">
                  Sign In with New Password
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </Link>
            </CardFooter>
          </Card>
        </div>
      );
    }

    return (
      <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
        <Card className="w-full max-w-md border-border bg-surface shadow-sm">
          <CardHeader className="space-y-2 text-center pb-6">
            <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent mb-2">
              <KeyRound className="h-5 w-5" />
            </div>
            <CardTitle className="font-heading text-2xl font-bold tracking-tight">
              Set New Password
            </CardTitle>
            <CardDescription className="text-xs text-muted-foreground">
              Enter your new access password for DefectLens.
            </CardDescription>
          </CardHeader>

          <form onSubmit={handleResetSubmit}>
            <CardContent className="space-y-4">
              {errorMessage && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive flex items-start gap-2">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span className="leading-relaxed">{errorMessage}</span>
                </div>
              )}

              <div className="space-y-1.5">
                <label
                  htmlFor="new-password"
                  className="font-mono text-xs text-muted-foreground uppercase"
                >
                  New Password
                </label>
                <div className="relative">
                  <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                  <Input
                    id="new-password"
                    type="password"
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    placeholder="Minimum 8 characters"
                    className="pl-9 font-sans text-sm"
                    required
                    disabled={isSubmitting}
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="confirm-new-password"
                  className="font-mono text-xs text-muted-foreground uppercase"
                >
                  Confirm New Password
                </label>
                <div className="relative">
                  <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                  <Input
                    id="confirm-new-password"
                    type="password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="Repeat new password"
                    className="pl-9 font-sans text-sm"
                    required
                    disabled={isSubmitting}
                  />
                </div>
              </div>
            </CardContent>

            <CardFooter className="flex flex-col gap-3 pt-2">
              <Button
                type="submit"
                className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 h-10"
                disabled={isSubmitting}
              >
                {isSubmitting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Updating Password...
                  </>
                ) : (
                  <>
                    Update Password
                    <ArrowRight className="h-3.5 w-3.5" />
                  </>
                )}
              </Button>
            </CardFooter>
          </form>
        </Card>
      </div>
    );
  }

  // Mode 1: No Token -> Request Reset Email Form
  return (
    <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
      <Card className="w-full max-w-md border-border bg-surface shadow-sm">
        <CardHeader className="space-y-2 text-center pb-6">
          <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent mb-2">
            <KeyRound className="h-5 w-5" />
          </div>
          <CardTitle className="font-heading text-2xl font-bold tracking-tight">
            Reset Password
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground">
            Enter your account email to receive a cryptographically signed reset token.
          </CardDescription>
        </CardHeader>

        {requestSubmitted ? (
          <>
            <CardContent className="space-y-4">
              <div className="rounded border border-border/80 bg-secondary/40 p-4 text-xs font-mono text-muted-foreground space-y-2">
                <div className="text-foreground font-semibold flex items-center gap-1.5">
                  <CheckCircle2 className="h-4 w-4 text-success" />
                  REQUEST DISPATCHED
                </div>
                <p className="leading-relaxed text-[11px]">{requestMessage}</p>
              </div>
            </CardContent>
            <CardFooter className="pt-2">
              <Link href="/login" className="w-full">
                <Button variant="outline" className="w-full font-mono text-xs uppercase tracking-wider">
                  Back to Sign In
                </Button>
              </Link>
            </CardFooter>
          </>
        ) : (
          <form onSubmit={handleRequestSubmit}>
            <CardContent className="space-y-4">
              {errorMessage && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive flex items-start gap-2">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span className="leading-relaxed">{errorMessage}</span>
                </div>
              )}

              <div className="space-y-1.5">
                <label
                  htmlFor="reset-email"
                  className="font-mono text-xs text-muted-foreground uppercase"
                >
                  Registered Email
                </label>
                <div className="relative">
                  <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                  <Input
                    id="reset-email"
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="operator@manufacturing.org"
                    className="pl-9 font-sans text-sm"
                    required
                    disabled={isSubmitting}
                  />
                </div>
              </div>

              <div className="rounded border border-border/80 bg-secondary/40 p-3 text-[11px] font-mono text-muted-foreground">
                Reset links expire after 1 hour and automatically invalidate previous sessions.
              </div>
            </CardContent>

            <CardFooter className="flex flex-col gap-3 pt-2">
              <Button
                type="submit"
                className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider gap-2 h-10"
                disabled={isSubmitting}
              >
                {isSubmitting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Sending Token...
                  </>
                ) : (
                  <>
                    Send Reset Instructions
                    <ArrowRight className="h-3.5 w-3.5" />
                  </>
                )}
              </Button>
              <div className="text-center font-mono text-xs text-muted-foreground">
                <Link
                  href="/login"
                  className="text-accent hover:underline flex items-center justify-center gap-1 font-semibold"
                >
                  <ArrowLeft className="h-3 w-3" />
                  Back to sign in
                </Link>
              </div>
            </CardFooter>
          </form>
        )}
      </Card>
    </div>
  );
}

export default function ResetPasswordPage() {
  return (
    <React.Suspense
      fallback={
        <div className="flex-1 w-full flex items-center justify-center p-8">
          <Loader2 className="h-6 w-6 animate-spin text-accent" />
        </div>
      }
    >
      <ResetPasswordContent />
    </React.Suspense>
  );
}
