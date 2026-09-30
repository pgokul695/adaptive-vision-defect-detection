"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Crosshair,
  Lock,
  Mail,
  ArrowRight,
  AlertCircle,
  Loader2,
  MailCheck,
  ShieldCheck,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";
import { useAuth } from "@/context/auth-context";
import { signup } from "@/lib/api";

export default function SignupPage() {
  const router = useRouter();
  const { isAuthenticated, isLoading: authLoading } = useAuth();

  const [email, setEmail] = React.useState("");
  const [password, setPassword] = React.useState("");
  const [confirmPassword, setConfirmPassword] = React.useState("");
  const [isSubmitting, setIsSubmitting] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const [isRegistered, setIsRegistered] = React.useState(false);
  const [registeredEmail, setRegisteredEmail] = React.useState("");

  // Redirect away if already logged in
  React.useEffect(() => {
    if (!authLoading && isAuthenticated) {
      router.replace("/inspect");
    }
  }, [authLoading, isAuthenticated, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setErrorMessage("Please enter an email address.");
      return;
    }
    if (password.length < 8) {
      setErrorMessage("Password must be at least 8 characters in length.");
      return;
    }
    if (password !== confirmPassword) {
      setErrorMessage("Passwords do not match.");
      return;
    }

    setIsSubmitting(true);
    try {
      const res = await signup({ email: trimmedEmail, password });
      setRegisteredEmail(trimmedEmail);
      setIsRegistered(true);
    } catch (err: any) {
      setErrorMessage(err.message || "Registration failed. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  };

  if (authLoading) {
    return (
      <div className="flex-1 w-full flex items-center justify-center p-8">
        <Loader2 className="h-6 w-6 animate-spin text-accent" />
      </div>
    );
  }

  // Registration Success State
  if (isRegistered) {
    return (
      <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
        <Card className="w-full max-w-md border-border bg-surface shadow-sm">
          <CardHeader className="space-y-2 text-center pb-6">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-success/40 bg-success/10 text-success mb-2">
              <MailCheck className="h-6 w-6" />
            </div>
            <CardTitle className="font-heading text-2xl font-bold tracking-tight text-foreground">
              Check Your Email to Verify
            </CardTitle>
            <CardDescription className="text-xs text-muted-foreground">
              A cryptographic verification link has been dispatched to:
            </CardDescription>
            <div className="font-mono text-sm font-semibold text-accent pt-1">
              {registeredEmail}
            </div>
          </CardHeader>

          <CardContent className="space-y-4">
            <div className="rounded border border-border/80 bg-secondary/40 p-4 text-xs font-mono text-muted-foreground space-y-2">
              <div className="text-foreground font-semibold flex items-center gap-1.5">
                <ShieldCheck className="h-4 w-4 text-accent" />
                ACCOUNT ACTIVATION PENDING
              </div>
              <p className="leading-relaxed text-[11px]">
                Click the confirmation link inside your email to verify ownership.
                Once verified, you can sign in immediately with 100 complimentary inspection credits.
              </p>
            </div>
          </CardContent>

          <CardFooter className="flex flex-col gap-3 pt-2">
            <Link href="/login" className="w-full">
              <Button className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider h-10">
                Proceed to Sign In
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
            <Crosshair className="h-5 w-5" />
          </div>
          <CardTitle className="font-heading text-2xl font-bold tracking-tight">
            Register Operator Profile
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground">
            Create an account with role-based access control and inspection credit tracking.
          </CardDescription>
        </CardHeader>

        <form onSubmit={handleSubmit}>
          <CardContent className="space-y-4">
            {errorMessage && (
              <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive flex items-start gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <span className="leading-relaxed">{errorMessage}</span>
              </div>
            )}

            <div className="space-y-1.5">
              <label
                htmlFor="signup-email"
                className="font-mono text-xs text-muted-foreground uppercase"
              >
                Plant / Corporate Email
              </label>
              <div className="relative">
                <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                  id="signup-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="operator@manufacturing.org"
                  className="pl-9 font-sans text-sm"
                  autoComplete="email"
                  required
                  disabled={isSubmitting}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="signup-password"
                className="font-mono text-xs text-muted-foreground uppercase"
              >
                Access Password
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                  id="signup-password"
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Minimum 8 characters"
                  className="pl-9 font-sans text-sm"
                  autoComplete="new-password"
                  required
                  disabled={isSubmitting}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="signup-confirm-password"
                className="font-mono text-xs text-muted-foreground uppercase"
              >
                Confirm Password
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                  id="signup-confirm-password"
                  type="password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Repeat your password"
                  className="pl-9 font-sans text-sm"
                  autoComplete="new-password"
                  required
                  disabled={isSubmitting}
                />
              </div>
            </div>

            <div className="rounded border border-border/80 bg-secondary/40 p-3 text-[11px] font-mono text-muted-foreground flex items-start gap-2">
              <ShieldCheck className="h-4 w-4 text-accent shrink-0 mt-0.5" />
              <span>Includes 100 complimentary inspection credits upon email confirmation.</span>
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
                  Creating Account...
                </>
              ) : (
                <>
                  Create Account
                  <ArrowRight className="h-3.5 w-3.5" />
                </>
              )}
            </Button>
            <div className="text-center font-mono text-xs text-muted-foreground">
              Already registered?{" "}
              <Link href="/login" className="text-accent hover:underline font-semibold">
                Sign in
              </Link>
            </div>
          </CardFooter>
        </form>
      </Card>
    </div>
  );
}
