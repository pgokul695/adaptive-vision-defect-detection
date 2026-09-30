import Link from "next/link";
import { KeyRound, Mail, ArrowLeft } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";

export default function ResetPasswordPage() {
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

        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <label className="font-mono text-xs text-muted-foreground uppercase">
              Registered Email
            </label>
            <div className="relative">
              <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                type="email"
                placeholder="operator@manufacturing.org"
                className="pl-9 font-sans text-sm"
                disabled
              />
            </div>
          </div>

          <div className="rounded border border-border/80 bg-secondary/40 p-3 text-[11px] font-mono text-muted-foreground">
            Reset endpoint uses rate-limited SHA-256 tokens sent through Resend. Form submission wires in subsequent prompt.
          </div>
        </CardContent>

        <CardFooter className="flex flex-col gap-3 pt-2">
          <Button
            className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider"
            disabled
          >
            Send Reset Instructions (Wire-up Next)
          </Button>
          <div className="text-center font-mono text-xs text-muted-foreground">
            <Link href="/login" className="text-accent hover:underline flex items-center justify-center gap-1">
              <ArrowLeft className="h-3 w-3" />
              Back to sign in
            </Link>
          </div>
        </CardFooter>
      </Card>
    </div>
  );
}
