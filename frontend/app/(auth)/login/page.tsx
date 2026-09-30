import Link from "next/link";
import { Crosshair, Lock, Mail, ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";

export default function LoginPage() {
  return (
    <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
      <Card className="w-full max-w-md border-border bg-surface shadow-sm">
        <CardHeader className="space-y-2 text-center pb-6">
          <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent mb-2">
            <Crosshair className="h-5 w-5" />
          </div>
          <CardTitle className="font-heading text-2xl font-bold tracking-tight">
            Sign In to DefectLens
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground">
            Session-based authentication with secure HTTP-only cookies and CSRF protection.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <label className="font-mono text-xs text-muted-foreground uppercase">
              Operator Email
            </label>
            <div className="relative">
              <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                type="email"
                placeholder="operator@plant.industrial.com"
                className="pl-9 font-sans text-sm"
                disabled
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="font-mono text-xs text-muted-foreground uppercase">
                Access Password
              </label>
              <Link
                href="/reset-password"
                className="font-mono text-[11px] text-accent hover:underline"
              >
                Forgot password?
              </Link>
            </div>
            <div className="relative">
              <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                type="password"
                placeholder="••••••••••••"
                className="pl-9 font-sans text-sm"
                disabled
              />
            </div>
          </div>

          <div className="rounded border border-border/80 bg-secondary/40 p-3 text-[11px] font-mono text-muted-foreground">
            Backend auth session endpoints ready. Form submission wires in subsequent prompt.
          </div>
        </CardContent>

        <CardFooter className="flex flex-col gap-3 pt-2">
          <Button
            className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider"
            disabled
          >
            Authenticate (Wire-up Next)
          </Button>
          <div className="text-center font-mono text-xs text-muted-foreground">
            Need an account?{" "}
            <Link href="/signup" className="text-accent hover:underline">
              Create operator profile
            </Link>
          </div>
        </CardFooter>
      </Card>
    </div>
  );
}
