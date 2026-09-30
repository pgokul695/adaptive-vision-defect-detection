import Link from "next/link";
import { Crosshair, Lock, Mail, User, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";

export default function SignupPage() {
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

        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <label className="font-mono text-xs text-muted-foreground uppercase">
              Full Name
            </label>
            <div className="relative">
              <User className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                type="text"
                placeholder="Jane Doe"
                className="pl-9 font-sans text-sm"
                disabled
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="font-mono text-xs text-muted-foreground uppercase">
              Plant / Corporate Email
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

          <div className="space-y-1.5">
            <label className="font-mono text-xs text-muted-foreground uppercase">
              Master Password
            </label>
            <div className="relative">
              <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                type="password"
                placeholder="Minimum 8 characters"
                className="pl-9 font-sans text-sm"
                disabled
              />
            </div>
          </div>

          <div className="rounded border border-border/80 bg-secondary/40 p-3 text-[11px] font-mono text-muted-foreground flex items-start gap-2">
            <ShieldCheck className="h-4 w-4 text-accent shrink-0 mt-0.5" />
            <span>Includes 100 complimentary inspection credits upon verification.</span>
          </div>
        </CardContent>

        <CardFooter className="flex flex-col gap-3 pt-2">
          <Button
            className="w-full bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider"
            disabled
          >
            Register Profile (Wire-up Next)
          </Button>
          <div className="text-center font-mono text-xs text-muted-foreground">
            Already have an account?{" "}
            <Link href="/login" className="text-accent hover:underline">
              Sign in
            </Link>
          </div>
        </CardFooter>
      </Card>
    </div>
  );
}
