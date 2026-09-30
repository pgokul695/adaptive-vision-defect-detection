import Link from "next/link";
import { MailCheck, ArrowRight, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from "@/components/ui/card";

export default function VerifyPage() {
  return (
    <div className="flex-1 w-full flex items-center justify-center px-4 py-12">
      <Card className="w-full max-w-md border-border bg-surface shadow-sm">
        <CardHeader className="space-y-2 text-center pb-6">
          <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent mb-2">
            <MailCheck className="h-5 w-5" />
          </div>
          <CardTitle className="font-heading text-2xl font-bold tracking-tight">
            Verify Email Address
          </CardTitle>
          <CardDescription className="text-xs text-muted-foreground">
            A confirmation token was dispatched via Resend to your registered email address.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-4">
          <div className="rounded border border-border/80 bg-secondary/40 p-4 text-xs font-mono text-muted-foreground space-y-2">
            <div className="text-foreground font-semibold">TOKEN DISPATCH DETAILS</div>
            <div>STATUS: AWAITING CONFIRMATION</div>
            <div>SENDER: notifications@gokulp.online</div>
            <div className="text-[11px] text-muted-foreground pt-1">
              Click the link in your email to authenticate your session and unlock your initial credit allocation.
            </div>
          </div>
        </CardContent>

        <CardFooter className="flex flex-col gap-3 pt-2">
          <Button
            variant="outline"
            className="w-full font-mono text-xs uppercase tracking-wider gap-2"
            disabled
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Resend Email (Wire-up Next)
          </Button>
          <div className="text-center font-mono text-xs text-muted-foreground">
            <Link href="/login" className="text-accent hover:underline">
              Return to sign in
            </Link>
          </div>
        </CardFooter>
      </Card>
    </div>
  );
}
