"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { Crosshair, Menu, X, ArrowUpRight, LogOut, User as UserIcon, Shield } from "lucide-react";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import { ThemeToggle } from "@/components/theme-toggle";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/context/auth-context";

interface NavItem {
  label: string;
  href: string;
  badge?: string;
  authOnly?: boolean;
  adminOnly?: boolean;
}

const navItems: NavItem[] = [
  { label: "Home", href: "/" },
  { label: "Pricing", href: "/pricing" },
  { label: "Inspect", href: "/inspect", badge: "CORE" },
  { label: "History", href: "/history", authOnly: true },
  { label: "Admin", href: "/admin", adminOnly: true },
];

export function Navbar() {
  const pathname = usePathname();
  const router = useRouter();
  const { user, isAuthenticated, isLoading, logout } = useAuth();
  const [mobileMenuOpen, setMobileMenuOpen] = React.useState(false);
  const shouldReduceMotion = useReducedMotion();

  // Close mobile menu on route change
  React.useEffect(() => {
    setMobileMenuOpen(false);
  }, [pathname]);

  // Lock body scroll when mobile menu is open
  React.useEffect(() => {
    if (mobileMenuOpen) {
      document.body.style.overflow = "hidden";
    } else {
      document.body.style.overflow = "unset";
    }
    return () => {
      document.body.style.overflow = "unset";
    };
  }, [mobileMenuOpen]);

  const handleLogout = async () => {
    await logout();
    router.push("/");
  };

  return (
    <header className="sticky top-0 z-50 w-full border-b border-border/80 bg-background/90 backdrop-blur-md transition-colors">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        {/* Brand / Logo */}
        <Link
          href="/"
          className="group flex items-center gap-2.5 transition-opacity hover:opacity-90 shrink-0"
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-md border border-accent/40 bg-accent/10 text-accent group-hover:border-accent group-hover:bg-accent/20 transition-all shrink-0">
            <Crosshair className="h-4 w-4" />
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="font-heading text-base font-bold tracking-tight text-foreground">
              Defect<span className="text-accent">Lens</span>
            </span>
            <span className="hidden rounded bg-secondary px-1.5 py-0.5 font-mono text-[10px] font-medium tracking-wider text-muted-foreground uppercase sm:inline-block">
              Vision-v1
            </span>
          </div>
        </Link>

        {/* Desktop Navigation Links (Visible on lg: 1024px+) */}
        <nav className="hidden lg:flex items-center gap-1 xl:gap-2">
          {navItems.map((item) => {
            if (item.authOnly && !isAuthenticated) return null;
            if (item.adminOnly && (!isAuthenticated || user?.role !== "admin")) return null;
            const isActive = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`relative px-3 py-1.5 text-xs font-medium tracking-wide uppercase transition-colors rounded-md ${
                  isActive
                    ? "text-accent font-semibold"
                    : "text-muted-foreground hover:text-foreground hover:bg-secondary/60"
                }`}
              >
                <span className="flex items-center gap-1.5">
                  {item.label}
                  {item.badge && (
                    <span className="rounded bg-accent/20 px-1 py-0.2 font-mono text-[9px] text-accent font-semibold">
                      {item.badge}
                    </span>
                  )}
                </span>
                {isActive && (
                  <motion.div
                    layoutId="activeNavIndicator"
                    className="absolute bottom-0 left-2 right-2 h-0.5 bg-accent"
                    transition={{
                      duration: shouldReduceMotion ? 0 : 0.2,
                      ease: "easeOut",
                    }}
                  />
                )}
              </Link>
            );
          })}
        </nav>

        {/* Right side controls */}
        <div className="flex items-center gap-2 sm:gap-3 shrink-0">
          <ThemeToggle />

          {!isLoading && (
            <div className="hidden sm:flex items-center gap-2">
              {isAuthenticated && user ? (
                <>
                  <Link href="/account/api-keys">
                    <div className="flex items-center gap-1.5 rounded border border-border bg-secondary/60 px-2.5 py-1 text-xs font-mono text-foreground hover:border-accent/40 transition-colors">
                      <UserIcon className="h-3.5 w-3.5 text-accent" />
                      <span className="max-w-[120px] truncate">{user.email}</span>
                      <span className="rounded bg-accent/15 px-1 py-0.2 text-[9px] text-accent font-bold uppercase">
                        {user.role}
                      </span>
                    </div>
                  </Link>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={handleLogout}
                    className="font-mono text-xs uppercase tracking-wider text-muted-foreground hover:text-destructive gap-1"
                    title="Sign Out"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    <span className="hidden xl:inline">Logout</span>
                  </Button>
                </>
              ) : (
                <>
                  <Link href="/login">
                    <Button variant="ghost" size="sm" className="font-mono text-xs uppercase tracking-wider">
                      Sign In
                    </Button>
                  </Link>
                  <Link href="/signup">
                    <Button size="sm" className="font-mono text-xs uppercase tracking-wider gap-1 bg-accent text-accent-foreground hover:bg-accent/90">
                      Sign Up
                      <ArrowUpRight className="h-3.5 w-3.5" />
                    </Button>
                  </Link>
                </>
              )}
            </div>
          )}

          {/* Mobile & Tablet hamburger button (visible below lg) */}
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="lg:hidden h-9 w-9 text-muted-foreground hover:text-foreground"
            aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
          >
            {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </Button>
        </div>
      </div>

      {/* Mobile & Tablet slide-out drawer */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, height: 0 }}
            animate={shouldReduceMotion ? { opacity: 1 } : { opacity: 1, height: "auto" }}
            exit={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, height: 0 }}
            transition={{ duration: 0.25, ease: "easeOut" }}
            className="border-b border-border bg-background/95 backdrop-blur-xl lg:hidden overflow-hidden"
          >
            <div className="px-4 pt-3 pb-6 space-y-4 max-w-7xl mx-auto">
              {/* If authenticated, show user info header */}
              {isAuthenticated && user && (
                <div className="rounded border border-border bg-secondary/40 p-3 flex items-center justify-between font-mono text-xs">
                  <div className="flex items-center gap-2 text-foreground">
                    <UserIcon className="h-4 w-4 text-accent" />
                    <span className="font-semibold truncate max-w-[180px]">{user.email}</span>
                  </div>
                  <span className="rounded bg-accent/20 px-1.5 py-0.5 text-[9px] text-accent font-bold uppercase">
                    {user.role}
                  </span>
                </div>
              )}

              <div className="flex flex-col space-y-1">
                {navItems.map((item) => {
                  if (item.authOnly && !isAuthenticated) return null;
                  if (item.adminOnly && (!isAuthenticated || user?.role !== "admin")) return null;
                  const isActive = pathname === item.href;
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      className={`flex items-center justify-between px-3 py-2.5 rounded-md font-mono text-xs tracking-wider uppercase transition-colors ${
                        isActive
                          ? "bg-accent/15 text-accent font-semibold"
                          : "text-muted-foreground hover:bg-secondary hover:text-foreground"
                      }`}
                    >
                      <span>{item.label}</span>
                      {item.badge && (
                        <span className="rounded bg-accent/20 px-1.5 py-0.5 font-mono text-[9px] text-accent">
                          {item.badge}
                        </span>
                      )}
                    </Link>
                  );
                })}
              </div>

              {/* Account Sublinks */}
              <div className="border-t border-border pt-3">
                <div className="px-3 pb-2 text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                  Account & Settings
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <Link
                    href="/account/api-keys"
                    className="px-3 py-2 rounded bg-secondary/40 hover:bg-secondary text-muted-foreground hover:text-foreground font-mono text-[11px]"
                  >
                    API Keys
                  </Link>
                  <Link
                    href="/account/usage"
                    className="px-3 py-2 rounded bg-secondary/40 hover:bg-secondary text-muted-foreground hover:text-foreground font-mono text-[11px]"
                  >
                    Usage
                  </Link>
                  <Link
                    href="/account/billing"
                    className="px-3 py-2 rounded bg-secondary/40 hover:bg-secondary text-muted-foreground hover:text-foreground font-mono text-[11px]"
                  >
                    Billing
                  </Link>
                  <Link
                    href="/dev/design-system"
                    className="px-3 py-2 rounded bg-secondary/40 hover:bg-secondary text-muted-foreground hover:text-foreground font-mono text-[11px]"
                  >
                    Tokens
                  </Link>
                </div>
              </div>

              {/* Auth actions in Mobile */}
              <div className="pt-2 flex flex-col gap-2">
                {isAuthenticated ? (
                  <Button
                    onClick={handleLogout}
                    variant="outline"
                    className="w-full font-mono text-xs uppercase tracking-wider text-destructive hover:bg-destructive/10"
                  >
                    <LogOut className="h-3.5 w-3.5 mr-1.5" />
                    Sign Out
                  </Button>
                ) : (
                  <>
                    <Link href="/login" className="w-full">
                      <Button variant="outline" className="w-full font-mono text-xs uppercase tracking-wider">
                        Sign In
                      </Button>
                    </Link>
                    <Link href="/signup" className="w-full">
                      <Button className="w-full font-mono text-xs uppercase tracking-wider bg-accent text-accent-foreground hover:bg-accent/90">
                        Register Account
                      </Button>
                    </Link>
                  </>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
