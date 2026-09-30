"use client";

import * as React from "react";
import { useTheme } from "next-themes";
import { Sun, Moon, Monitor } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { Button } from "@/components/ui/button";

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = React.useState(false);
  const shouldReduceMotion = useReducedMotion();

  React.useEffect(() => {
    setMounted(true);
  }, []);

  if (!mounted) {
    return (
      <Button
        variant="ghost"
        size="icon"
        aria-label="Toggle theme"
        className={`h-9 w-9 text-muted-foreground hover:text-foreground ${className ?? ""}`}
      >
        <span className="h-4 w-4" />
      </Button>
    );
  }

  const isDark = resolvedTheme === "dark";

  const handleToggle = () => {
    setTheme(isDark ? "light" : "dark");
  };

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={handleToggle}
      aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
      title={isDark ? "Switch to light theme" : "Switch to dark theme"}
      className={`relative h-9 w-9 text-muted-foreground hover:text-foreground border border-border/50 hover:border-border transition-colors ${className ?? ""}`}
    >
      {shouldReduceMotion ? (
        // Reduced motion: fade transition only
        <div className="relative h-4 w-4 flex items-center justify-center">
          {isDark ? (
            <Moon className="h-4 w-4 text-accent transition-opacity duration-200" />
          ) : (
            <Sun className="h-4 w-4 text-accent transition-opacity duration-200" />
          )}
        </div>
      ) : (
        // Animated transition
        <div className="relative h-4 w-4 flex items-center justify-center overflow-hidden">
          <motion.div
            key={isDark ? "dark" : "light"}
            initial={{ opacity: 0, rotate: isDark ? -45 : 45, scale: 0.8 }}
            animate={{ opacity: 1, rotate: 0, scale: 1 }}
            exit={{ opacity: 0, rotate: isDark ? 45 : -45, scale: 0.8 }}
            transition={{ duration: 0.2, ease: "easeOut" }}
            className="flex items-center justify-center"
          >
            {isDark ? (
              <Moon className="h-4 w-4 text-accent" />
            ) : (
              <Sun className="h-4 w-4 text-accent" />
            )}
          </motion.div>
        </div>
      )}
      <span className="sr-only">Toggle theme</span>
    </Button>
  );
}
