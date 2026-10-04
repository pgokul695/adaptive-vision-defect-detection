"use client";

import * as React from "react";
import Link from "next/link";
import { motion, AnimatePresence, useReducedMotion } from "motion/react";
import {
  Key,
  Plus,
  Copy,
  Check,
  AlertTriangle,
  Trash2,
  RefreshCw,
  ShieldAlert,
  Clock,
  CheckCircle2,
  X,
  Lock,
  Code2,
  ExternalLink,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import {
  listApiKeys,
  createApiKey,
  revokeApiKey,
  APIKeyItem,
  CreatedAPIKeyResponse,
  ApiError,
} from "@/lib/api";

export default function ApiKeysPage() {
  const shouldReduceMotion = useReducedMotion();

  // State
  const [keys, setKeys] = React.useState<APIKeyItem[]>([]);
  const [isLoading, setIsLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  // Creation State
  const [isCreateModalOpen, setIsCreateModalOpen] = React.useState(false);
  const [newKeyLabel, setNewKeyLabel] = React.useState("");
  const [isCreating, setIsCreating] = React.useState(false);
  const [createError, setCreateError] = React.useState<string | null>(null);

  // One-time Reveal State (Raw key is held strictly during this dialog)
  const [revealedKey, setRevealedKey] = React.useState<CreatedAPIKeyResponse | null>(null);
  const [hasCopied, setHasCopied] = React.useState(false);

  // Revocation State
  const [keyToRevoke, setKeyToRevoke] = React.useState<APIKeyItem | null>(null);
  const [isRevoking, setIsRevoking] = React.useState(false);

  // Fetch API keys
  const loadKeys = React.useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await listApiKeys();
      setKeys(data);
    } catch (err: unknown) {
      console.error("Failed to load API keys:", err);
      if (err instanceof ApiError) {
        setError(err.message || "Failed to load API keys.");
      } else {
        setError("Network error while loading API keys.");
      }
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    loadKeys();
  }, [loadKeys]);

  // Handle Key Creation
  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newKeyLabel.trim()) return;

    setIsCreating(true);
    setCreateError(null);
    try {
      const response = await createApiKey(newKeyLabel.trim());
      setIsCreateModalOpen(false);
      setNewKeyLabel("");
      // Open one-time reveal dialog
      setRevealedKey(response);
      setHasCopied(false);
      // Refresh list
      loadKeys();
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setCreateError(err.message || "Failed to create API key.");
      } else {
        setCreateError("An unexpected error occurred.");
      }
    } finally {
      setIsCreating(false);
    }
  };

  // Close reveal dialog and purge raw key from memory
  const handleCloseRevealModal = () => {
    setRevealedKey(null);
    setHasCopied(false);
  };

  const handleCopyRawKey = () => {
    if (revealedKey?.raw_key) {
      navigator.clipboard.writeText(revealedKey.raw_key);
      setHasCopied(true);
      setTimeout(() => setHasCopied(false), 2500);
    }
  };

  // Handle Revoke Key
  const handleConfirmRevoke = async () => {
    if (!keyToRevoke) return;

    setIsRevoking(true);
    try {
      await revokeApiKey(keyToRevoke.id);
      setKeyToRevoke(null);
      loadKeys();
    } catch (err: unknown) {
      console.error("Failed to revoke API key:", err);
      if (err instanceof ApiError) {
        alert(err.message || "Failed to revoke key.");
      } else {
        alert("Network error while revoking API key.");
      }
    } finally {
      setIsRevoking(false);
    }
  };

  return (
    <div className="flex-1 w-full max-w-7xl mx-auto px-4 py-6 sm:px-6 lg:px-8 space-y-6">
      {/* 1. Header & Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/40 bg-accent/10 text-accent">
            <Key className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-heading text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
              API Key Management
              <Badge variant="outline" className="font-mono text-[10px] text-accent border-accent/40">
                PROGRAMMATIC ACCESS
              </Badge>
            </h1>
            <p className="font-mono text-xs text-muted-foreground">
              Bearer tokens for factory PLC integration, edge pipelines, and Python SDK inspection
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={loadKeys}
            disabled={isLoading}
            className="font-mono text-xs gap-1.5 h-9"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            Refresh
          </Button>

          <Button
            size="sm"
            onClick={() => setIsCreateModalOpen(true)}
            className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider font-bold gap-1.5 h-9"
          >
            <Plus className="h-4 w-4" />
            Create Secret Key
          </Button>
        </div>
      </div>

      {/* 2. Account Sub-Navigation Bar */}
      <div className="flex border-b border-border font-mono text-xs gap-1">
        <Link
          href="/account/api-keys"
          className="border-b-2 border-accent text-accent font-semibold px-4 py-2.5 flex items-center gap-1.5"
        >
          <Key className="h-3.5 w-3.5" />
          API Keys
        </Link>
        <Link
          href="/account/usage"
          className="border-b-2 border-transparent text-muted-foreground hover:text-foreground px-4 py-2.5 flex items-center gap-1.5 transition-colors"
        >
          <Clock className="h-3.5 w-3.5" />
          Usage Ledger
        </Link>
        <Link
          href="/account/billing"
          className="border-b-2 border-transparent text-muted-foreground hover:text-foreground px-4 py-2.5 flex items-center gap-1.5 transition-colors"
        >
          <Lock className="h-3.5 w-3.5" />
          Billing & Credits
        </Link>
      </div>

      {/* 3. Error Banner */}
      {error && (
        <div className="p-4 rounded-lg border border-destructive/40 bg-destructive/10 text-destructive-foreground flex items-center gap-3">
          <AlertTriangle className="h-5 w-5 shrink-0 text-destructive" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      )}

      {/* 4. API Keys Table / Card List */}
      <Card className="border-border bg-surface overflow-hidden">
        <CardHeader className="py-3 px-4 bg-secondary/30 border-b border-border flex flex-row items-center justify-between">
          <div>
            <CardTitle className="text-sm font-mono flex items-center gap-2">
              <Key className="h-4 w-4 text-accent" />
              Provisioned API Tokens
            </CardTitle>
            <CardDescription className="text-xs font-mono">
              Never share secret keys in public code repositories or client-side JavaScript.
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono text-xs">
            {keys.length} {keys.length === 1 ? "Key" : "Keys"}
          </Badge>
        </CardHeader>
        <CardContent className="p-0">
          {isLoading ? (
            <div className="py-16 flex flex-col items-center justify-center space-y-3">
              <RefreshCw className="h-6 w-6 animate-spin text-accent" />
              <p className="font-mono text-xs text-muted-foreground">Loading tokens...</p>
            </div>
          ) : keys.length === 0 ? (
            <div className="p-12 text-center space-y-3 font-mono text-xs text-muted-foreground">
              <Key className="h-8 w-8 text-muted-foreground/40 mx-auto" />
              <p className="text-foreground font-semibold">No API keys created yet</p>
              <p>Generate a secret token to inspect bottles programmatically via python-sdk.</p>
              <Button
                size="sm"
                onClick={() => setIsCreateModalOpen(true)}
                className="bg-accent text-accent-foreground font-mono text-xs uppercase"
              >
                Create First Key
              </Button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead>
                  <tr className="border-b border-border bg-secondary/20 text-muted-foreground text-[11px] uppercase tracking-wider">
                    <th className="py-2.5 px-4 font-semibold">Label</th>
                    <th className="py-2.5 px-4 font-semibold">Key Token Prefix</th>
                    <th className="py-2.5 px-4 font-semibold">Created Date</th>
                    <th className="py-2.5 px-4 font-semibold">Last Used</th>
                    <th className="py-2.5 px-4 font-semibold">Status</th>
                    <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {keys.map((k) => {
                    const createdDate = new Date(k.created_at).toLocaleDateString(undefined, {
                      month: "short",
                      day: "numeric",
                      year: "numeric",
                    });
                    const lastUsed = k.last_used_at
                      ? new Date(k.last_used_at).toLocaleDateString(undefined, {
                          month: "short",
                          day: "numeric",
                          hour: "2-digit",
                          minute: "2-digit",
                        })
                      : "Never";

                    return (
                      <tr
                        key={k.id}
                        className={`hover:bg-secondary/15 transition-colors ${
                          !k.is_active ? "opacity-60" : ""
                        }`}
                      >
                        <td className="py-3 px-4 font-semibold text-foreground">
                          {k.label}
                        </td>
                        <td className="py-3 px-4">
                          <code className="bg-secondary/60 text-foreground px-2 py-0.5 rounded border border-border">
                            {k.key_prefix}...
                          </code>
                        </td>
                        <td className="py-3 px-4 text-muted-foreground">{createdDate}</td>
                        <td className="py-3 px-4 text-muted-foreground">{lastUsed}</td>
                        <td className="py-3 px-4">
                          {k.is_active ? (
                            <Badge className="bg-success text-success-foreground font-mono text-[10px] uppercase">
                              Active
                            </Badge>
                          ) : (
                            <Badge variant="outline" className="text-muted-foreground font-mono text-[10px] uppercase">
                              Revoked
                            </Badge>
                          )}
                        </td>
                        <td className="py-3 px-4 text-right">
                          {k.is_active && (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => setKeyToRevoke(k)}
                              className="h-7 px-2 text-destructive hover:text-destructive hover:bg-destructive/10 text-xs"
                              title="Revoke API Key"
                            >
                              <Trash2 className="h-3.5 w-3.5 mr-1" />
                              Revoke
                            </Button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      {/* 5. Python SDK Integration Guide Callout */}
      <Card className="border-border bg-secondary/20">
        <CardContent className="p-4 space-y-2 text-xs font-mono text-muted-foreground">
          <div className="flex items-center gap-2 font-semibold text-foreground">
            <Code2 className="h-4 w-4 text-accent" />
            Quick Python SDK Authentication:
          </div>
          <p>
            Authenticate inspection calls by passing your API key in the authorization header:
          </p>
          <pre className="p-3 rounded bg-black/60 text-emerald-400 overflow-x-auto text-[11px] leading-relaxed border border-border">
{`from avdd_client import DefectLensClient

client = DefectLensClient(api_key="dl_live_...")
result = client.inspect(image_path="sample_bottle.png", include_reasoning=True)`}
          </pre>
        </CardContent>
      </Card>

      {/* MODAL 1: Create API Key Modal */}
      <AnimatePresence>
        {isCreateModalOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs">
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              className="w-full max-w-md bg-background border border-border rounded-xl shadow-2xl overflow-hidden p-6 space-y-4"
            >
              <div className="flex items-center justify-between border-b border-border pb-3">
                <div className="flex items-center gap-2">
                  <Key className="h-5 w-5 text-accent" />
                  <h3 className="font-heading font-bold text-base text-foreground">
                    Create New API Key
                  </h3>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setIsCreateModalOpen(false)}
                  className="h-8 w-8 p-0 rounded-full text-muted-foreground"
                >
                  <X className="h-4 w-4" />
                </Button>
              </div>

              {createError && (
                <div className="p-3 rounded border border-destructive/40 bg-destructive/10 text-xs text-destructive">
                  {createError}
                </div>
              )}

              <form onSubmit={handleCreateKey} className="space-y-4">
                <div className="space-y-1.5">
                  <label
                    htmlFor="api-key-label"
                    className="font-mono text-xs font-semibold text-foreground"
                  >
                    Key Label / Application Identifier
                  </label>
                  <Input
                    id="api-key-label"
                    placeholder="e.g. Factory Station 02 Ingest"
                    value={newKeyLabel}
                    onChange={(e) => setNewKeyLabel(e.target.value)}
                    required
                    maxLength={100}
                    className="font-mono text-xs"
                    autoFocus
                  />
                  <p className="font-mono text-[11px] text-muted-foreground">
                    A recognizable name to distinguish this token in audit logs.
                  </p>
                </div>

                <div className="pt-2 flex items-center justify-end gap-2 border-t border-border">
                  <Button
                    type="button"
                    variant="outline"
                    onClick={() => setIsCreateModalOpen(false)}
                    disabled={isCreating}
                    className="font-mono text-xs"
                  >
                    Cancel
                  </Button>
                  <Button
                    type="submit"
                    disabled={isCreating || !newKeyLabel.trim()}
                    className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase"
                  >
                    {isCreating ? "Generating..." : "Generate Secret Token"}
                  </Button>
                </div>
              </form>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* MODAL 2: One-Time Key Reveal Modal (Prominent, unrecoverable warning) */}
      <AnimatePresence>
        {revealedKey && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              className="w-full max-w-lg bg-background border border-accent/50 rounded-xl shadow-2xl overflow-hidden p-6 space-y-5"
            >
              {/* Header with Alert */}
              <div className="flex items-start gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-amber-500/15 text-amber-600 border border-amber-500/30">
                  <AlertTriangle className="h-5 w-5" />
                </div>
                <div className="space-y-1">
                  <h3 className="font-heading font-bold text-base text-foreground">
                    Save Your Secret API Key
                  </h3>
                  <p className="font-mono text-xs text-muted-foreground">
                    This token is hashed with SHA-256 before storage. For security,{" "}
                    <strong className="text-foreground">you will never be able to view it again</strong>{" "}
                    after closing this dialog.
                  </p>
                </div>
              </div>

              {/* Raw Key Display Box */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs font-mono text-muted-foreground">
                  <span>Secret Token ({revealedKey.label}):</span>
                  {hasCopied && (
                    <span className="text-success font-semibold flex items-center gap-1">
                      <Check className="h-3.5 w-3.5" /> Copied to clipboard!
                    </span>
                  )}
                </div>

                <div className="relative flex items-center rounded-lg border border-border bg-black/60 p-3 font-mono text-xs text-emerald-400 break-all select-all">
                  <span className="pr-10">{revealedKey.raw_key}</span>
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    onClick={handleCopyRawKey}
                    className="absolute right-2 top-2 h-8 w-8 p-0 text-white hover:bg-white/10"
                    title="Copy to clipboard"
                  >
                    {hasCopied ? (
                      <Check className="h-4 w-4 text-success" />
                    ) : (
                      <Copy className="h-4 w-4" />
                    )}
                  </Button>
                </div>
              </div>

              {/* Acknowledgment Warning Notice */}
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs font-mono text-amber-700 dark:text-amber-400 space-y-1">
                <div className="font-semibold flex items-center gap-1.5">
                  <Lock className="h-3.5 w-3.5" />
                  Security Notice:
                </div>
                <p>
                  Copy this key and paste it securely into your environment variables or secrets manager. If lost, you will need to revoke it and generate a new key.
                </p>
              </div>

              {/* Confirmation Dismiss Button */}
              <div className="pt-2 flex justify-end">
                <Button
                  onClick={handleCloseRevealModal}
                  className="bg-accent text-accent-foreground hover:bg-accent/90 font-mono text-xs uppercase tracking-wider font-bold"
                >
                  I Have Copied & Saved My Key
                </Button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* MODAL 3: Revoke Confirmation Modal */}
      <AnimatePresence>
        {keyToRevoke && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs">
            <motion.div
              initial={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: shouldReduceMotion ? 1 : 0, scale: shouldReduceMotion ? 1 : 0.95 }}
              className="w-full max-w-md bg-background border border-destructive/40 rounded-xl shadow-2xl p-6 space-y-4"
            >
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-destructive/15 text-destructive border border-destructive/30">
                  <ShieldAlert className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="font-heading font-bold text-base text-foreground">
                    Revoke Secret Key?
                  </h3>
                  <p className="font-mono text-xs text-muted-foreground">
                    Key: <strong className="text-foreground">{keyToRevoke.label}</strong>
                  </p>
                </div>
              </div>

              <p className="font-mono text-xs text-muted-foreground leading-relaxed">
                Are you sure you want to revoke this API key ({keyToRevoke.key_prefix}...)? Any external client or automated pipeline using this key will immediately receive 401 Unauthorized. This action cannot be undone.
              </p>

              <div className="pt-2 flex items-center justify-end gap-2 border-t border-border">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setKeyToRevoke(null)}
                  disabled={isRevoking}
                  className="font-mono text-xs"
                >
                  Cancel
                </Button>
                <Button
                  variant="destructive"
                  size="sm"
                  onClick={handleConfirmRevoke}
                  disabled={isRevoking}
                  className="font-mono text-xs uppercase"
                >
                  {isRevoking ? "Revoking..." : "Confirm Revocation"}
                </Button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
