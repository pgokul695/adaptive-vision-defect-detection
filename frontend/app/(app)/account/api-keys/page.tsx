import { PagePlaceholder } from "@/components/page-placeholder";

export default function ApiKeysPage() {
  return (
    <PagePlaceholder
      title="API Key Management"
      subtitle="Provision and revoke secret tokens for programmatic inspection calls via Python SDK and factory line automation."
      route="GET /app/account/api-keys"
      badge="SECURITY // RBAC"
      description="API keys authenticate requests to POST /v1/predict with Bearer token authentication. Keys are hashed with SHA-256 before storage — raw secret tokens are only visible once upon generation."
      telemetry={[
        { label: "Active Keys", value: "0 Keys" },
        { label: "Auth Mechanism", value: "Bearer SHA-256" },
        { label: "Rate Limit", value: "60 req/min" },
        { label: "Python Client", value: "defectlens-sdk" },
      ]}
      actionLabel="Inspect Station"
      actionHref="/inspect"
    />
  );
}
