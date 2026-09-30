import { PagePlaceholder } from "@/components/page-placeholder";

export default function UsagePage() {
  return (
    <PagePlaceholder
      title="Usage Ledger & Metering"
      subtitle="Granular breakdown of inference consumption, credit burn rates, and endpoint latency telemetry."
      route="GET /app/account/usage"
      badge="LEDGER // METERING"
      description="Inspect real-time deduction logs recorded in the usage ledger. Every inference request is tied to either a web session or API key token with execution duration and model outcome status."
      telemetry={[
        { label: "Total Usage", value: "0 Inferences" },
        { label: "Average Latency", value: "-- ms" },
        { label: "Failed Requests", value: "0" },
        { label: "Billing Cycle", value: "Rolling 30d" },
      ]}
      actionLabel="View Billing"
      actionHref="/account/billing"
    />
  );
}
