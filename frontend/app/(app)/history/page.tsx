import { PagePlaceholder } from "@/components/page-placeholder";

export default function HistoryPage() {
  return (
    <PagePlaceholder
      title="Inspection Log & Defect History"
      subtitle="Chronological audit records of all surface anomaly detections, bounding boxes, and operator classifications."
      route="GET /app/history"
      badge="AUDIT LOGS"
      description="Stores full telemetry records for every inspection executed via web session or third-party API key. Filter by defect type, confidence threshold, date range, or production line batch ID."
      telemetry={[
        { label: "Total Logged Runs", value: "0 Inferences" },
        { label: "Data Retention", value: "90 Days" },
        { label: "Export Format", value: "JSON / CSV" },
        { label: "Audit Ledger", value: "Postgres Relational" },
      ]}
      actionLabel="Go to Inspector"
      actionHref="/inspect"
    />
  );
}
