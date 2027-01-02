# GitHub Repository Metadata & PR Instructions

`gh` CLI is not installed in the local environment (`gh: command not found`), so repository metadata and Pull Request creation must be applied via GitHub Web UI or a machine with `gh` authenticated.

## Recommended GitHub "About" Settings

- **Description:**
  `DefectLens: Industrial surface defect detection with frozen CNN–DINOv2 k-NN (95.52% recall @ 3.52% FPR on 14 MVTec AD products), deterministic XAI, and FastAPI/Next.js v3 deployment.`
- **Website:** `https://defectlens.gokulp.tech`
- **Topics:**
  `computer-vision`, `anomaly-detection`, `defect-detection`, `industrial-inspection`, `dinov2`, `explainable-ai`, `mvtec-ad`, `fastapi`, `nextjs`, `pytorch`

## `gh` CLI Commands (Run on a machine with `gh` installed)

```bash
gh repo edit pgokul695/adaptive-vision-defect-detection \
  --description "DefectLens: Industrial surface defect detection with frozen CNN–DINOv2 k-NN (95.52% recall @ 3.52% FPR on 14 MVTec AD products), deterministic XAI, and FastAPI/Next.js v3 deployment." \
  --homepage "https://defectlens.gokulp.tech" \
  --add-topic computer-vision,anomaly-detection,defect-detection,industrial-inspection,dinov2,explainable-ai,mvtec-ad,fastapi,nextjs,pytorch

gh pr create \
  --base main \
  --head docs/phase10b-repository-refresh \
  --title "docs: modernize DefectLens repository documentation, architecture, benchmarks and deployment guides" \
  --body "Complete Phase 10B repository documentation refresh grounded in docs/phase10a_master_base/VERIFIED_RESULTS.json and live DefectLens v3 deployment."
```
