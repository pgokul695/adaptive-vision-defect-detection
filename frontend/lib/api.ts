/**
 * DefectLens Typed API Client
 * Wraps native fetch with credentials: 'include' and automated CSRF token handling.
 */

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const V2_PREDICT_ENDPOINT =
  process.env.NEXT_PUBLIC_V2_PREDICT_PATH || "/v2/predict";

export const V3_PREDICT_ENDPOINT =
  process.env.NEXT_PUBLIC_V3_PREDICT_PATH || "/v3/predict";

export const V3_AUTO_PREDICT_ENDPOINT =
  process.env.NEXT_PUBLIC_V3_AUTO_PREDICT_PATH || "/v3/predict/auto";

export const ENABLE_V3_PREVIEW =
  process.env.NEXT_PUBLIC_ENABLE_V3_PREVIEW === "true";

export const ENABLE_V3_AUTO_PREVIEW =
  process.env.NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW === "true";

export const S0_58_ELIGIBLE_PRODUCTS = [
  "screw",
  "cable",
  "grid",
  "capsule",
  "wood",
  "bottle",
  "carpet",
  "hazelnut",
  "leather",
  "metal_nut",
  "pill",
  "tile",
  "transistor",
  "zipper",
] as const;

export type S058ProductId = (typeof S0_58_ELIGIBLE_PRODUCTS)[number];

export interface User {
  id: string;
  email: string;
  role: "user" | "admin" | string;
  email_verified: boolean;
  created_at: string;
  csrf_token?: string;
}

export interface LoginResponse {
  message: string;
  csrf_token: string;
  user: User;
}

export interface SignupResponse {
  message: string;
  user_id: string;
  email: string;
  email_sent: boolean;
}

export interface MessageResponse {
  message: string;
  email_sent?: boolean;
}

export interface CreditPackage {
  package_id: string;
  name: string;
  credit_amount: number;
  price_cents: number;
  currency: string;
  description: string;
  price_display: string;
}

export interface FusionImportanceWeights {
  cnn_weight: number;
  vit_weight: number;
}

export interface ReasoningDetails {
  text: string;
  source: string;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical" | string;
  steps: string[];
}

export interface PredictResponse {
  prediction_id: string;
  class: "anomaly" | "normal" | string;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical" | string;
  anomaly_score: number;
  defect_type: string | null;
  defect_confidence: number | null;
  anomaly_map_overlay: string;
  gradcam_overlay: string;
  attention_overlay: string;
  fusion_importance_weights: FusionImportanceWeights;
  reasoning: ReasoningDetails | null;
  credits_consumed: number;
  credits_remaining: number;
  latency_ms: number;
}

export interface PredictV2Response {
  prediction_id: string;
  predicted_product: string;
  routing_mode: string;
  routing_confidence: number;
  detector_score: number;
  detector_threshold: number;
  decision: "anomaly" | "normal" | string;
  typing_available: boolean;
  defect_type: string | null;
  defect_confidence: number | null;
  overlay_mime: string | null;
  anomaly_map_overlay: string;
  heatmap_semantics: string;
  model_versions: Record<string, string>;
  stage_timings_ms: Record<string, number>;
  credits_consumed: number;
  credits_remaining: number;
  latency_ms: number;
}

export interface TopKSupportV3 {
  k: number;
  total_pixels: number;
  kth_cutoff_value: number;
  ties_at_kth_cutoff: number;
  tie_ambiguity_disclosed: boolean;
  additive_score_reconstruction: number;
  reconstruction_abs_diff: number;
  n_connected_components: number;
  largest_component_score_share: number;
  concentration_label: string;
  bbox_448_xyxy: [number, number, number, number];
}

export interface PeakAndDisplayRegionV3 {
  peak_448_yx: [number, number];
  peak_value: number;
  peak_orig_yx: [number, number];
  display_region_rule: string;
  display_region_bbox_orig_xyxy: [number, number, number, number];
}

export interface TechnicalEvidenceV3 {
  detector_id: string;
  orig_hw: [number, number];
  decision_rule: string;
  scale_attribution_status: string;
  topk_support: TopKSupportV3;
  peak_and_display_region: PeakAndDisplayRegionV3;
  artifact_sha256_prefix: string;
}

export interface PredictV3Response {
  prediction_id: string;
  detector_id: string;
  recipe_id: string;
  product_id: string;
  product_source: string;
  typing_status: string;
  score: number;
  threshold: number;
  signed_margin: number;
  decision: "anomaly" | "normal" | string;
  explanation_valid: boolean;
  explanation_validation_errors: string[];
  inspector_text: string;
  technical_evidence: TechnicalEvidenceV3;
  overlay_mime: string;
  anomaly_map_overlay: string;
  display_region_label: string;
  timings_ms: Record<string, number>;
  credits_consumed: number;
  credits_remaining: number;
  latency_ms: number;
}

export interface InspectionListItem {
  id: string;
  created_at: string;
  decision: "anomalous" | "normal" | string;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical" | string;
  defect_type: string | null;
  defect_confidence: number | null;
  thumbnail: string;
  credits_consumed: number;
}

export interface InspectionListResponse {
  items: InspectionListItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface InspectionDetail {
  id: string;
  user_id: string;
  created_at: string;
  decision: "anomalous" | "normal" | string;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical" | string;
  defect_type: string | null;
  defect_confidence: number | null;
  reasoning_text: string | null;
  reasoning_source: string | null;
  thumbnail: string;
  anomaly_map_overlay: string;
  gradcam_overlay: string;
  attention_overlay: string;
  fusion_importance: { cnn_weight: number; vit_weight: number };
  credits_consumed: number;
}

export const PREDICT_BASE_CREDITS = 1;
export const REASONING_ADDITIONAL_CREDITS = 1;

export class ApiError extends Error {
  status: number;
  detail: any;

  constructor(message: string, status: number, detail?: any) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

// In-memory CSRF token fallback for SSR or cookie access
let inMemoryCsrfToken: string | null = null;

export function setCsrfToken(token: string | null) {
  inMemoryCsrfToken = token;
  if (typeof window !== "undefined") {
    if (token) {
      sessionStorage.setItem("csrf_token", token);
    } else {
      sessionStorage.removeItem("csrf_token");
    }
  }
}

export function getCsrfToken(): string | null {
  if (inMemoryCsrfToken) return inMemoryCsrfToken;

  if (typeof document !== "undefined") {
    // 1. Try reading from document.cookie
    const match = document.cookie.match(new RegExp("(^|;\\s*)csrf_token=([^;]*)"));
    if (match && match[2]) {
      const decoded = decodeURIComponent(match[2]);
      inMemoryCsrfToken = decoded;
      return decoded;
    }
    // 2. Try reading from sessionStorage
    const stored = sessionStorage.getItem("csrf_token");
    if (stored) {
      inMemoryCsrfToken = stored;
      return stored;
    }
  }

  return null;
}

/**
 * Core fetch wrapper with credential inclusion and automatic CSRF header injection.
 */
export async function apiFetch<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = endpoint.startsWith("http")
    ? endpoint
    : `${API_BASE_URL.replace(/\/$/, "")}/${endpoint.replace(/^\//, "")}`;

  const headers = new Headers(options.headers || {});

  // Mutating requests require CSRF token
  const method = (options.method || "GET").toUpperCase();
  const isMutating = ["POST", "PUT", "DELETE", "PATCH"].includes(method);

  if (!headers.has("Content-Type") && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  if (isMutating) {
    const csrf = getCsrfToken();
    if (csrf) {
      headers.set("X-CSRF-Token", csrf);
    }
  }

  const response = await fetch(url, {
    ...options,
    headers,
    credentials: "include", // Include cookies across origins
  });

  // Handle 204 No Content
  if (response.status === 204) {
    return {} as T;
  }

  const contentType = response.headers.get("content-type");
  const isJson = contentType && contentType.includes("application/json");
  const data = isJson ? await response.json() : await response.text();

  if (!response.ok) {
    let message = response.statusText || `Request failed with status ${response.status}`;
    let detail = null;

    if (isJson && data) {
      detail = data.detail || data;
      if (typeof data.detail === "string") {
        message = data.detail;
      } else if (Array.isArray(data.detail) && data.detail[0]?.msg) {
        message = data.detail[0].msg;
      } else if (data.message) {
        message = data.message;
      }
    }

    throw new ApiError(message, response.status, detail);
  }

  return data as T;
}

// --- Typed API Functions ---

/**
 * Register a new user operator account.
 */
export async function signup(data: {
  email: string;
  password: string;
}): Promise<SignupResponse> {
  return apiFetch<SignupResponse>("/auth/signup", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/**
 * Authenticate user with email and password.
 */
export async function login(data: {
  email: string;
  password: string;
}): Promise<LoginResponse> {
  const result = await apiFetch<LoginResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify(data),
  });

  if (result.csrf_token) {
    setCsrfToken(result.csrf_token);
  }

  return result;
}

/**
 * Revoke active session and delete session cookie.
 */
export async function logout(): Promise<{ message: string }> {
  try {
    return await apiFetch<{ message: string }>("/auth/logout", {
      method: "POST",
    });
  } finally {
    setCsrfToken(null);
  }
}

/**
 * Fetch authenticated user information.
 */
export async function me(): Promise<User> {
  const user = await apiFetch<User>("/auth/me", {
    method: "GET",
  });

  if (user.csrf_token) {
    setCsrfToken(user.csrf_token);
  }

  return user;
}

/**
 * Verify account email address with one-time token.
 */
export async function verifyEmail(data: {
  token: string;
}): Promise<MessageResponse> {
  return apiFetch<MessageResponse>("/auth/verify-email", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/**
 * Request password reset instructions via email.
 */
export async function requestPasswordReset(data: {
  email: string;
}): Promise<MessageResponse> {
  return apiFetch<MessageResponse>("/auth/request-password-reset", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/**
 * Set a new password using a verified password reset token.
 */
export async function resetPassword(data: {
  token: string;
  new_password: string;
}): Promise<MessageResponse> {
  return apiFetch<MessageResponse>("/auth/reset-password", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/**
 * Resend email verification link.
 */
export async function resendVerification(data: {
  email: string;
}): Promise<MessageResponse> {
  return apiFetch<MessageResponse>("/auth/resend-verification", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/**
 * Fetch all available credit purchase packages.
 */
export async function getBillingPackages(): Promise<CreditPackage[]> {
  return apiFetch<CreditPackage[]>("/billing/packages", {
    method: "GET",
  });
}

/**
 * Execute real ML inspection on an uploaded image file or Blob.
 *
 * @param image Image File or Blob to inspect
 * @param includeReasoning Whether to execute Gemini multimodal diagnostic reasoning
 * @param category Target product category (defaults to 'bottle')
 * @param signal Optional AbortSignal for request cancellation
 */
export async function predict(
  image: File | Blob,
  includeReasoning: boolean = true,
  category: string = "bottle",
  signal?: AbortSignal
): Promise<PredictResponse> {
  const formData = new FormData();
  // Name the file properly if it's a File or Blob
  const fileName = image instanceof File ? image.name : "inspection.png";
  formData.append("file", image, fileName);
  formData.append("include_reasoning", includeReasoning ? "true" : "false");
  formData.append("category", category);

  return apiFetch<PredictResponse>("/v1/predict", {
    method: "POST",
    body: formData,
    signal,
  });
}

/**
 * Run AD1 closed-set 15-category inspection via POST /v2/predict.
 * Sends ONLY image bytes (no ground-truth category, defect label, or fold hints).
 */
export async function predictV2(
  image: File | Blob,
  signal?: AbortSignal
): Promise<PredictV2Response> {
  const formData = new FormData();
  const fileName = image instanceof File ? image.name : "inspection.png";
  formData.append("file", image, fileName);

  return apiFetch<PredictV2Response>(V2_PREDICT_ENDPOINT, {
    method: "POST",
    body: formData,
    signal,
  });
}

/**
 * Run opt-in S0_58 single-product inspection via POST /v3/predict.
 * Requires an explicit user-supplied product_id from S0_58_ELIGIBLE_PRODUCTS.
 */
export interface PredictV3AutoResponse {
  prediction_id: string;
  status: "predicted" | "abstained" | string;
  abstain_reason?: string | null;
  detector_id: string;
  recipe_id: string;
  router_id: string;
  router_sha256_prefix: string;
  product_id: string | null;
  product_source: string;
  routing_confidence?: number | null;
  typing_status: string;
  score: number | null;
  threshold: number | null;
  signed_margin: number | null;
  decision: "anomaly" | "normal" | "abstained" | string;
  explanation_valid: boolean;
  explanation_validation_errors: string[];
  inspector_text: string;
  technical_evidence: TechnicalEvidenceV3 | null;
  overlay_mime?: string | null;
  anomaly_map_overlay?: string | null;
  display_region_label?: string | null;
  timings_ms: Record<string, number>;
  credits_consumed: number;
  credits_remaining: number;
  latency_ms: number;
}

export async function predictV3(
  image: File | Blob,
  productId: string,
  signal?: AbortSignal
): Promise<PredictV3Response> {
  const formData = new FormData();
  const fileName = image instanceof File ? image.name : "inspection.png";
  formData.append("file", image, fileName);
  formData.append("product_id", productId);

  return apiFetch<PredictV3Response>(V3_PREDICT_ENDPOINT, {
    method: "POST",
    body: formData,
    signal,
  });
}

/**
 * Run opt-in S0_58 automatic product routing + inspection via POST /v3/predict/auto.
 * Sends ONLY image bytes (never a product_id or ground-truth label).
 */
export async function predictV3Auto(
  image: File | Blob,
  signal?: AbortSignal
): Promise<PredictV3AutoResponse> {
  const formData = new FormData();
  const fileName = image instanceof File ? image.name : "inspection.png";
  formData.append("file", image, fileName);

  return apiFetch<PredictV3AutoResponse>(V3_AUTO_PREDICT_ENDPOINT, {
    method: "POST",
    body: formData,
    signal,
  });
}

/**
 * Retrieve paginated inspection history for the current user (newest first).
 *
 * @param page 1-indexed page number
 * @param pageSize Number of items per page (default 12)
 */
export async function listInspections(
  page: number = 1,
  pageSize: number = 12
): Promise<InspectionListResponse> {
  return apiFetch<InspectionListResponse>(
    `/inspections?page=${page}&page_size=${pageSize}`,
    {
      method: "GET",
    }
  );
}

/**
 * Retrieve full inspection details by ID, including all explainability overlays and diagnostic text.
 *
 * @param id UUID of the inspection
 */
export async function getInspection(id: string): Promise<InspectionDetail> {
  return apiFetch<InspectionDetail>(`/inspections/${id}`, {
    method: "GET",
  });
}

// --- API Keys Types & Endpoints ---

export interface APIKeyItem {
  id: string;
  key_prefix: string;
  label: string;
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
  is_active: boolean;
}

export interface CreatedAPIKeyResponse {
  message: string;
  id: string;
  raw_key: string;
  key_prefix: string;
  label: string;
  created_at: string;
}

export async function listApiKeys(): Promise<APIKeyItem[]> {
  return apiFetch<APIKeyItem[]>("/api-keys", {
    method: "GET",
  });
}

export async function createApiKey(label: string): Promise<CreatedAPIKeyResponse> {
  return apiFetch<CreatedAPIKeyResponse>("/api-keys", {
    method: "POST",
    body: JSON.stringify({ label }),
  });
}

export async function revokeApiKey(
  id: string
): Promise<{ message: string; id: string; revoked_at: string }> {
  return apiFetch<{ message: string; id: string; revoked_at: string }>(
    `/api-keys/${id}`,
    {
      method: "DELETE",
    }
  );
}

// --- User Credits & Transaction Types & Endpoints ---

export interface UserCreditBalanceResponse {
  user_id: string;
  email: string;
  credit_balance: number;
}

export interface CreditTransactionItem {
  id: string;
  amount: number;
  type: string;
  reference: string | null;
  created_at: string;
}

export interface UserCreditTransactionsResponse {
  items: CreditTransactionItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface CreateCheckoutSessionResponse {
  checkout_url: string;
  session_id: string;
  package_id: string;
  credit_amount: number;
}

export async function getUserCredits(): Promise<UserCreditBalanceResponse> {
  return apiFetch<UserCreditBalanceResponse>("/users/me/credits", {
    method: "GET",
  });
}

export async function getCreditTransactions(
  page: number = 1,
  pageSize: number = 20
): Promise<UserCreditTransactionsResponse> {
  return apiFetch<UserCreditTransactionsResponse>(
    `/users/me/credit-transactions?page=${page}&page_size=${pageSize}`,
    {
      method: "GET",
    }
  );
}

export async function createCheckoutSession(
  packageId: string
): Promise<CreateCheckoutSessionResponse> {
  return apiFetch<CreateCheckoutSessionResponse>("/billing/checkout-session", {
    method: "POST",
    body: JSON.stringify({ package_id: packageId }),
  });
}

// --- Usage Types & Endpoints ---

export interface EndpointBreakdown {
  endpoint: string;
  requests: number;
  credits_consumed: number;
}

export interface UsageSummary {
  total_requests_all_time: number;
  total_credits_consumed_all_time: number;
  total_requests_last_30_days: number;
  total_credits_consumed_last_30_days: number;
  breakdown_by_endpoint: EndpointBreakdown[];
}

export interface UsageLogItem {
  id: string;
  endpoint: string;
  credits_consumed: number;
  status: string;
  latency_ms: number;
  created_at: string;
  api_key_id: string | null;
}

export interface UserUsageResponse {
  summary: UsageSummary;
  total_logs: number;
  page: number;
  page_size: number;
  logs: UsageLogItem[];
}

export async function getUsage(
  page: number = 1,
  pageSize: number = 50
): Promise<UserUsageResponse> {
  return apiFetch<UserUsageResponse>(
    `/users/me/usage?page=${page}&page_size=${pageSize}`,
    {
      method: "GET",
    }
  );
}

// --- Admin Types & Endpoints ---

export interface AdminUserItem {
  id: string;
  email: string;
  role: "user" | "admin" | string;
  email_verified: boolean;
  created_at: string;
  credit_balance: number;
}

export interface AdjustCreditsResponse {
  message: string;
  user_id: string;
  email: string;
  adjusted_amount: number;
  new_balance: number;
  reference?: string;
}

export interface AdminUsageLogItem {
  id: string;
  user_id: string;
  endpoint: string;
  credits_consumed: number;
  status: string;
  latency_ms: number;
  created_at: string;
  api_key_id: string | null;
}

export interface AdminUsageResponse {
  summary: UsageSummary;
  total_logs: number;
  page: number;
  page_size: number;
  logs: AdminUsageLogItem[];
}

export async function listAllUsers(): Promise<AdminUserItem[]> {
  return apiFetch<AdminUserItem[]>("/admin/users", {
    method: "GET",
  });
}

export async function adjustUserCredits(
  userId: string,
  amount: number,
  reference?: string
): Promise<AdjustCreditsResponse> {
  return apiFetch<AdjustCreditsResponse>(`/admin/users/${userId}/credits`, {
    method: "POST",
    body: JSON.stringify({ amount, reference }),
  });
}

export async function getAdminUsage(
  page: number = 1,
  pageSize: number = 50,
  userId?: string
): Promise<AdminUsageResponse> {
  const query = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (userId) {
    query.set("user_id", userId);
  }
  return apiFetch<AdminUsageResponse>(`/admin/usage?${query.toString()}`, {
    method: "GET",
  });
}


