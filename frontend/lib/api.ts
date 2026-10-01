/**
 * DefectLens Typed API Client
 * Wraps native fetch with credentials: 'include' and automated CSRF token handling.
 */

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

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

