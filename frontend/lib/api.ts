// Typed client for the backend API. Mirrors backend/app/schemas.py.

export interface ColumnSummary {
  name: string;
  dtype: string;
  semantic_role: string;
  null_pct: number;
  cardinality: number;
  sample_values: unknown[];
}
export interface DatasetSummary {
  name: string;
  rows: number;
  columns: ColumnSummary[];
  cleaning_notes: string[];
}
export interface JoinEdge {
  left_file: string;
  left_column: string;
  right_file: string;
  right_column: string;
  confidence: number;
}
export interface UploadResponse {
  session_id: string;
  datasets: DatasetSummary[];
  joins: JoinEdge[];
}
export interface ChartPayload {
  type: "line" | "bar" | "pie" | "scatter" | "area";
  x: string;
  y: string[];
  title: string;
  data: Record<string, unknown>[];
}
export interface VerificationInfo {
  checks_run: string[];
  passed: boolean;
  issues: string[];
  llm_intent_check: boolean;
}
export interface QueryResponse {
  answer: string;
  chart: ChartPayload | null;
  response_type: "text" | "chart" | "both";
  generated_code: string;
  table: { columns: string[]; rows: Record<string, unknown>[]; row_count: number } | null;
  verification: VerificationInfo;
  from_cache: boolean;
  files_used: string[];
}

const BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function uploadFiles(files: File[]): Promise<UploadResponse> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  return handle<UploadResponse>(await fetch(`${BASE}/api/upload`, { method: "POST", body: form }));
}

export async function askQuestion(session_id: string, question: string): Promise<QueryResponse> {
  return handle<QueryResponse>(
    await fetch(`${BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id, question }),
    })
  );
}
