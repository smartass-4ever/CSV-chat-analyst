"use client";

import { useRef, useState } from "react";
import ChartView from "../components/ChartView";
import {
  askQuestion,
  uploadFiles,
  type QueryResponse,
  type UploadResponse,
} from "../lib/api";

type Msg =
  | { role: "user"; text: string }
  | { role: "assistant"; resp: QueryResponse };

export default function Page() {
  const [upload, setUpload] = useState<UploadResponse | null>(null);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  async function onFiles(list: FileList | null) {
    if (!list || list.length === 0) return;
    setUploading(true);
    setError("");
    try {
      const res = await uploadFiles(Array.from(list));
      setUpload(res);
      setMessages([]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  }

  async function onAsk() {
    const q = input.trim();
    if (!q || !upload || loading) return;
    setInput("");
    setError("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    setLoading(true);
    try {
      const resp = await askQuestion(upload.session_id, q);
      setMessages((m) => [...m, { role: "assistant", resp }]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <div className="header">
        <h1>CSV Chat Analyst</h1>
        <span className="tag">compute, don&apos;t retrieve — the LLM plans, pandas computes</span>
      </div>

      <div className="layout">
        {/* ── Sidebar: upload + data understanding ── */}
        <aside className="sidebar">
          <label className="dropzone">
            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              multiple
              onChange={(e) => onFiles(e.target.files)}
            />
            {uploading ? "Reading & profiling…" : "Upload one or more CSVs"}
          </label>

          {upload?.datasets.map((d) => (
            <div className="dataset" key={d.name}>
              <h3>{d.name}</h3>
              <div className="meta">{d.rows.toLocaleString()} rows · {d.columns.length} columns</div>
              {d.columns.map((c) => (
                <div className="col" key={c.name}>
                  <span className="name">{c.name}</span>
                  <span className="role">{c.semantic_role}</span>
                </div>
              ))}
              {d.cleaning_notes.length > 0 && (
                <div className="notes">
                  {d.cleaning_notes.slice(0, 4).map((n, i) => (
                    <div key={i}>· {n}</div>
                  ))}
                </div>
              )}
            </div>
          ))}

          {upload && upload.joins.length > 0 && (
            <div className="dataset">
              <h3>Relationships</h3>
              {upload.joins.map((j, i) => (
                <div className="join" key={i}>
                  {j.left_file}.{j.left_column} ↔ {j.right_file}.{j.right_column}
                </div>
              ))}
            </div>
          )}
        </aside>

        {/* ── Main: chat ── */}
        <main className="main">
          <div className="chat">
            {!upload && (
              <div className="empty">
                Upload CSVs on the left, then ask questions like{" "}
                <code>total revenue by region</code> or{" "}
                <code>compare each region&apos;s revenue to its target</code>.
                <br />
                Answers are computed with real pandas — exact, not approximated.
              </div>
            )}
            {upload && messages.length === 0 && (
              <div className="empty">
                Ready. Try <code>show the monthly revenue trend</code>, then a follow-up like{" "}
                <code>now break it down by product</code>.
              </div>
            )}

            {messages.map((m, i) =>
              m.role === "user" ? (
                <div className="msg user" key={i}>{m.text}</div>
              ) : (
                <AssistantMessage key={i} resp={m.resp} />
              )
            )}

            {loading && <div className="spinner">Planning &amp; computing…</div>}
            {error && <div className="error">{error}</div>}
          </div>

          <div className="composer">
            <input
              placeholder={upload ? "Ask a question about your data…" : "Upload a CSV first"}
              value={input}
              disabled={!upload}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && onAsk()}
            />
            <button onClick={onAsk} disabled={!upload || loading || !input.trim()}>
              Ask
            </button>
          </div>
        </main>
      </div>
    </div>
  );
}

function AssistantMessage({ resp }: { resp: QueryResponse }) {
  const [showCode, setShowCode] = useState(false);
  const v = resp.verification;
  return (
    <div className="msg assistant">
      <div className="bubble">
        <div className="answer">{resp.answer}</div>

        {resp.chart && <ChartView chart={resp.chart} />}

        {resp.table && resp.response_type === "text" && (
          <ResultTable columns={resp.table.columns} rows={resp.table.rows} total={resp.table.row_count} />
        )}

        <div className="meta-row">
          <span className={`badge ${v.passed ? "ok" : "warn"}`}>
            {v.passed ? "✓ verified" : "⚠ check"}
          </span>
          {v.llm_intent_check && <span className="badge">intent-checked</span>}
          {resp.from_cache && <span className="badge cache">plan cached</span>}
          {resp.files_used.length > 0 && (
            <span className="badge">{resp.files_used.join(", ")}</span>
          )}
        </div>

        {v.issues.length > 0 && (
          <div className="notes">{v.issues.map((s, i) => <div key={i}>⚠ {s}</div>)}</div>
        )}

        <div className="code-toggle" onClick={() => setShowCode((s) => !s)}>
          {showCode ? "▾ hide generated analysis" : "▸ show generated analysis"}
        </div>
        {showCode && <pre className="code">{resp.generated_code}</pre>}
      </div>
    </div>
  );
}

function ResultTable({
  columns,
  rows,
  total,
}: {
  columns: string[];
  rows: Record<string, unknown>[];
  total: number;
}) {
  const shown = rows.slice(0, 12);
  return (
    <>
      <table className="result">
        <thead>
          <tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {shown.map((r, i) => (
            <tr key={i}>
              {columns.map((c) => <td key={c}>{String(r[c] ?? "")}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {total > shown.length && <div className="notes">Showing {shown.length} of {total} rows.</div>}
    </>
  );
}
