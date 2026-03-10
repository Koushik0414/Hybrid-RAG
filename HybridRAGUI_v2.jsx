import { useState, useEffect, useRef, useCallback } from "react";

// ── CONFIG ─────────────────────────────────────────────────────────────────
const API_BASE = "http://localhost:8000";

// ── DEMO MODE (when backend offline) ──────────────────────────────────────
const DEMO_DOCS = [
  { id: "ncert_bio", source: "NCERT-Class-11-Biology.pdf", content: "The cell is the basic structural and functional unit of life. All living organisms are composed of cells. Cells were first discovered by Robert Hooke in 1665. The cell theory states that all living things are made of cells, and cells come from pre-existing cells. Prokaryotic cells lack a membrane-bound nucleus, while eukaryotic cells have a well-defined nucleus enclosed by a nuclear membrane." },
  { id: "ncert_bio2", source: "NCERT-Class-11-Biology.pdf", content: "Photosynthesis is the process by which green plants and other organisms convert light energy into chemical energy. This process occurs in the chloroplasts. The overall equation is: 6CO2 + 6H2O + light energy → C6H12O6 + 6O2. Chlorophyll is the primary pigment responsible for absorbing light energy." },
  { id: "ncert_bio3", source: "NCERT-Class-11-Biology.pdf", content: "Mitosis is a type of cell division that results in two daughter cells with the same number of chromosomes as the parent cell. It has four stages: prophase, metaphase, anaphase, and telophase. Meiosis, on the other hand, produces four haploid cells and is responsible for sexual reproduction." },
];

function simulateQuery(query) {
  const q = query.toLowerCase();
  const scored = DEMO_DOCS.map(doc => {
    const words = q.split(" ");
    const hits = words.filter(w => doc.content.toLowerCase().includes(w)).length;
    return { ...doc, score: hits / words.length, norm_score: hits / words.length };
  }).sort((a, b) => b.score - a.score);

  const top = scored[0];
  return {
    query,
    answer: top.score > 0
      ? `[Demo Mode — Backend Offline]\n\nBased on ${top.source}:\n\n${top.content.slice(0, 300)}...`
      : "No relevant information found in the uploaded documents.",
    sources: [top.source],
    retrieved_chunks: scored.slice(0, 3).map(d => ({ doc_id: d.id, content: d.content.slice(0, 300), source: d.source, score: d.score })),
    dense_results:  scored.map(d => ({ ...d, doc_id: d.id })),
    sparse_results: [...scored].reverse().map(d => ({ ...d, doc_id: d.id })),
    hybrid_results: scored.map(d => ({ ...d, doc_id: d.id })),
    stage_metrics: [
      { stage: "Dense Retrieval (FAISS)", latency_ms: 12.4,  memory_mb: 0.42 },
      { stage: "Sparse Retrieval (BM25)", latency_ms: 3.1,   memory_mb: 0.18 },
      { stage: "RRF Fusion",              latency_ms: 0.8,   memory_mb: 0.04 },
      { stage: "CrossEncoder Reranking",  latency_ms: 18.3,  memory_mb: 0.21 },
      { stage: "LLM Generation",          latency_ms: 24.6,  memory_mb: 0.09 },
    ],
    eval_metrics: {
      k: 5,
      dense:  { precision_5: 0.6, recall_5: 0.75, f1_5: 0.667, ndcg_5: 0.712, mrr: 1.0, hit_rate_5: 1.0 },
      sparse: { precision_5: 0.4, recall_5: 0.50, f1_5: 0.444, ndcg_5: 0.521, mrr: 0.5, hit_rate_5: 1.0 },
      hybrid: { precision_5: 0.8, recall_5: 0.85, f1_5: 0.824, ndcg_5: 0.891, mrr: 1.0, hit_rate_5: 1.0 },
    },
    dataset_info: {
      total_chunks: 42, total_documents: 1, embedding_model: "all-MiniLM-L6-v2",
      faiss_type: "IndexFlatIP", chunk_size: 150, chunk_overlap: 20,
      bm25: "BM25Okapi", llm_provider: "mock",
    },
    total_ms: 59.2,
  };
}

// ── SUGGESTED QUERIES ──────────────────────────────────────────────────────
const SUGGESTED = [
  "Explain the process of photosynthesis",
  "What is cell theory?",
  "Describe the stages of mitosis",
  "What is the role of chlorophyll?",
  "Explain DNA structure",
  "What are prokaryotic cells?",
];

// ── PALETTE ────────────────────────────────────────────────────────────────
const C = {
  bg:       "#0b0f14",
  surface:  "#111820",
  border:   "rgba(255,255,255,0.07)",
  borderHi: "rgba(31,111,235,0.4)",
  text:     "#cdd9e5",
  muted:    "#768390",
  dim:      "#444c56",
  blue:     "#1f6feb",
  accent:   "#58a6ff",
  green:    "#3fb950",
  yellow:   "#d29922",
  purple:   "#a371f7",
  red:      "#f85149",
};

// ── ICONS ──────────────────────────────────────────────────────────────────
const I = {
  search:   <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>,
  send:     <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>,
  cpu:      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="2" x2="9" y2="4"/><line x1="15" y1="2" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="22"/><line x1="15" y1="20" x2="15" y2="22"/><line x1="20" y1="9" x2="22" y2="9"/><line x1="20" y1="14" x2="22" y2="14"/><line x1="2" y1="9" x2="4" y2="9"/><line x1="2" y1="14" x2="4" y2="14"/></svg>,
  layers:   <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>,
  award:    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>,
  clock:    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>,
  file:     <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>,
  db:       <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>,
  upload:   <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/></svg>,
  check:    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3"><polyline points="20 6 9 17 4 12"/></svg>,
  x:        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>,
  flow:     <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M17 12h-5v4l-4-4 4-4v4h5z"/><path d="M3 3h18v18H3z" strokeDasharray="2"/></svg>,
};

// ── SMALL COMPONENTS ──────────────────────────────────────────────────────

function Tag({ children, color = C.accent }) {
  return (
    <span style={{
      fontSize: 10, padding: "2px 7px", borderRadius: 4, fontWeight: 600,
      background: color + "18", border: `1px solid ${color}44`, color,
    }}>{children}</span>
  );
}

function ScoreBar({ score = 0, color = C.accent, height = 5 }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1 }}>
      <div style={{ flex: 1, height, background: "rgba(255,255,255,0.05)", borderRadius: 99 }}>
        <div style={{
          width: `${Math.min(score * 100, 100)}%`, height: "100%",
          background: `linear-gradient(90deg, ${color}88, ${color})`,
          borderRadius: 99, transition: "width 0.7s ease",
        }} />
      </div>
      <span style={{ fontSize: 10, color: C.muted, fontFamily: "monospace", minWidth: 38, textAlign: "right" }}>
        {score.toFixed(3)}
      </span>
    </div>
  );
}

function Gauge({ label, value, color }) {
  const r = 20, circ = 2 * Math.PI * r;
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 2 }}>
      <div style={{ position: "relative", width: 56, height: 56 }}>
        <svg width={56} height={56} style={{ transform: "rotate(-90deg)" }}>
          <circle cx={28} cy={28} r={r} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={4} />
          <circle cx={28} cy={28} r={r} fill="none" stroke={color} strokeWidth={4}
            strokeDasharray={circ} strokeDashoffset={circ * (1 - Math.min(value, 1))}
            strokeLinecap="round" style={{ transition: "stroke-dashoffset 1s ease" }} />
        </svg>
        <div style={{
          position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 11, fontWeight: 700, color, fontFamily: "monospace"
        }}>{Math.round(value * 100)}%</div>
      </div>
      <span style={{ fontSize: 9, color: C.dim, textTransform: "uppercase", letterSpacing: "0.06em" }}>{label}</span>
    </div>
  );
}

function Spinner() {
  return (
    <div style={{
      width: 16, height: 16, border: `2px solid rgba(255,255,255,0.15)`,
      borderTopColor: C.accent, borderRadius: "50%",
      animation: "spin 0.7s linear infinite"
    }} />
  );
}

function PipelineNode({ label, sub, color, active, done }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4, flex: 1 }}>
      <div style={{
        width: 36, height: 36, borderRadius: 8,
        border: `2px solid ${done ? color : active ? color + "88" : "rgba(255,255,255,0.1)"}`,
        background: done ? color + "20" : active ? color + "10" : "transparent",
        display: "flex", alignItems: "center", justifyContent: "center",
        transition: "all 0.3s ease",
      }}>
        {done ? <span style={{ color }}>{I.check}</span> :
         active ? <Spinner /> :
         <div style={{ width: 8, height: 8, borderRadius: "50%", background: "rgba(255,255,255,0.12)" }} />}
      </div>
      <span style={{ fontSize: 10, color: done || active ? C.text : C.dim, textAlign: "center", fontWeight: done ? 600 : 400 }}>{label}</span>
      {sub && <span style={{ fontSize: 9, color: C.dim }}>{sub}</span>}
    </div>
  );
}

function PipelineViz({ activeStage }) {
  const stages = [
    { label: "Query", sub: "Input",          key: 0 },
    { label: "Dense", sub: "FAISS Search",   key: 1 },
    { label: "Sparse", sub: "BM25 Search",   key: 2 },
    { label: "Fusion", sub: "RRF Merge",     key: 3 },
    { label: "Rerank", sub: "CrossEncoder",  key: 4 },
    { label: "Answer", sub: "LLM Generate",  key: 5 },
  ];
  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 10, padding: "14px 20px",
    }}>
      <div style={{ fontSize: 11, color: C.muted, marginBottom: 14, textTransform: "uppercase", letterSpacing: "0.08em" }}>
        Pipeline Flow
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 0 }}>
        {stages.map((s, i) => (
          <div key={s.key} style={{ display: "flex", alignItems: "center", flex: 1 }}>
            <PipelineNode label={s.label} sub={s.sub} color={C.accent}
              active={activeStage === i} done={activeStage > i || activeStage === 99} />
            {i < stages.length - 1 && (
              <div style={{
                width: 20, height: 1, flexShrink: 0,
                background: activeStage > i ? C.accent + "88" : "rgba(255,255,255,0.08)",
                transition: "background 0.3s ease"
              }} />
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

// ── CHUNK CARD ─────────────────────────────────────────────────────────────
function ChunkCard({ chunk, rank, color = C.accent, highlight }) {
  const [open, setOpen] = useState(false);
  return (
    <div onClick={() => setOpen(!open)} style={{
      background: highlight ? `${color}08` : "rgba(255,255,255,0.015)",
      border: `1px solid ${highlight ? color + "33" : C.border}`,
      borderRadius: 8, padding: "10px 12px", cursor: "pointer",
      transition: "all 0.15s ease",
    }}>
      <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
        <div style={{
          minWidth: 22, height: 22, borderRadius: "50%", display: "flex",
          alignItems: "center", justifyContent: "center", fontSize: 11, fontWeight: 700,
          background: highlight ? color + "20" : "rgba(255,255,255,0.05)",
          color: highlight ? color : C.dim,
        }}>{rank}</div>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <Tag color={color}>{chunk.source?.split(".").slice(-1)[0].toUpperCase()}</Tag>
            <span style={{ fontSize: 11, color: C.muted, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }}>
              {chunk.source}
            </span>
          </div>
          <p style={{
            margin: 0, fontSize: 11, color: "#8b9bb4", lineHeight: 1.6,
            display: open ? "block" : "-webkit-box",
            WebkitLineClamp: 2, WebkitBoxOrient: "vertical",
            overflow: open ? "visible" : "hidden"
          }}>{chunk.content}</p>
        </div>
        <div style={{ textAlign: "right", minWidth: 44 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: highlight ? color : C.dim, fontFamily: "monospace" }}>
            {(chunk.norm_score ?? chunk.score ?? 0).toFixed(3)}
          </div>
          <div style={{ fontSize: 10, color: C.dim, marginTop: 2 }}>{open ? "▲" : "▼"}</div>
        </div>
      </div>
    </div>
  );
}

// ── METRICS TABLE ──────────────────────────────────────────────────────────
function MetricsTable({ evalMetrics }) {
  if (!evalMetrics) return null;
  const k = evalMetrics.k || 5;
  const rows = [
    { label: `Precision@${k}`, key: `precision_${k}` },
    { label: `Recall@${k}`,    key: `recall_${k}` },
    { label: `F1@${k}`,        key: `f1_${k}` },
    { label: `NDCG@${k}`,      key: `ndcg_${k}` },
    { label: "MRR",            key: "mrr" },
    { label: `HitRate@${k}`,   key: `hit_rate_${k}` },
  ];
  const cols = [
    { key: "dense",  label: "Dense",  color: C.accent },
    { key: "sparse", label: "Sparse", color: C.yellow },
    { key: "hybrid", label: "Hybrid", color: C.green },
  ];
  return (
    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
      <thead>
        <tr>
          <th style={{ textAlign: "left", padding: "7px 10px", color: C.dim, fontWeight: 500, borderBottom: `1px solid ${C.border}` }}>Metric</th>
          {cols.map(c => (
            <th key={c.key} style={{ textAlign: "center", padding: "7px 10px", color: c.color, fontWeight: 600, borderBottom: `1px solid ${C.border}` }}>{c.label}</th>
          ))}
          <th style={{ textAlign: "center", padding: "7px 10px", color: C.dim, fontWeight: 500, borderBottom: `1px solid ${C.border}` }}>Winner</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row, ri) => {
          const vals = cols.map(c => evalMetrics[c.key]?.[row.key] ?? 0);
          const maxVal = Math.max(...vals);
          const winIdx = vals.indexOf(maxVal);
          return (
            <tr key={row.key} style={{ background: ri % 2 === 0 ? "rgba(255,255,255,0.01)" : "transparent" }}>
              <td style={{ padding: "7px 10px", color: C.muted, fontSize: 11 }}>{row.label}</td>
              {cols.map((c, ci) => (
                <td key={c.key} style={{ padding: "7px 10px", textAlign: "center" }}>
                  <span style={{
                    fontFamily: "monospace", fontSize: 12,
                    color: ci === winIdx ? c.color : C.dim,
                    fontWeight: ci === winIdx ? 700 : 400,
                  }}>{(evalMetrics[c.key]?.[row.key] ?? 0).toFixed(4)}</span>
                </td>
              ))}
              <td style={{ padding: "7px 10px", textAlign: "center" }}>
                <Tag color={cols[winIdx].color}>{cols[winIdx].label}</Tag>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

// ── TIMING CHART ───────────────────────────────────────────────────────────
function TimingChart({ stageMetrics }) {
  if (!stageMetrics?.length) return null;
  const total = stageMetrics.reduce((s, m) => s + m.latency_ms, 0);
  const maxVal = Math.max(...stageMetrics.map(m => m.latency_ms));
  const colors = [C.accent, C.yellow, C.green, C.purple, "#f47067"];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {stageMetrics.map((m, i) => (
        <div key={m.stage} style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 140, fontSize: 11, color: C.muted, textAlign: "right", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{m.stage}</div>
          <div style={{ flex: 1, height: 22, background: "rgba(255,255,255,0.04)", borderRadius: 4, overflow: "hidden" }}>
            <div style={{
              width: `${(m.latency_ms / maxVal) * 100}%`, minWidth: 2,
              height: "100%", background: `linear-gradient(90deg, ${colors[i]}55, ${colors[i]})`,
              borderRadius: 4, display: "flex", alignItems: "center", paddingLeft: 8,
              transition: "width 0.8s ease",
            }}>
              <span style={{ fontSize: 10, color: "#fff", fontFamily: "monospace", whiteSpace: "nowrap" }}>
                {m.latency_ms.toFixed(2)}ms
              </span>
            </div>
          </div>
        </div>
      ))}
      <div style={{
        marginTop: 4, paddingTop: 8, borderTop: `1px solid ${C.border}`,
        display: "flex", justifyContent: "space-between", fontSize: 11, color: C.dim
      }}>
        <span>Total pipeline latency</span>
        <span style={{ color: C.accent, fontFamily: "monospace", fontWeight: 700 }}>{total.toFixed(2)}ms</span>
      </div>
    </div>
  );
}

// ── DATASET INFO ───────────────────────────────────────────────────────────
function DatasetPanel({ info, docs }) {
  if (!info) return null;
  const stats = [
    { label: "Total Chunks",    val: info.total_chunks,     color: C.accent },
    { label: "Documents",       val: info.total_documents,  color: C.green },
    { label: "Chunk Size",      val: info.chunk_size + "w", color: C.yellow },
    { label: "Overlap",         val: info.chunk_overlap + "w", color: C.purple },
  ];
  const tech = [
    { label: "Embedding Model", val: info.embedding_model },
    { label: "Vector Index",    val: info.faiss_type },
    { label: "Sparse Index",    val: info.bm25 },
    { label: "LLM Provider",    val: info.llm_provider },
  ];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
        {stats.map(s => (
          <div key={s.label} style={{
            background: C.surface, border: `1px solid ${C.border}`,
            borderRadius: 8, padding: "12px 14px", textAlign: "center"
          }}>
            <div style={{ fontSize: 22, fontWeight: 700, color: s.color, fontFamily: "monospace" }}>{s.val}</div>
            <div style={{ fontSize: 11, color: C.dim, marginTop: 2 }}>{s.label}</div>
          </div>
        ))}
      </div>
      <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 8, padding: "12px 14px" }}>
        <div style={{ fontSize: 11, color: C.dim, marginBottom: 10, textTransform: "uppercase", letterSpacing: "0.06em" }}>Technology Stack</div>
        {tech.map(t => (
          <div key={t.label} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: `1px solid rgba(255,255,255,0.04)` }}>
            <span style={{ fontSize: 11, color: C.muted }}>{t.label}</span>
            <span style={{ fontSize: 11, color: C.text, fontFamily: "monospace", fontWeight: 600 }}>{t.val}</span>
          </div>
        ))}
      </div>
      {docs?.length > 0 && (
        <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 8, padding: "12px 14px" }}>
          <div style={{ fontSize: 11, color: C.dim, marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.06em" }}>Indexed Files</div>
          {docs.map(d => (
            <div key={d} style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 0" }}>
              <span style={{ color: C.green, flexShrink: 0 }}>{I.check}</span>
              <span style={{ fontSize: 11, color: C.muted, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{d}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── TAB BAR ────────────────────────────────────────────────────────────────
function TabBar({ tabs, active, onChange }) {
  return (
    <div style={{
      display: "flex", gap: 2, background: "rgba(255,255,255,0.03)",
      borderRadius: 8, padding: 3, width: "fit-content", marginBottom: 14,
    }}>
      {tabs.map(tab => (
        <button key={tab.id} onClick={() => onChange(tab.id)} style={{
          display: "flex", alignItems: "center", gap: 6, padding: "7px 14px",
          borderRadius: 6, border: "none", cursor: "pointer", fontSize: 12,
          fontWeight: active === tab.id ? 600 : 400,
          background: active === tab.id ? `${C.blue}22` : "transparent",
          color: active === tab.id ? C.accent : C.muted,
          transition: "all 0.15s ease",
        }}>
          <span style={{ opacity: 0.8 }}>{tab.icon}</span>
          {tab.label}
        </button>
      ))}
    </div>
  );
}

// ── MAIN APP ───────────────────────────────────────────────────────────────
export default function HybridRAGUI() {
  const [query, setQuery]           = useState("");
  const [result, setResult]         = useState(null);
  const [loading, setLoading]       = useState(false);
  const [activeStage, setActiveStage] = useState(-1);
  const [tab, setTab]               = useState("evidence");
  const [status, setStatus]         = useState(null);
  const [history, setHistory]       = useState([]);
  const [backendOk, setBackendOk]   = useState(null);
  const [uploading, setUploading]   = useState(false);
  const [uploadMsg, setUploadMsg]   = useState("");
  const [totalQueries, setTotalQueries] = useState(0);
  const [avgMs, setAvgMs]           = useState(0);
  const fileRef = useRef(null);
  const inputRef = useRef(null);

  // ── Check backend on mount ──
  useEffect(() => {
    fetch(`${API_BASE}/status`, { signal: AbortSignal.timeout(2000) })
      .then(r => r.json())
      .then(data => { setStatus(data); setBackendOk(true); })
      .catch(() => setBackendOk(false));
  }, []);

  // ── Run query ──
  const runQuery = useCallback(async (q = query) => {
    if (!q.trim() || loading) return;
    setLoading(true);
    setActiveStage(0);
    setTab("evidence");
    setResult(null);

    // Animate pipeline stages
    const stageDelay = backendOk ? 0 : 300;
    for (let i = 0; i <= 5; i++) {
      if (!backendOk) await new Promise(r => setTimeout(r, stageDelay));
      setActiveStage(i);
    }

    try {
      let data;
      if (backendOk) {
        const res = await fetch(`${API_BASE}/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: q.trim() }),
        });
        if (!res.ok) throw new Error(await res.text());
        data = await res.json();
      } else {
        await new Promise(r => setTimeout(r, 800));
        data = simulateQuery(q.trim());
      }
      setResult(data);
      setActiveStage(99);
      const n = totalQueries + 1;
      setAvgMs(prev => (prev * totalQueries + data.total_ms) / n);
      setTotalQueries(n);
      setHistory(prev => [{ query: q.trim(), ms: data.total_ms }, ...prev.slice(0, 14)]);
    } catch (err) {
      setResult({ error: err.message });
      setActiveStage(-1);
    }
    setLoading(false);
  }, [query, loading, backendOk, totalQueries]);

  // ── File upload ──
  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadMsg("Uploading and indexing...");
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: form });
      const data = await res.json();
      setUploadMsg(`✔ Indexed ${data.total_chunks} chunks from ${data.filename}`);
      const st = await fetch(`${API_BASE}/status`).then(r => r.json());
      setStatus(st);
    } catch {
      setUploadMsg("✘ Upload failed. Is the backend running?");
    }
    setUploading(false);
    setTimeout(() => setUploadMsg(""), 4000);
  };

  const totalMs = result?.stage_metrics?.reduce((s, m) => s + m.latency_ms, 0) ?? 0;

  const TABS = [
    { id: "evidence", label: "Retrieval Evidence", icon: I.file },
    { id: "compare",  label: "Retriever Comparison", icon: I.layers },
    { id: "metrics",  label: "Eval Metrics", icon: I.award },
    { id: "perf",     label: "Performance", icon: I.cpu },
    { id: "dataset",  label: "Dataset Info", icon: I.db },
  ];

  return (
    <div style={{
      minHeight: "100vh", background: C.bg, color: C.text,
      fontFamily: "'IBM Plex Sans', 'Segoe UI', sans-serif",
      backgroundImage: "radial-gradient(ellipse 60% 40% at 50% 0%, rgba(31,111,235,0.08), transparent)",
    }}>

      {/* ── Header ── */}
      <header style={{
        borderBottom: `1px solid ${C.border}`, background: "rgba(11,15,20,0.95)",
        backdropFilter: "blur(12px)", position: "sticky", top: 0, zIndex: 100,
        padding: "0 24px", display: "flex", alignItems: "center", height: 54, gap: 16,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            width: 30, height: 30, borderRadius: 7, display: "flex", alignItems: "center", justifyContent: "center",
            background: `linear-gradient(135deg, ${C.blue}, ${C.accent})`,
          }}>{I.layers}</div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 14, letterSpacing: "-0.02em" }}>HybridRAG</div>
            <div style={{ fontSize: 10, color: C.dim }}>Domain-Specific Knowledge Retrieval</div>
          </div>
          <Tag color={backendOk ? C.green : C.yellow}>{backendOk ? "Live" : backendOk === false ? "Demo" : "..."}</Tag>
        </div>

        <div style={{ flex: 1 }} />

        {/* Header stats */}
        {[
          { label: "Queries", val: totalQueries },
          { label: "Avg Latency", val: avgMs > 0 ? `${avgMs.toFixed(0)}ms` : "—" },
          { label: "Chunks", val: status?.num_chunks ?? "—" },
          { label: "Documents", val: status?.num_documents ?? "—" },
        ].map(s => (
          <div key={s.label} style={{ textAlign: "center", minWidth: 56 }}>
            <div style={{ fontSize: 15, fontWeight: 700, color: C.accent, fontFamily: "monospace" }}>{s.val}</div>
            <div style={{ fontSize: 9, color: C.dim, textTransform: "uppercase", letterSpacing: "0.06em" }}>{s.label}</div>
          </div>
        ))}

        {/* Upload button */}
        <button onClick={() => fileRef.current?.click()} disabled={uploading || !backendOk} style={{
          display: "flex", alignItems: "center", gap: 6,
          padding: "7px 14px", borderRadius: 7, border: `1px solid ${C.border}`,
          background: "rgba(255,255,255,0.03)", cursor: backendOk ? "pointer" : "not-allowed",
          fontSize: 12, color: backendOk ? C.text : C.dim, transition: "all 0.15s",
        }}
          onMouseEnter={e => backendOk && (e.currentTarget.style.borderColor = C.accent + "88")}
          onMouseLeave={e => (e.currentTarget.style.borderColor = C.border)}
        >
          {uploading ? <Spinner /> : I.upload}
          Upload PDF
        </button>
        <input ref={fileRef} type="file" accept=".pdf,.txt,.docx,.md" style={{ display: "none" }} onChange={handleUpload} />
      </header>

      {/* Upload feedback */}
      {uploadMsg && (
        <div style={{
          background: uploadMsg.startsWith("✔") ? C.green + "15" : "#f8514918",
          border: `1px solid ${uploadMsg.startsWith("✔") ? C.green + "44" : "#f8514944"}`,
          borderRadius: 0, padding: "8px 24px", fontSize: 12,
          color: uploadMsg.startsWith("✔") ? C.green : C.red, textAlign: "center",
        }}>{uploadMsg}</div>
      )}

      <div style={{ maxWidth: 1400, margin: "0 auto", padding: "20px 20px" }}>

        {/* ── Search bar ── */}
        <div style={{ marginBottom: 20 }}>
          <div style={{
            display: "flex", gap: 10, alignItems: "center",
            background: C.surface, border: `1px solid ${C.border}`,
            borderRadius: 12, padding: "4px 4px 4px 18px",
            transition: "border-color 0.2s",
          }}
            onFocus={() => {}} // handled via input below
          >
            <span style={{ color: C.dim }}>{I.search}</span>
            <input
              ref={inputRef}
              value={query}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={e => e.key === "Enter" && runQuery()}
              placeholder="Ask a question about your documents..."
              style={{
                flex: 1, background: "none", border: "none", outline: "none",
                fontSize: 15, color: C.text, padding: "10px 0", caretColor: C.accent,
              }}
            />
            {query && (
              <button onClick={() => setQuery("")} style={{ background: "none", border: "none", cursor: "pointer", color: C.dim, padding: 4 }}>
                {I.x}
              </button>
            )}
            <button onClick={() => runQuery()} disabled={loading || !query.trim()} style={{
              display: "flex", alignItems: "center", gap: 7,
              padding: "10px 22px", borderRadius: 9, border: "none",
              background: loading || !query.trim() ? "rgba(31,111,235,0.3)" : `linear-gradient(135deg, ${C.blue}, #388bfd)`,
              color: "#fff", fontWeight: 600, fontSize: 13, cursor: !query.trim() ? "not-allowed" : loading ? "wait" : "pointer",
              transition: "all 0.2s", minWidth: 100,
            }}>
              {loading ? <Spinner /> : I.send}
              {loading ? "Searching" : "Search"}
            </button>
          </div>

          {/* Suggestions */}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
            <span style={{ fontSize: 11, color: C.dim, alignSelf: "center" }}>Try:</span>
            {SUGGESTED.map(s => (
              <button key={s} onClick={() => { setQuery(s); runQuery(s); }} style={{
                background: "rgba(255,255,255,0.02)", border: `1px solid ${C.border}`,
                borderRadius: 99, padding: "4px 12px", fontSize: 11, color: C.muted,
                cursor: "pointer", transition: "all 0.15s",
              }}
                onMouseEnter={e => { e.currentTarget.style.borderColor = C.accent + "66"; e.currentTarget.style.color = C.text; }}
                onMouseLeave={e => { e.currentTarget.style.borderColor = C.border; e.currentTarget.style.color = C.muted; }}
              >{s}</button>
            ))}
          </div>
        </div>

        {/* ── Main Layout ── */}
        <div style={{ display: "grid", gridTemplateColumns: "230px 1fr", gap: 16, alignItems: "start" }}>

          {/* ── Left sidebar ── */}
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>

            {/* History */}
            <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 14 }}>
              <div style={{ fontSize: 10, color: C.dim, marginBottom: 10, textTransform: "uppercase", letterSpacing: "0.08em" }}>{I.clock} Query History</div>
              {history.length === 0
                ? <div style={{ fontSize: 11, color: C.dim, textAlign: "center", padding: "12px 0" }}>No queries yet</div>
                : history.map((h, i) => (
                  <div key={i} onClick={() => { setQuery(h.query); runQuery(h.query); }}
                    style={{ padding: "6px 0", borderBottom: `1px solid rgba(255,255,255,0.04)`, cursor: "pointer" }}>
                    <div style={{ fontSize: 11, color: C.muted, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                      onMouseEnter={e => e.target.style.color = C.text}
                      onMouseLeave={e => e.target.style.color = C.muted}
                    >{h.query}</div>
                    <div style={{ fontSize: 10, color: C.dim, marginTop: 1 }}>{h.ms.toFixed(1)}ms</div>
                  </div>
                ))}
            </div>

            {/* Dataset quick stats (sidebar) */}
            {result?.dataset_info && (
              <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 10, color: C.dim, marginBottom: 10, textTransform: "uppercase", letterSpacing: "0.08em" }}>{I.db} Index Info</div>
                {[
                  { k: "Chunks",    v: result.dataset_info.total_chunks },
                  { k: "Docs",      v: result.dataset_info.total_documents },
                  { k: "Index",     v: result.dataset_info.faiss_type },
                  { k: "BM25",      v: result.dataset_info.bm25 },
                  { k: "Provider",  v: result.dataset_info.llm_provider },
                ].map(row => (
                  <div key={row.k} style={{ display: "flex", justifyContent: "space-between", padding: "4px 0", fontSize: 11 }}>
                    <span style={{ color: C.dim }}>{row.k}</span>
                    <span style={{ color: C.text, fontFamily: "monospace", fontWeight: 600 }}>{row.v}</span>
                  </div>
                ))}
              </div>
            )}

            {/* Documents in index */}
            {status?.documents?.length > 0 && (
              <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 14 }}>
                <div style={{ fontSize: 10, color: C.dim, marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.08em" }}>Indexed Files</div>
                {status.documents.map(d => (
                  <div key={d} style={{ display: "flex", alignItems: "center", gap: 6, padding: "4px 0", fontSize: 11, color: C.muted }}>
                    <span style={{ color: C.green, flexShrink: 0 }}>{I.check}</span>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{d}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* ── Main content ── */}
          <div>

            {/* Pipeline visualizer */}
            <div style={{ marginBottom: 16 }}>
              <PipelineViz activeStage={loading ? activeStage : result ? 99 : -1} />
            </div>

            {/* Empty state */}
            {!result && !loading && (
              <div style={{ textAlign: "center", padding: "60px 20px" }}>
                <div style={{
                  width: 60, height: 60, borderRadius: 14, margin: "0 auto 16px",
                  background: `${C.blue}12`, border: `1px solid ${C.blue}33`,
                  display: "flex", alignItems: "center", justifyContent: "center", fontSize: 28,
                }}>🔬</div>
                <div style={{ fontSize: 18, fontWeight: 700, color: C.muted, marginBottom: 8 }}>
                  Hybrid RAG Ready
                </div>
                <div style={{ fontSize: 13, color: C.dim, maxWidth: 400, margin: "0 auto" }}>
                  FAISS Dense + BM25 Sparse + RRF Fusion + CrossEncoder Reranking
                </div>
                {backendOk === false && (
                  <div style={{
                    marginTop: 20, padding: "12px 16px", borderRadius: 8,
                    background: `${C.yellow}10`, border: `1px solid ${C.yellow}33`,
                    fontSize: 12, color: C.yellow, maxWidth: 420, margin: "16px auto 0",
                  }}>
                    ⚠ Backend offline — running in demo mode.<br />
                    Start with: <code style={{ fontFamily: "monospace" }}>uvicorn api:app --reload --port 8000</code>
                  </div>
                )}
              </div>
            )}

            {/* Results */}
            {result && !loading && (
              <div>
                {/* Answer card */}
                <div style={{
                  background: `${C.blue}0a`, border: `1px solid ${C.blue}33`,
                  borderRadius: 12, padding: "16px 20px", marginBottom: 16,
                }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
                    <span style={{ fontSize: 16 }}>🤖</span>
                    <span style={{ fontSize: 11, color: C.accent, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      Generated Answer
                    </span>
                    <div style={{ flex: 1 }} />
                    <Tag color={C.green}>{totalMs.toFixed(1)}ms</Tag>
                    {result.sources?.map(s => <Tag key={s} color={C.yellow}>{s.split(".")[0].slice(0, 20)}</Tag>)}
                  </div>
                  <p style={{
                    margin: 0, fontSize: 13, color: "#9bb8d6", lineHeight: 1.75,
                    whiteSpace: "pre-wrap",
                  }}>{result.answer}</p>
                </div>

                {/* Top retrieved context */}
                {result.retrieved_chunks?.length > 0 && (
                  <div style={{
                    background: `${C.green}08`, border: `1px solid ${C.green}22`,
                    borderRadius: 10, padding: "14px 16px", marginBottom: 16,
                  }}>
                    <div style={{ fontSize: 11, color: C.green, fontWeight: 700, marginBottom: 10, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      📎 Top Retrieved Context Used for Answer
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                      {result.retrieved_chunks.map((c, i) => (
                        <ChunkCard key={i} chunk={c} rank={i + 1} color={C.green} highlight={i === 0} />
                      ))}
                    </div>
                  </div>
                )}

                {/* Tabs */}
                <TabBar tabs={TABS} active={tab} onChange={setTab} />

                {/* ── TAB: Retrieval Evidence ── */}
                {tab === "evidence" && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
                    {[
                      { label: "Dense Retrieval", sub: "FAISS IndexFlatIP", color: C.accent, data: result.dense_results },
                      { label: "Sparse Retrieval", sub: "BM25Okapi",         color: C.yellow, data: result.sparse_results },
                      { label: "Hybrid (Fused)",   sub: "RRF + Reranked",    color: C.green,  data: result.hybrid_results },
                    ].map(col => (
                      <div key={col.label} style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, overflow: "hidden" }}>
                        <div style={{
                          padding: "10px 14px", borderBottom: `1px solid ${C.border}`,
                          background: `${col.color}08`,
                        }}>
                          <div style={{ fontSize: 12, fontWeight: 700, color: col.color }}>{col.label}</div>
                          <div style={{ fontSize: 10, color: C.dim }}>{col.sub}</div>
                        </div>
                        <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 5 }}>
                          {(col.data || []).map((chunk, i) => (
                            <div key={i} style={{
                              padding: "8px 10px", borderRadius: 6,
                              background: i === 0 ? `${col.color}0a` : "rgba(255,255,255,0.01)",
                              border: `1px solid ${i === 0 ? col.color + "22" : "rgba(255,255,255,0.04)"}`,
                            }}>
                              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                                <span style={{ fontSize: 10, color: C.dim }}>{i + 1}. {chunk.source?.replace(".pdf", "").slice(0, 22)}…</span>
                                {i < 3 && <Tag color={col.color}>top</Tag>}
                              </div>
                              <ScoreBar score={chunk.norm_score ?? 0} color={col.color} />
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* ── TAB: Retriever Comparison ── */}
                {tab === "compare" && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
                    {[
                      { label: "Dense",  color: C.accent, data: result.dense_results?.slice(0, 5) },
                      { label: "Sparse", color: C.yellow, data: result.sparse_results?.slice(0, 5) },
                      { label: "Hybrid", color: C.green,  data: result.hybrid_results?.slice(0, 5) },
                    ].map(col => (
                      <div key={col.label} style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 14 }}>
                        <div style={{ fontSize: 13, fontWeight: 700, color: col.color, marginBottom: 10 }}>{col.label} Top 5</div>
                        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                          {(col.data || []).map((c, i) => (
                            <ChunkCard key={i} chunk={c} rank={i + 1} color={col.color} highlight={i === 0} />
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {/* ── TAB: Eval Metrics ── */}
                {tab === "metrics" && result.eval_metrics && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
                      {[
                        { label: "Dense",  color: C.accent, m: result.eval_metrics.dense },
                        { label: "Sparse", color: C.yellow, m: result.eval_metrics.sparse },
                        { label: "Hybrid", color: C.green,  m: result.eval_metrics.hybrid },
                      ].map(col => {
                        const k = result.eval_metrics.k || 5;
                        return (
                          <div key={col.label} style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 16 }}>
                            <div style={{ fontSize: 13, fontWeight: 700, color: col.color, marginBottom: 14, textAlign: "center" }}>
                              {col.label} Retriever
                            </div>
                            <div style={{ display: "flex", justifyContent: "space-around", flexWrap: "wrap", gap: 10 }}>
                              <Gauge label="P@K"  value={col.m?.[`precision_${k}`] ?? 0} color={col.color} />
                              <Gauge label="R@K"  value={col.m?.[`recall_${k}`]    ?? 0} color={col.color} />
                              <Gauge label="NDCG" value={col.m?.[`ndcg_${k}`]      ?? 0} color={col.color} />
                              <Gauge label="MRR"  value={col.m?.mrr                ?? 0} color={col.color} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 16 }}>
                      <div style={{ fontSize: 12, fontWeight: 600, color: C.muted, marginBottom: 12 }}>Full Metrics Comparison</div>
                      <MetricsTable evalMetrics={result.eval_metrics} />
                    </div>
                  </div>
                )}

                {/* ── TAB: Performance ── */}
                {tab === "perf" && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
                    <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 18 }}>
                      <div style={{ fontSize: 12, fontWeight: 600, color: C.muted, marginBottom: 14, display: "flex", alignItems: "center", gap: 8 }}>
                        {I.clock} Stage-wise Latency
                      </div>
                      <TimingChart stageMetrics={result.stage_metrics} />
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                      <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 18 }}>
                        <div style={{ fontSize: 12, fontWeight: 600, color: C.muted, marginBottom: 14 }}>System Stats</div>
                        {[
                          { label: "Total Query Time",    val: `${result.total_ms.toFixed(2)} ms`,  color: C.accent },
                          { label: "Throughput (est.)",   val: `${(1000 / result.total_ms).toFixed(0)} q/s`, color: C.green },
                          { label: "Chunks Indexed",      val: result.dataset_info.total_chunks,    color: C.yellow },
                          { label: "Embedding Dims",      val: "384",                               color: C.purple },
                          { label: "FAISS Index",         val: result.dataset_info.faiss_type,      color: C.accent },
                          { label: "BM25 Variant",        val: result.dataset_info.bm25,            color: C.yellow },
                        ].map(s => (
                          <div key={s.label} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid rgba(255,255,255,0.04)` }}>
                            <span style={{ fontSize: 11, color: C.dim }}>{s.label}</span>
                            <span style={{ fontSize: 11, fontFamily: "monospace", color: s.color, fontWeight: 600 }}>{s.val}</span>
                          </div>
                        ))}
                      </div>
                      <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 18 }}>
                        <div style={{ fontSize: 12, fontWeight: 600, color: C.muted, marginBottom: 14 }}>Session Stats</div>
                        {[
                          { label: "Total Queries",    val: totalQueries,          color: C.accent },
                          { label: "Avg Latency",      val: `${avgMs.toFixed(1)} ms`, color: C.green },
                          { label: "Backend",          val: backendOk ? "FastAPI" : "Demo", color: backendOk ? C.green : C.yellow },
                        ].map(s => (
                          <div key={s.label} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid rgba(255,255,255,0.04)` }}>
                            <span style={{ fontSize: 11, color: C.dim }}>{s.label}</span>
                            <span style={{ fontSize: 11, fontFamily: "monospace", color: s.color, fontWeight: 600 }}>{s.val}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {/* ── TAB: Dataset Info ── */}
                {tab === "dataset" && (
                  <DatasetPanel info={result.dataset_info} docs={status?.documents} />
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; }
        input::placeholder { color: #444c56; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 2px; }
      `}</style>
    </div>
  );
}
