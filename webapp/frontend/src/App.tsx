import { useState, useRef, useCallback, useEffect } from 'react'
import './App.css'

// ── Types ──────────────────────────────────────────────────────────
interface Prediction {
  label: string
  prob: number
  risk: 'HIGH' | 'MODERATE' | 'LOW' | 'MINIMAL'
  advice: string
  reasoning: string
}
interface AnalysisResult {
  predictions: Prediction[]
  gradcam_b64: string
  mask_b64: string
  regions: string[]
}

// ── Constants ──────────────────────────────────────────────────────
const RISK_COLOR: Record<string, string> = {
  HIGH:     'var(--r-crit)',
  MODERATE: 'var(--r-warn)',
  LOW:      'var(--r-caution)',
  MINIMAL:  'var(--r-clear)',
}
const RISK_CLS: Record<string, string> = {
  HIGH: 'r-high', MODERATE: 'r-mod', LOW: 'r-low', MINIMAL: 'r-min',
}
const LABELS = ['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia']

// ── Clock ──────────────────────────────────────────────────────────
function Clock() {
  const [t, setT] = useState(() => new Date().toLocaleTimeString('en-GB'))
  useEffect(() => {
    const id = setInterval(() => setT(new Date().toLocaleTimeString('en-GB')), 1000)
    return () => clearInterval(id)
  }, [])
  return <span className="topbar-time">{t}</span>
}

// ── Sidebar ────────────────────────────────────────────────────────
function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sb-logo">PULMO<em>·</em>SCAN</div>
      <div className="sb-tagline">Clinical AI · v2.0</div>
      <div className="sb-rule" />

      <div className="sb-cat">System</div>
      {[
        ['Compute',      'CPU / GPU'],
        ['Architecture', 'CNN–Transformer'],
        ['XAI',          'GradCAM'],
        ['LLM',          'Flan-T5'],
        ['Resolution',   '224 × 224'],
      ].map(([k, v]) => (
        <div className="sb-row" key={k}>
          <span className="sb-row-k">{k}</span>
          <span className="sb-row-v">{v}</span>
        </div>
      ))}

      <div className="sb-cat">Pathologies</div>
      {LABELS.map(l => <div className="sb-label" key={l}>{l}</div>)}

      <div className="sb-rule" />
      <div className="sb-note">
        Multi-label classification across 7 thoracic pathologies.
        GradCAM highlights anatomical regions driving each prediction.
      </div>
    </aside>
  )
}

// ── Confidence Chart ───────────────────────────────────────────────
function ConfidenceChart({ predictions }: { predictions: Prediction[] }) {
  return (
    <div className="chart-panel">
      <div className="chart-title">Confidence Scores</div>
      {predictions.map(p => (
        <div className="chart-bar-row" key={p.label}>
          <span className="chart-label">{p.label}</span>
          <div className="chart-track">
            <div className="chart-fill" style={{ width: `${p.prob * 100}%` }} />
          </div>
          <span className="chart-val">{(p.prob * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  )
}

// ── Finding Card ───────────────────────────────────────────────────
function FindingCard({ pred, rank }: { pred: Prediction; rank: number }) {
  const barW = Math.round(pred.prob * 100)
  return (
    <div className={`fc stagger-${rank + 1}`}>
      <div className="fc-accent" style={{ background: RISK_COLOR[pred.risk] }} />
      <div className="fc-top">
        <div>
          <div className="fc-rank">Finding #{rank + 1}</div>
          <div className="fc-name">{pred.label}</div>
        </div>
        <span className={`rbadge ${RISK_CLS[pred.risk]}`}>{pred.risk}</span>
      </div>
      <div className="fc-bar-track">
        <div className="fc-bar-fill" style={{ width: `${barW}%` }} />
      </div>
      <div className="fc-conf">Confidence: <strong>{(pred.prob * 100).toFixed(1)}%</strong></div>
      <div className="fc-advice">{pred.advice}</div>
      {pred.reasoning && (
        <div className="fc-reason">
          <div className="fc-reason-kw">AI Reasoning</div>
          <div className="fc-reason-text">{pred.reasoning}</div>
        </div>
      )}
    </div>
  )
}

// ── Upload Zone ────────────────────────────────────────────────────
function UploadZone({ onFile }: { onFile: (f: File) => void }) {
  const [drag, setDrag] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault(); setDrag(false)
    const f = e.dataTransfer.files[0]
    if (f) onFile(f)
  }, [onFile])

  return (
    <div
      className={`upload-zone${drag ? ' drag-over' : ''}`}
      onDragOver={e => { e.preventDefault(); setDrag(true) }}
      onDragLeave={() => setDrag(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".png,.jpg,.jpeg"
        style={{ display: 'none' }}
        onChange={e => { const f = e.target.files?.[0]; if (f) onFile(f) }}
      />
      <div className="upload-rings">
        <div className="upload-icon-inner">🫁</div>
      </div>
      <div className="upload-text">Drop radiograph or click to browse</div>
      <div className="upload-sub">PNG · JPG · JPEG accepted</div>
    </div>
  )
}

// ── Report ─────────────────────────────────────────────────────────
function buildReport(result: AnalysisResult, filename: string): string {
  const top3 = result.predictions.slice(0, 3)
  let r = 'PULMO·SCAN  ─  EXPLAINABLE CHEST X-RAY SCREENING REPORT\n'
  r += '─'.repeat(56) + '\n\n'
  r += `FILE: ${filename}\n\n`
  r += 'DETECTED RADIOLOGICAL EVIDENCE\n'
  top3.forEach(p => {
    r += `  ·  ${p.label.padEnd(18)} conf ${p.prob.toFixed(3)}   [${p.risk}]\n`
  })
  r += `\nMODEL INTERPRETATION\n`
  r += `  GradCAM attention: ${result.regions.join(', ')}\n`
  r += '\nMULTIMODAL REASONING\n'
  r += '  Hybrid CNN–Transformer analyzes local textures\n'
  r += '  and global structural patterns simultaneously.\n'
  r += '\n' + '─'.repeat(56)
  r += '\n⚠  Screening support only. Not a medical diagnosis.'
  return r
}

function downloadText(text: string, filename: string) {
  const blob = new Blob([text], { type: 'text/plain' })
  const url  = URL.createObjectURL(blob)
  const a    = document.createElement('a')
  a.href = url; a.download = filename; a.click()
  URL.revokeObjectURL(url)
}

// ── App ────────────────────────────────────────────────────────────
export default function App() {
  const [file,    setFile]    = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [result,  setResult]  = useState<AnalysisResult | null>(null)
  const [error,   setError]   = useState<string | null>(null)

  const handleFile = useCallback(async (f: File) => {
    setFile(f); setResult(null); setError(null)
    setPreview(URL.createObjectURL(f))
    setLoading(true)
    try {
      const fd = new FormData()
      fd.append('file', f)
      const res = await fetch('/analyze', { method: 'POST', body: fd })
      if (!res.ok) throw new Error(`Server error ${res.status}: ${await res.text()}`)
      setResult(await res.json())
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }, [])

  const top3 = result?.predictions.slice(0, 3) ?? []

  return (
    <div className="layout">
      <Sidebar />

      <main className="main">

        {/* ── Topbar ── */}
        <div className="topbar">
          <div className="topbar-left">
            <span className="topbar-title">Chest Radiograph Analysis</span>
            <span className="topbar-sub">Explainable AI · Multi-label Detection</span>
          </div>
          <div className="topbar-right">
            <div className="topbar-status">System Online</div>
            <Clock />
          </div>
        </div>

        {/* ── Hero ── */}
        <div className="hero">
          <div className="hero-scan" />
          <div className="hero-grid" />
          <div className="hero-glow" />
          <div className="hero-eyebrow">Pulmonary Screening System · NIH ChestX-ray14</div>
          <div className="hero-body">
            <div className="hero-left">
              <div className="hero-h1">
                PULMO<span className="outline">·SCAN</span>
              </div>
              <div className="hero-sub-serif">see what the model sees</div>
              <div className="hero-desc">
                Upload a chest radiograph. The system runs multi-label pathology
                detection, segments lung fields, generates GradCAM attention maps,
                and produces LLM-grounded clinical reasoning — all in one pass.
              </div>
              <div className="hero-chips">
                <span className="chip chip-ph">CNN–Transformer</span>
                <span className="chip chip-ph">GradCAM XAI</span>
                <span className="chip chip-am">Flan-T5 Reasoning</span>
                <span className="chip chip-dim">7 Pathologies</span>
                <span className="chip chip-dim">Multi-label</span>
              </div>
            </div>
            <div className="hero-right">
              <div className="hero-stat">
                <div className="hero-stat-val">7</div>
                <div className="hero-stat-label">Pathologies</div>
              </div>
              <div className="hero-stat">
                <div className="hero-stat-val">224</div>
                <div className="hero-stat-label">Input px</div>
              </div>
              <div className="hero-stat">
                <div className="hero-stat-val">2</div>
                <div className="hero-stat-label">Models</div>
              </div>
            </div>
          </div>
        </div>

        {/* ── 01 Upload ── */}
        <div className="sec">
          <span className="sec-num">01</span>
          <span className="sec-title">Upload Radiograph</span>
          <span className="sec-line" />
        </div>
        <UploadZone onFile={handleFile} />

        {error && <div className="error-box">⚠ {error}</div>}

        {loading && (
          <div className="spinner-wrap">
            <div className="spinner-ring" />
            <div className="spinner-text">Analysing radiograph…</div>
          </div>
        )}

        {result && !loading && (
          <>
            <div className="divider" />

            {/* ── 02 Input + Chart ── */}
            <div className="sec">
              <span className="sec-num">02</span>
              <span className="sec-title">Input &amp; Predictions</span>
              <span className="sec-line" />
            </div>
            <div className="grid-2" style={{ marginBottom: '1.25rem' }}>
              <div className="img-panel">
                <div className="img-panel-header">
                  <span className="img-panel-title">Input Radiograph</span>
                  <span className="img-panel-dot" style={{ background: 'var(--ph)', boxShadow: '0 0 6px var(--ph)' }} />
                </div>
                <div className="img-panel-body">
                  {preview && <img src={preview} alt="uploaded x-ray" />}
                </div>
              </div>
              <ConfidenceChart predictions={result.predictions} />
            </div>

            <div className="divider" />

            {/* ── 03 Visual Explanation ── */}
            <div className="sec">
              <span className="sec-num">03</span>
              <span className="sec-title">Visual Explanation</span>
              <span className="sec-line" />
            </div>
            <div className="grid-2" style={{ marginBottom: '0.5rem' }}>
              <div className="img-panel">
                <div className="img-panel-header">
                  <span className="img-panel-title">Lung Segmentation</span>
                  <span className="img-panel-dot" style={{ background: 'var(--r-clear)', boxShadow: '0 0 6px var(--r-clear)' }} />
                </div>
                <div className="img-panel-body">
                  <img src={`data:image/png;base64,${result.mask_b64}`} alt="lung mask" />
                </div>
              </div>
              <div className="img-panel">
                <div className="img-panel-header">
                  <span className="img-panel-title">GradCAM Attention</span>
                  <span className="img-panel-dot" style={{ background: 'var(--am)', boxShadow: '0 0 6px var(--am)' }} />
                </div>
                <div className="img-panel-body">
                  <img src={`data:image/png;base64,${result.gradcam_b64}`} alt="gradcam overlay" />
                </div>
              </div>
            </div>

            <div className="region-strip">
              <span className="region-kw">Activated regions</span>
              {result.regions.map(r => <span className="rpill" key={r}>{r}</span>)}
            </div>

            <div className="divider" />

            {/* ── 04 Clinical Assessment ── */}
            <div className="sec">
              <span className="sec-num">04</span>
              <span className="sec-title">Clinical Assessment</span>
              <span className="sec-line" />
            </div>
            {top3.map((p, i) => <FindingCard key={p.label} pred={p} rank={i} />)}

            <div className="divider" />

            {/* ── 05 Report ── */}
            <div className="sec">
              <span className="sec-num">05</span>
              <span className="sec-title">Screening Report</span>
              <span className="sec-line" />
            </div>
            <div className="report-wrap">
              {buildReport(result, file?.name ?? 'unknown')}
            </div>
            <button
              className="dl-btn"
              onClick={() => downloadText(buildReport(result, file?.name ?? 'unknown'), 'pulmoscan_report.txt')}
            >
              ↓ Export Report
            </button>

            <div className="disclaimer">
              ⚠ PULMO·SCAN is a <strong>screening support tool only</strong> and does not constitute a clinical diagnosis.
              All findings must be reviewed and confirmed by a qualified radiologist or physician.
            </div>
          </>
        )}

        {!file && !loading && (
          <div className="empty" style={{ marginTop: '2rem' }}>
            <div className="empty-reticle">
              <div className="empty-circle" />
            </div>
            <div className="empty-text">Awaiting radiograph input</div>
          </div>
        )}

      </main>
    </div>
  )
}
