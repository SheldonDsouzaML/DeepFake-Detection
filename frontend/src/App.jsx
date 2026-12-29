import { useEffect, useRef, useState } from "react";

const MAX_FILE_MB = 100;
const ACCEPTED = {
  image: ["image/jpeg", "image/png", "image/webp"],
  video: ["video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska"],
};

function Icon({ name, size = 18 }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true };
  const paths = {
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M7 12h10M12 7v10"/></>,
    image: <><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/></>,
    video: <><rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3z"/></>,
    upload: <><path d="M12 16V4m-4 4 4-4 4 4"/><path d="M20 16.5v2A1.5 1.5 0 0 1 18.5 20h-13A1.5 1.5 0 0 1 4 18.5v-2"/></>,
    shield: <><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11"/><path d="m9 12 2 2 4-4"/></>,
    alert: <><path d="m10.3 3.9-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3.1l-8-14a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 4h.01"/></>,
    arrow: <><path d="M7 17 17 7M7 7h10v10"/></>,
    close: <><path d="m18 6-12 12M6 6l12 12"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
    activity: <><path d="M3 12h4l3-8 4 16 3-8h4"/></>,
  };
  return <svg {...common}>{paths[name] || paths.scan}</svg>;
}

function isSupportedFile(candidate, type) {
  const extension = candidate.name.split(".").pop()?.toLowerCase();
  const allowedExtensions = type === "image" ? ["jpg", "jpeg", "png", "webp"] : ["mp4", "mov", "avi", "mkv"];
  return ACCEPTED[type].includes(candidate.type) || allowedExtensions.includes(extension);
}

function formatBytes(bytes) {
  return bytes >= 1024 * 1024 ? (bytes / 1024 / 1024).toFixed(1) + " MB" : (bytes / 1024).toFixed(0) + " KB";
}

function statusLabel(status) {
  return ({
    completed: "Analysis completed",
    model_not_configured: "Model not configured",
    model_unavailable: "Model unavailable",
    insufficient_evidence: "Inconclusive result",
  })[status] || "Analysis result";
}

export default function App() {
  const [mode, setMode] = useState("image");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    let active = true;
    fetch("/health").then((response) => {
      if (!response.ok) throw new Error("API unavailable");
      return response.json();
    }).then(() => active && setApiOnline(true))
      .catch(() => active && setApiOnline(false));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!file || mode !== "image") { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file, mode]);

  function chooseFile(candidate) {
    setError("");
    setResult(null);
    if (!candidate) return;
    const validType = isSupportedFile(candidate, mode);
    if (!validType) {
      setFile(null);
      setError(mode === "image" ? "Choose a JPG, PNG or WEBP image." : "Choose an MP4, MOV, AVI or MKV video.");
      return;
    }
    if (candidate.size > MAX_FILE_MB * 1024 * 1024) {
      setFile(null);
      setError("The file exceeds the 100 MB upload limit.");
      return;
    }
    setFile(candidate);
  }

  async function analyze() {
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(`/api/v1/analyze/${mode}`, { method: "POST", body });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `Analysis request failed (${response.status}).`);
      setResult(payload);
    } catch (err) {
      setError(err.message || "Unable to reach the analysis service. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setFile(null); setResult(null); setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  const prediction = result?.prediction;
  const predictionText = prediction === "real" ? "Likely authentic" : prediction === "manipulated" ? "Potentially manipulated" : prediction === "ai_generated" ? "Likely AI-generated" : prediction === "uncertain" ? "Uncertain" : "No prediction";
  const percent = typeof result?.score === "number" ? Math.round(result.score * 100) : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="DeepTrace AI home">
          <span className="brand-mark"><Icon name="scan" size={22} /></span>
          <span className="brand-name">deeptrace<span>AI</span></span>
        </a>
        <nav className="nav-links"><a href="#how-it-works">How it works</a><a href="#responsible-ai">Responsible AI</a></nav>
        <div className="api-status"><span className={`status-dot ${apiOnline === false ? "offline" : ""}`} />{apiOnline === null ? "Connecting" : apiOnline ? "System online" : "API offline"}</div>
      </header>

      <main>
        <section className="hero">
          <div className="eyebrow"><span className="eyebrow-line" /> MEDIA AUTHENTICITY INTELLIGENCE</div>
          <h1>See beyond the <span>surface.</span></h1>
          <p className="hero-copy">Analyze images and videos for signals of synthetic generation and manipulation. Clear insights, transparent limitations.</p>
          <div className="hero-tags"><span><Icon name="shield" size={14}/> Privacy-conscious processing</span><span><Icon name="activity" size={14}/> Evidence-led analysis</span></div>
        </section>

        <section className="workspace" aria-label="Media analysis workspace">
          <div className="workspace-head">
            <div><div className="section-kicker">ANALYSIS WORKSPACE</div><h2>Inspect your media</h2></div>
            <div className="mode-switch" role="tablist" aria-label="Media type">
              <button className={mode === "image" ? "active" : ""} onClick={() => { setMode("image"); reset(); }} role="tab" aria-selected={mode === "image"}><Icon name="image" size={16}/> Image</button>
              <button className={mode === "video" ? "active" : ""} onClick={() => { setMode("video"); reset(); }} role="tab" aria-selected={mode === "video"}><Icon name="video" size={16}/> Video</button>
            </div>
          </div>

          <div className={`dropzone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`}
            onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files?.[0]); }}>
            {!file ? <>
              <div className="upload-icon"><Icon name="upload" size={25}/></div>
              <h3>Drop your {mode} here</h3>
              <p>or <button className="browse-link" onClick={() => inputRef.current?.click()}>browse files</button> from your device</p>
              <div className="file-rules">{mode === "image" ? "JPG · PNG · WEBP" : "MP4 · MOV · AVI · MKV"} <i/> MAX 100 MB</div>
            </> : <div className="file-preview">
              {preview ? <img src={preview} alt="Selected image preview"/> : <div className="video-file-icon"><Icon name="video" size={32}/></div>}
              <div className="file-meta"><strong>{file.name}</strong><span>{formatBytes(file.size)} · {mode.toUpperCase()}</span></div>
              <button className="icon-button" onClick={reset} aria-label="Remove selected file"><Icon name="close"/></button>
            </div>}
            <input ref={inputRef} type="file" accept={mode === "image" ? "image/jpeg,image/png,image/webp" : "video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"} hidden onChange={(event) => chooseFile(event.target.files?.[0])}/>
          </div>

          {error && <div className="error-banner" role="alert"><Icon name="alert" size={17}/>{error}</div>}
          <div className="action-row">
            <div className="privacy-note"><Icon name="shield" size={15}/> Files are processed by the analysis server.</div>
            <button className="analyze-button" disabled={!file || loading || apiOnline === false} onClick={analyze}>
              {loading ? <><span className="spinner"/> Analyzing…</> : <>Analyze {mode} <Icon name="arrow" size={16}/></>}
            </button>
          </div>

          {result && <section className="result-panel" aria-live="polite">
            <div className="result-top"><div><div className="section-kicker">ANALYSIS REPORT</div><h3>{statusLabel(result.status)}</h3></div><span className={`result-state ${result.status}`}>{result.status.replaceAll("_", " ")}</span></div>
            <div className="prediction-card">
              <div className="prediction-main"><span className="prediction-label">ASSESSMENT</span><strong>{predictionText}</strong><p>{result.message}</p></div>
              <div className="score-block"><strong>{percent === null ? "—" : `${percent}%`}</strong><span>Raw model score</span></div>
            </div>
            {result.evidence?.length > 0 && <div className="evidence-line"><strong>{result.evidence.length}</strong> frames sampled <span>·</span> Frame-level inference is not yet enabled</div>}
            {result.limitations?.length > 0 && <div className="limitations"><h4><Icon name="alert" size={16}/> Important limitations</h4><ul>{result.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></div>}
            <div className="result-footer"><span>Model: {result.model_version || "Not configured"}</span><button className="text-button" onClick={reset}>Analyze another file</button></div>
          </section>}
        </section>

        <section className="feature-strip" id="how-it-works">
          <article><span className="feature-icon"><Icon name="scan"/></span><h3>Multi-format analysis</h3><p>Upload supported image or video formats through one focused workspace.</p></article>
          <article><span className="feature-icon"><Icon name="activity"/></span><h3>Evidence, not assumptions</h3><p>Results expose model status and limitations instead of presenting guesses as facts.</p></article>
          <article><span className="feature-icon"><Icon name="shield"/></span><h3>Responsible by design</h3><p>Uncertain outputs remain uncertain. Automated detection is never proof.</p></article>
        </section>

        <section className="responsible" id="responsible-ai"><div className="responsible-icon"><Icon name="alert" size={20}/></div><div><h3>AI detection is not certainty.</h3><p>Detection systems can produce false positives and false negatives, especially on unfamiliar generators, compressed media, screenshots and edited content. Do not use this tool as the sole basis for consequential decisions.</p></div></section>
      </main>
      <footer><a className="brand footer-brand" href="#"><span className="brand-mark"><Icon name="scan" size={18}/></span><span className="brand-name">deeptrace<span>AI</span></span></a><span>Research-oriented media authenticity analysis</span><span>© {new Date().getFullYear()} DeepTrace AI</span></footer>
    </div>
  );
}
