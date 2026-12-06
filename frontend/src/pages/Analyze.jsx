import { useState } from "react";
import { useLocation, useNavigate, useOutletContext } from "react-router-dom";
import { Intro, Readout } from "../components/Layout";
import LoadingState from "../components/LoadingState";
import VideoUploader from "../components/VideoUploader";
import { analyze } from "../services/api";

const DEFAULT_MODELS = [
  { id: "ensemble", label: "Ensemble (Models 1–3)", ready: true },
  { id: "v4", label: "v4 (Cropped Striker+Bat Model)", ready: true },
];

export default function Analyze() {
  const navigate = useNavigate();
  const location = useLocation();
  const health = useOutletContext();
  const formats = health?.allowed_file_types || [".mp4", ".mov", ".avi", ".mkv", ".webm"];
  const limit = health?.max_upload_mb || 250;
  const models = health?.available_models?.length ? health.available_models : DEFAULT_MODELS;
  const [file, setFile] = useState(null);
  const [model, setModel] = useState("ensemble");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  function choose(next) {
    setError("");
    if (next) {
      const ext = next.name.match(/\.[^.]+$/)?.[0].toLowerCase();
      if (!formats.includes(ext)) { setFile(null); setError("Please choose a video in one of the supported formats."); return; }
      if (!next.size || next.size > limit * 1048576) { setFile(null); setError(`Choose a nonempty video up to ${limit} MB.`); return; }
      if (location.pathname === "/") navigate("/analyze");
    }
    setFile(next);
  }
  async function submit() {
    setBusy(true); setError("");
    try {
      const { job_id } = await analyze(file, model);
      navigate("/results/" + job_id);
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return <><Intro/><section className="workspace" aria-label="Cricket shot analysis">
    <div className="upload-card"><div className="card-heading"><div><span className="step-label">01 <span>/ INPUT</span></span><h2>Bring your clip</h2></div><span className="file-limit">ONE VIDEO · UP TO {limit} MB</span></div>
      <VideoUploader file={file} choose={choose} formats={formats} disabled={busy}/>
      <div className="model-selector-row">
        <label className="step-label" htmlFor="modelSelect">MODEL</label>
        <select id="modelSelect" className="model-select" value={model} disabled={busy} onChange={(event) => setModel(event.target.value)}>
          {models.map((item) => <option key={item.id} value={item.id}>{item.ready === false ? `${item.label} (Unavailable)` : item.label}</option>)}
        </select>
      </div>
      <div className="upload-footer"><span className="privacy-note"><span className="lock-icon">⌑</span> Gemini receives your video. Result clips are saved locally.</span>
        <button className="analyze-btn" disabled={!file || busy} onClick={submit}><span>{busy ? "Analyzing" : file || location.pathname === "/analyze" ? "Predict" : "Analyze shot"}</span><span className="arrow">↗</span></button></div>
      {error && <div className="error-message" role="alert">{error}</div>}
    </div>
    <Readout ready={health?.model_loaded}>{busy ? <LoadingState/> : <div className="result-empty"><div className="target-icon"><span/></div><strong>Your result lands here</strong><p>We’ll identify the shot and show the model’s confidence.</p></div>}</Readout>
  </section></>;
}
