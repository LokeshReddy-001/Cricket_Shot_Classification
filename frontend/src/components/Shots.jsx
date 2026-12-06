import { Link } from "react-router-dom";
import { mediaUrl } from "../services/api";

const label = (name) => name.replaceAll("_", " ");
const percent = (number) => number.toFixed(1) + "%";

export function timeRange(shot) {
  function time(seconds) {
    const tenths = Math.round(seconds * 10);
    const minutes = Math.floor(tenths / 600);
    return minutes + ":" + String(Math.floor(tenths / 10) % 60).padStart(2, "0") + "." + tenths % 10;
  }
  return time(shot.start_time) + " – " + time(shot.end_time);
}

export function ShotCard({ shot, jobId }) {
  const first = shot.top_predictions[0];
  return <Link className="shot-card" to={`/results/${jobId}/shots/${shot.shot_id}`}>
    <video className="shot-thumb" muted playsInline preload="metadata" src={mediaUrl(shot.clip_url) + "#t=0.1"} aria-hidden="true"/>
    <div className="p-4"><span className="step-label">{timeRange(shot)}</span><h2>Shot {shot.shot_id}</h2>
      <div className="pick-row mt-3"><span>{label(first.label)}</span><strong>{percent(first.confidence)}</strong></div></div>
  </Link>;
}

export function PredictionList({ predictions, frames }) {
  const top = predictions[0];
  return <div className="result-data">
    <span className="prediction-caption">PREDICTED SHOT</span><div className="prediction-name">{label(top.label)}</div>
    <div className="confidence-row"><span>MODEL CONFIDENCE</span><strong>{percent(top.confidence)}</strong></div>
    <Bar confidence={top.confidence}/>
    <div className="top-picks-title">ALSO IN THE FRAME</div><div className="top-picks">
      {predictions.slice(1).map((pick) => <div key={pick.label}><div className="pick-row"><span>{label(pick.label)}</span><span>{percent(pick.confidence)}</span></div><Bar confidence={pick.confidence}/></div>)}
    </div>
    {frames?.length > 0 && <div className="frames-note"><span className="frames-check">✓</span> Based on {frames.join(" / ")} frames across the clip</div>}
  </div>;
}

function Bar({ confidence }) {
  return <div className="confidence-track" aria-hidden="true"><span style={{ width: confidence + "%" }}/></div>;
}
