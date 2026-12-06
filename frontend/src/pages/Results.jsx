import { Link, useOutletContext, useParams } from "react-router-dom";
import { useJobPolling } from "../hooks/useJobPolling";
import { Readout } from "../components/Layout";
import { PredictionList, ShotCard, timeRange } from "../components/Shots";
import LoadingState from "../components/LoadingState";
import { mediaUrl } from "../services/api";

export function NotFound({ message = "Page not found" }) {
  return <section className="intro"><h1>{message}</h1><Link className="text-link" to="/analyze">Bring your clip ↗</Link></section>;
}

export default function Results() {
  const { jobId, shotId } = useParams();
  const health = useOutletContext();
  const { job, error, retry } = useJobPolling(jobId);
  const root = "/results/" + jobId;
  if (error || job?.status === "failed") return <section className="intro">
    <h1>Analysis interrupted</h1><p className="intro-copy" role="alert">{error || job.error}</p>
    <div className="nav-row">{error && <button className="analyze-btn" onClick={retry}>Retry</button>}
      <Link className="text-link" to="/analyze">{error ? "Bring your clip" : "Try again"}</Link></div>
  </section>;
  if (!job || job.status !== "completed") return <section className="analysis-page">
    <Readout ready={health?.model_loaded}><LoadingState status={job?.status} progress={job?.progress}/></Readout>
    <p className="intro-copy pt-4 text-center">AI can misidentify a shot, so double-check the result.</p>
  </section>;
  if (shotId !== undefined) {
    const index = job.results.findIndex((shot) => String(shot.shot_id) === shotId);
    if (index === -1) return <section className="intro"><h1>Shot not found</h1><Link className="text-link" to={root}>Back to results</Link></section>;
    const shot = job.results[index];
    return <article className="analysis-page detail">
      <Link className="text-link" to={root}>← Back to results</Link>
      <h1>Shot <span>{shot.shot_id}</span></h1><p className="intro-copy mb-5">{timeRange(shot)}</p>
      <video className="clip-player" key={shot.clip_url} src={mediaUrl(shot.clip_url)} controls playsInline preload="metadata" aria-label={`Shot ${shot.shot_id} clip`}/>
      <Readout ready={health?.model_loaded}><PredictionList predictions={shot.top_predictions} frames={job.frames}/></Readout>
      <nav className="nav-row justify-between" aria-label="Shot navigation">
        {index > 0 && <Link className="text-link" to={root + "/shots/" + job.results[index - 1].shot_id}>← Previous shot</Link>}
        {index + 1 < job.results.length && <Link className="text-link ml-auto" to={root + "/shots/" + job.results[index + 1].shot_id}>Next shot →</Link>}
      </nav>
    </article>;
  }
  return <section className="analysis-page">
    <div className="eyebrow"><span className="eyebrow-line"/>02 / READOUT</div><h1>The <span>call</span></h1>
    <div className="nav-row justify-between"><p className="intro-copy">{job.results.length} {job.results.length === 1 ? "shot" : "shots"}</p><Link className="text-link" to="/analyze">Analyze another video ↗</Link></div>
    {job.note && <p className="intro-copy mb-5">{job.note}</p>}
    <div className="shot-grid">{job.results.map((shot) => <ShotCard key={shot.shot_id} jobId={jobId} shot={shot}/>)}</div>
  </section>;
}
