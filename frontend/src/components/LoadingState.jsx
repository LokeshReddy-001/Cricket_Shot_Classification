const stages = {
  uploading: "Uploading your clip", detecting_shots: "Detecting batting shots",
  clipping: "Preparing playable clips", predicting: "Classifying each shot",
};

export default function LoadingState({ status = "uploading", progress }) {
  return <div className="result-loading" role="status">
    <div className="loader-ring"/><strong>Reading the play</strong>
    <p>Predicting, please wait…</p><p>{stages[status]}{progress != null && ` · ${progress}%`}</p>
    {progress != null && <progress value={progress} max="100" aria-label="Analysis progress"/>}
  </div>;
}
