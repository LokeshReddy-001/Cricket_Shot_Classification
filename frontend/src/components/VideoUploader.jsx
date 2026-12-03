import { useEffect, useRef, useState } from "react";

export default function VideoUploader({ file, choose, formats, disabled }) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState("");
  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return <div onDragOver={(event) => { event.preventDefault(); if (!disabled) setDragging(true); }}
    onDragLeave={() => setDragging(false)}
    onDrop={(event) => {
      event.preventDefault(); setDragging(false);
      if (!disabled && event.dataTransfer.files[0]) choose(event.dataTransfer.files[0]);
    }}>
    <input ref={input} id="videoInput" type="file" className="hidden" accept={formats.join(",")} disabled={disabled}
      onChange={(event) => { if (event.target.files[0]) choose(event.target.files[0]); event.target.value = ""; }}/>
    {file ? <div className="mt-5">
      <video className="clip-player" aria-label="Upload preview" controls playsInline src={preview || undefined} preload="metadata"/>
      <div className="selected-file"><span className="video-file-icon">▶</span><span className="file-details"><strong>{file.name}</strong>
        <small>{file.size < 1048576 ? Math.round(file.size / 1024) + " KB" : (file.size / 1048576).toFixed(1) + " MB"}</small></span>
        <button className="remove-file" disabled={disabled} onClick={() => choose(null)} aria-label="Remove selected video">×</button></div>
    </div> : <button type="button" disabled={disabled} className={"dropzone w-full " + (dragging ? "dragover" : "")} onClick={() => input.current.click()}>
      <span className="drop-content"><span className="upload-icon"><svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4.5 15.5v3A1.5 1.5 0 0 0 6 20h12a1.5 1.5 0 0 0 1.5-1.5v-3" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"/></svg></span>
      <strong>Drop your video here</strong><span className="drop-sub">or <span className="browse-link">browse files</span> on your device</span>
      <span className="format-pills">{formats.map((ext) => <i key={ext}>{ext.slice(1).toUpperCase()}</i>)}</span></span>
    </button>}
  </div>;
}
