const base = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");
export const mediaUrl = (path) => base + path;

async function request(path, options) {
  let response;
  try {
    response = await fetch(mediaUrl(path), options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not reach Crease. Check that the backend is running and try again.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const detail = typeof data?.detail === "string" ? data.detail : "Crease could not complete this request.";
    throw new Error(detail);
  }
  return data;
}

export const getHealth = (signal) => request("/api/health", { signal });
export const getJob = (id, signal) => request("/api/jobs/" + encodeURIComponent(id), { signal });
export function analyze(file, model = "ensemble") {
  const body = new FormData();
  body.append("video", file);
  body.append("model", model);
  return request("/api/analyze", { method: "POST", body });
}
