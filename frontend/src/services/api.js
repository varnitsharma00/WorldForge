const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api").replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const message = await response.text().catch(() => "");
    throw new Error(message || `Request failed (${response.status})`);
  }
  if (response.status === 204) return null;
  return response.json();
}

export async function startGeneration({ prompt, mode, action, style, files }) {
  const body = new FormData();
  body.append("prompt", prompt);
  body.append("mode", mode);
  body.append("action", action);
  body.append("style", style);
  files.forEach((file) => body.append("files", file));
  return request("/generation", { method: "POST", body });
}

export async function getGeneration(jobId) {
  return request(`/generation/${encodeURIComponent(jobId)}`);
}

export async function getHistory() {
  return request("/history");
}

export { API_BASE };