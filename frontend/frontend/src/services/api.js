
const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api"
).replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);

  if (!response.ok) {
    const message = await response.text().catch(() => "");
    throw new Error(message || `Request failed (${response.status})`);
  }

  if (response.status === 204) return null;
  return response.json();
}

// Convert backend snake_case fields to frontend camelCase.
function normalizeJob(job) {
  if (!job) return job;

  return {
    ...job,
    jobId: job.job_id || job.jobId,
    thumbnailUrl: job.thumbnail_url || job.thumbnailUrl,
    videoUrl: job.video_url || job.videoUrl,
    imageFilenames: job.image_filenames || job.imageFilenames || []
  };
}

export async function startGeneration({
  prompt,
  mode,
  action,
  style,
  files = []
}) {
  // Upload reference images separately.
  const imageFilenames = [];

  for (const file of files) {
    if (!file.type.startsWith("image/")) {
      throw new Error(
        `${file.name}: Only image uploads are currently supported for generation.`
      );
    }

    const imageBody = new FormData();
    imageBody.append("file", file);

    const uploaded = await request("/v1/upload-image", {
      method: "POST",
      body: imageBody
    });

    imageFilenames.push(uploaded.filename);
  }

  // Create generation job using the uploaded image filenames.
  const body = new FormData();
  body.append("prompt", prompt);
  body.append("mode", mode);
  body.append("action", action);
  body.append("style", style);
  body.append("image_filenames", JSON.stringify(imageFilenames));

  const result = await request("/generation", {
    method: "POST",
    body
  });

  return normalizeJob(result);
}

export async function getGeneration(jobId) {
  const result = await request(
    `/generation/${encodeURIComponent(jobId)}`
  );

  return normalizeJob(result);
}

export async function getHistory() {
  const result = await request("/history");

  return {
    ...result,
    items: (result.items || []).map(normalizeJob)
  };
}

export { API_BASE };

export async function createSimulationSession() {
  return request("/v1/sessions", {
    method: "POST"
  });
}
