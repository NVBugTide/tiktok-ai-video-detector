import type { ScanResult } from "./types";

// Set VITE_API_BASE_URL in extension/frontend/.env when the backend runs somewhere else.
// The host must also be listed under host_permissions in public/manifest.json.
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000").replace(/\/+$/, "");

// Scoring three clips on a CPU takes a few seconds, a cold start a bit longer.
const SCORING_TIMEOUT_MS = 90_000;

// What the backend needs to know before the extension records clips itself.
export type ScoringSettings = {
  clipsPerVideo: number;
  clipSeconds: number;
};

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // The body was not JSON, so fall through to the generic message.
  }
  return `The detector service answered with HTTP ${response.status}`;
}

async function callApi(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, signal: AbortSignal.timeout(SCORING_TIMEOUT_MS) });
  } catch {
    throw new Error(`Could not reach the detector service at ${API_BASE_URL}. Is it running?`);
  }

  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }
  return response;
}

export async function getScoringSettings(): Promise<ScoringSettings> {
  const response = await callApi("/health");
  const health = await response.json();
  return { clipsPerVideo: health.clips_per_video, clipSeconds: health.clip_seconds };
}

// Used when the extension could read the whole video file from the page.
export async function scoreVideo(video: Blob, videoId: string | null): Promise<ScanResult> {
  const form = new FormData();
  form.append("video", video, "video.mp4");
  if (videoId) {
    form.append("video_id", videoId);
  }

  const response = await callApi("/predict/upload", { method: "POST", body: form });
  return (await response.json()) as ScanResult;
}

// Used when TikTok streams the video and the extension recorded the clips itself.
export async function scoreRecordedClips(clips: Blob[], videoId: string | null): Promise<ScanResult> {
  const form = new FormData();
  clips.forEach((clip, index) => form.append("clips", clip, `clip${index}.webm`));
  if (videoId) {
    form.append("video_id", videoId);
  }

  const response = await callApi("/predict/clips", { method: "POST", body: form });
  return (await response.json()) as ScanResult;
}
