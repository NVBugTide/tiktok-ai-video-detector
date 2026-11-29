// Reads the TikTok video the user is watching, straight from their own browser tab,
// so the backend never has to download anything from TikTok itself.
//
// When the player has a real file address, the whole file is loaded. Usually TikTok
// streams the video through a blob: address instead, and then the extension plays
// the video at the clip positions and records each clip.

export type PageVideo = {
  source: string;
  videoId: string | null;
  title: string;
  duration: number;
};

type RecordingResult = { clips: string[] } | { error: string };

// Same limit as MAX_UPLOAD_MB on the backend.
const MAX_VIDEO_BYTES = 100 * 1024 * 1024;
const DOWNLOAD_TIMEOUT_MS = 60_000;
const REFERER_RULE_ID = 1;
const TIKTOK_VIDEO_HOSTS = ["tiktok.com", "tiktokcdn.com", "tiktokcdn-us.com"];
// Each recording is a bit longer than one clip; the backend scores the clip in its middle.
const RECORDING_MARGIN_SECONDS = 0.6;

export function isTikTokPage(url: string | undefined): boolean {
  if (!url) {
    return false;
  }
  try {
    const { protocol, hostname } = new URL(url);
    return protocol === "https:" && (hostname === "tiktok.com" || hostname.endsWith(".tiktok.com"));
  } catch {
    return false;
  }
}

// Runs inside the TikTok tab through chrome.scripting, so it must not use anything
// from outside its own body. It picks the video that takes up most of the screen,
// which is the one playing on both the feed and a single video page.
function describeVisibleVideo(): PageVideo | null {
  let bestVideo: HTMLVideoElement | null = null;
  let bestArea = 0;

  for (const video of Array.from(document.querySelectorAll("video"))) {
    const box = video.getBoundingClientRect();
    const visibleWidth = Math.min(box.right, window.innerWidth) - Math.max(box.left, 0);
    const visibleHeight = Math.min(box.bottom, window.innerHeight) - Math.max(box.top, 0);
    const visibleArea = Math.max(visibleWidth, 0) * Math.max(visibleHeight, 0);

    if (visibleArea > bestArea) {
      bestVideo = video;
      bestArea = visibleArea;
    }
  }

  if (!bestVideo) {
    return null;
  }

  // Mark the video so the recording step can find the same element again.
  for (const marked of Array.from(document.querySelectorAll("[data-ai-video-detector-target]"))) {
    marked.removeAttribute("data-ai-video-detector-target");
  }
  bestVideo.setAttribute("data-ai-video-detector-target", "");

  const sourceElements = Array.from(bestVideo.querySelectorAll("source")).map((element) => element.src);
  const candidates = [bestVideo.currentSrc, bestVideo.src, ...sourceElements];
  const source = candidates.find((candidate) => candidate.startsWith("https://")) ?? candidates.find(Boolean) ?? "";

  // On a video page the ID is in the address bar. In the feed it is in a link
  // to the video somewhere around the player, so walk up a few levels to find it.
  let videoId = window.location.pathname.match(/\/video\/(\d+)/)?.[1] ?? null;
  let title = "";
  let container: HTMLElement | null = bestVideo.parentElement;

  for (let level = 0; container && level < 12; level += 1) {
    if (!videoId) {
      const link = container.querySelector<HTMLAnchorElement>('a[href*="/video/"]');
      videoId = link?.href.match(/\/video\/(\d+)/)?.[1] ?? null;
    }
    if (!title) {
      const description = container.querySelector('[data-e2e*="video-desc"]');
      title = description?.textContent?.trim() ?? "";
    }
    if (videoId && title) {
      break;
    }
    container = container.parentElement;
  }

  return { source, videoId, title: title || document.title, duration: bestVideo.duration };
}

export async function findVideoOnPage(tabId: number): Promise<PageVideo> {
  const [injection] = await chrome.scripting.executeScript({ target: { tabId }, func: describeVisibleVideo });
  const video = injection?.result as PageVideo | null | undefined;

  if (!video) {
    throw new Error("No video found on this page. Scroll to a video and try again.");
  }
  return video;
}

export function hasDownloadableFile(video: PageVideo): boolean {
  return video.source.startsWith("https://");
}

// TikTok's video servers turn away requests that do not come from tiktok.com.
// This rule adds the Referer header, but only to requests made by this extension.
async function allowVideoRequestsFromExtension(): Promise<void> {
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: [REFERER_RULE_ID],
    addRules: [
      {
        id: REFERER_RULE_ID,
        priority: 1,
        action: {
          type: chrome.declarativeNetRequest.RuleActionType.MODIFY_HEADERS,
          requestHeaders: [
            {
              header: "Referer",
              operation: chrome.declarativeNetRequest.HeaderOperation.SET,
              value: "https://www.tiktok.com/",
            },
          ],
        },
        condition: {
          initiatorDomains: [chrome.runtime.id],
          requestDomains: TIKTOK_VIDEO_HOSTS,
          resourceTypes: [chrome.declarativeNetRequest.ResourceType.XMLHTTPREQUEST],
        },
      },
    ],
  });
}

async function readWithSizeLimit(response: Response): Promise<Blob> {
  const declaredSize = Number(response.headers.get("Content-Length") ?? 0);
  if (declaredSize > MAX_VIDEO_BYTES) {
    throw new Error("This video is too large to scan.");
  }
  if (!response.body) {
    return response.blob();
  }

  // Count the bytes as they arrive, because Content-Length can be missing.
  const reader = response.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let receivedBytes = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    receivedBytes += value.byteLength;
    if (receivedBytes > MAX_VIDEO_BYTES) {
      await reader.cancel();
      throw new Error("This video is too large to scan.");
    }
    // Fetch streams never hand out shared memory, so this narrowing is safe.
    chunks.push(value as Uint8Array<ArrayBuffer>);
  }

  return new Blob(chunks, { type: response.headers.get("Content-Type") ?? "video/mp4" });
}

export async function downloadVideo(source: string): Promise<Blob> {
  await allowVideoRequestsFromExtension();

  let response: Response;
  try {
    // credentials: "include" sends the user's own TikTok cookies, just like the player does.
    response = await fetch(source, { credentials: "include", signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS) });
  } catch {
    throw new Error("Could not load the video from TikTok. Check your connection and try again.");
  }

  if (!response.ok) {
    throw new Error(`TikTok refused to send the video (HTTP ${response.status}). Reload the page and try again.`);
  }
  return readWithSizeLimit(response);
}

// Same positions as segment_starts in backend/app/segments.py: clips are centred
// evenly over the video, here widened by the recording margin.
export function recordingStarts(duration: number, recordSeconds: number, count: number): number[] {
  if (duration <= recordSeconds) {
    return [0];
  }

  const latestStart = duration - recordSeconds;
  const starts = new Set<number>();
  for (let index = 0; index < count; index += 1) {
    const center = (duration * (index + 0.5)) / count;
    const start = Math.min(Math.max(center - recordSeconds / 2, 0), latestStart);
    starts.add(Math.round(start * 1000) / 1000);
  }
  return [...starts].sort((first, second) => first - second);
}

// Runs inside the TikTok tab, so like describeVisibleVideo it only uses what is in
// its own body. It records the marked video at each start time, then puts the
// video back where the user was watching. The clips come back as data: URLs
// because scripting results have to be plain JSON.
async function recordClipsInPage(starts: number[], recordSeconds: number): Promise<RecordingResult> {
  const video = document.querySelector<HTMLVideoElement>("video[data-ai-video-detector-target]");
  if (!video) {
    return { error: "The video is no longer on the page. Scan again." };
  }

  const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((type) =>
    MediaRecorder.isTypeSupported(type),
  );
  if (!mimeType) {
    return { error: "This browser cannot record video." };
  }

  function waitForEvent(target: EventTarget, eventName: string, timeoutMs: number): Promise<void> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`timed out waiting for "${eventName}"`)), timeoutMs);
      target.addEventListener(
        eventName,
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
    });
  }

  function readAsDataUrl(blob: Blob): Promise<string> {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    });
  }

  const wasPaused = video.paused;
  const wasMuted = video.muted;
  const originalTime = video.currentTime;
  const clips: string[] = [];

  try {
    // captureStream is missing from TypeScript's DOM types, but every Chromium browser has it.
    const stream = (video as HTMLVideoElement & { captureStream(): MediaStream }).captureStream();
    video.muted = true;

    for (const start of starts) {
      video.pause();
      const seeked = waitForEvent(video, "seeked", 10_000);
      video.currentTime = start;
      await seeked;

      const recorder = new MediaRecorder(new MediaStream(stream.getVideoTracks()), {
        mimeType,
        videoBitsPerSecond: 8_000_000,
      });
      const chunks: Blob[] = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunks.push(event.data);
        }
      };
      const stopped = waitForEvent(recorder, "stop", recordSeconds * 1000 + 15_000);

      await video.play();
      recorder.start();
      const secondsLeft = Math.min(recordSeconds, video.duration - start);
      await new Promise((resolve) => setTimeout(resolve, secondsLeft * 1000));
      recorder.stop();
      await stopped;
      video.pause();

      clips.push(await readAsDataUrl(new Blob(chunks, { type: mimeType })));
    }
  } catch (error) {
    return { error: `Could not record the video: ${error instanceof Error ? error.message : String(error)}` };
  } finally {
    video.muted = wasMuted;
    video.currentTime = originalTime;
    if (!wasPaused) {
      video.play().catch(() => undefined);
    }
  }

  return { clips };
}

export async function recordClips(
  tabId: number,
  video: PageVideo,
  clipsPerVideo: number,
  clipSeconds: number,
): Promise<Blob[]> {
  if (!Number.isFinite(video.duration) || video.duration <= 0) {
    throw new Error("The video has not loaded yet. Let it play for a moment and try again.");
  }

  const recordSeconds = clipSeconds + RECORDING_MARGIN_SECONDS;
  const starts = recordingStarts(video.duration, recordSeconds, clipsPerVideo);
  const [injection] = await chrome.scripting.executeScript({
    target: { tabId },
    func: recordClipsInPage,
    args: [starts, recordSeconds],
  });
  const result = injection?.result as RecordingResult | undefined;

  if (!result) {
    throw new Error("Could not record the video. Reload the page and try again.");
  }
  if ("error" in result) {
    throw new Error(result.error);
  }
  return Promise.all(result.clips.map(async (dataUrl) => (await fetch(dataUrl)).blob()));
}
