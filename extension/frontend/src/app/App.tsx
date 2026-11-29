import { useEffect, useState } from "react";
import { Scan } from "lucide-react";
import { Button } from "./components/ui/button";
import { Header } from "./components/Header";
import { ScanStatus } from "./components/ScanStatus";
import { ClipBreakdown } from "./components/ClipBreakdown";
import { ScanHistory } from "./components/ScanHistory";
import { getScoringSettings, scoreRecordedClips, scoreVideo } from "./api";
import { addToHistory, loadHistory } from "./history";
import { downloadVideo, findVideoOnPage, hasDownloadableFile, isTikTokPage, recordClips } from "./tiktok";
import type { PageVideo } from "./tiktok";
import type { ScanRecord, ScanResult } from "./types";

const MAX_TITLE_LENGTH = 80;

async function getActiveTab(): Promise<chrome.tabs.Tab> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id || !isTikTokPage(tab.url)) {
    throw new Error("Open a TikTok video in this tab, then press Scan.");
  }
  return tab;
}

// The video always comes from the user's own tab, so the server never downloads from TikTok.
async function scanPageVideo(tabId: number, pageVideo: PageVideo, showProgress: (message: string) => void): Promise<ScanResult> {
  if (hasDownloadableFile(pageVideo)) {
    showProgress("Reading the video...");
    const videoFile = await downloadVideo(pageVideo.source).catch(() => null);
    if (videoFile) {
      showProgress("Analyzing...");
      return scoreVideo(videoFile, pageVideo.videoId);
    }
    // TikTok refused to hand over the file, so record the clips instead.
  }

  // Asking the backend first also confirms it is running before the video starts jumping around.
  const { clipsPerVideo, clipSeconds } = await getScoringSettings();
  showProgress("Recording clips from the video...");
  const clips = await recordClips(tabId, pageVideo, clipsPerVideo, clipSeconds);

  showProgress("Analyzing...");
  return scoreRecordedClips(clips, pageVideo.videoId);
}

export default function App() {
  const [result, setResult] = useState<ScanResult | null>(null);
  const [history, setHistory] = useState<ScanRecord[]>([]);
  const [progressMessage, setProgressMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    loadHistory().then(setHistory);
  }, []);

  async function handleScan() {
    setResult(null);
    setErrorMessage(null);

    try {
      setProgressMessage("Finding the video...");
      const tab = await getActiveTab();
      const pageVideo = await findVideoOnPage(tab.id!);
      const scan = await scanPageVideo(tab.id!, pageVideo, setProgressMessage);
      setResult(scan);

      const record: ScanRecord = {
        id: pageVideo.videoId ?? Date.now().toString(),
        title: pageVideo.title.slice(0, MAX_TITLE_LENGTH) || "TikTok video",
        scannedAt: Date.now(),
        verdict: scan.verdict,
      };
      setHistory(await addToHistory(record));
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Something went wrong. Please try again.");
    } finally {
      setProgressMessage(null);
    }
  }

  const isScanning = progressMessage !== null;

  return (
    <main>
      <Header />
      <ScanStatus result={result} progressMessage={progressMessage} errorMessage={errorMessage} />
      {result && <ClipBreakdown result={result} />}

      <section className="border-b p-4">
        <Button
          onClick={handleScan}
          disabled={isScanning}
          className="h-10 w-full rounded-xl font-semibold tracking-wide"
        >
          <Scan className={isScanning ? "animate-spin" : undefined} />
          {isScanning ? "Scanning..." : "Scan Current Video"}
        </Button>
      </section>

      <ScanHistory history={history} />
    </main>
  );
}
