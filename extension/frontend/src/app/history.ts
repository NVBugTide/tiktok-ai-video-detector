import type { ScanRecord } from "./types";

// The popup is rebuilt every time it opens, so past scans live in chrome.storage.
const STORAGE_KEY = "scanHistory";
const MAX_RECORDS = 10;

export async function loadHistory(): Promise<ScanRecord[]> {
  const stored = await chrome.storage.local.get(STORAGE_KEY);
  const records = stored[STORAGE_KEY];
  return Array.isArray(records) ? (records as ScanRecord[]) : [];
}

export async function addToHistory(record: ScanRecord): Promise<ScanRecord[]> {
  const previous = await loadHistory();
  // Scanning the same video again moves it to the top instead of listing it twice.
  const others = previous.filter((existing) => existing.id !== record.id);
  const updated = [record, ...others].slice(0, MAX_RECORDS);

  await chrome.storage.local.set({ [STORAGE_KEY]: updated });
  return updated;
}

export function describeTimeAgo(timestamp: number, now = Date.now()): string {
  const minutes = Math.floor((now - timestamp) / 60_000);
  if (minutes < 1) {
    return "Just now";
  }
  if (minutes < 60) {
    return `${minutes} min ago`;
  }

  const hours = Math.floor(minutes / 60);
  if (hours < 24) {
    return hours === 1 ? "1 hour ago" : `${hours} hours ago`;
  }

  const days = Math.floor(hours / 24);
  return days === 1 ? "1 day ago" : `${days} days ago`;
}
