export type Verdict = "likely_ai" | "uncertain" | "likely_real";

// Mirrors PredictionResponse in backend/app/schemas.py.
export type ScanResult = {
  video_id: string | null;
  ai_score: number;
  verdict: Verdict;
  clip_scores: number[];
  thresholds: {
    likely_ai: number;
    uncertain: number;
  };
  model_version: string;
  cached: boolean;
  processing_seconds: number;
};

export type ScanRecord = {
  id: string;
  title: string;
  scannedAt: number;
  verdict: Verdict;
};
