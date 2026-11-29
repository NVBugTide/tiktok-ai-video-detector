import { Progress } from "./ui/progress";
import { Verdict } from "./Verdict";
import type { ScanResult, Verdict as VerdictValue } from "../types";

function classifyClip(score: number, thresholds: ScanResult["thresholds"]): VerdictValue {
  if (score >= thresholds.likely_ai) {
    return "likely_ai";
  }
  if (score >= thresholds.uncertain) {
    return "uncertain";
  }
  return "likely_real";
}

function clipLabel(index: number, count: number): string {
  if (count === 3) {
    return ["Start", "Middle", "End"][index];
  }
  return `Clip ${index + 1} of ${count}`;
}

// The backend scores a few short clips spread over the video. Showing each one
// makes it visible when only part of a video looks generated.
export function ClipBreakdown({ result }: { result: ScanResult }) {
  const count = result.clip_scores.length;

  return (
    <section className="space-y-2 border-b p-4">
      {result.clip_scores.map((score, index) => (
        <div key={index}>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-xs text-ai-mid">{clipLabel(index, count)}</span>
            <Verdict verdict={classifyClip(score, result.thresholds)} />
          </div>
          <Progress value={Math.round(score * 100)} className="h-1 bg-white/8" />
        </div>
      ))}
    </section>
  );
}
