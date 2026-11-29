import { AlertCircle, AlertTriangle, CheckCircle, HelpCircle, Loader2, XCircle } from "lucide-react";
import { cn } from "./ui/utils";
import type { ScanResult, Verdict } from "../types";

type ScanStatusProps = {
  result: ScanResult | null;
  progressMessage: string | null;
  errorMessage: string | null;
};

// The model gives a score, not a guarantee, so the wording stays careful,
// especially for videos where it found nothing.
const VERDICT_DISPLAY: Record<Verdict, { Icon: typeof XCircle; color: string; label: string }> = {
  likely_ai: { Icon: XCircle, color: "text-ai-red", label: "Likely AI-Generated" },
  uncertain: { Icon: HelpCircle, color: "text-ai-amber", label: "Can't Tell for Sure" },
  likely_real: { Icon: CheckCircle, color: "text-ai-lime", label: "No Clear Signs of AI" },
};

function describeResult(result: ScanResult): string {
  const clips = result.clip_scores.length === 1 ? "1 clip" : `${result.clip_scores.length} clips`;
  const cached = result.cached ? " · cached" : "";
  // Only the calibrated probability deserves a percent sign; the raw score is just a ranking.
  if (result.probability === null || result.probability === undefined) {
    return `AI score ${Math.round(result.ai_score * 100)}/100 from ${clips}${cached}`;
  }
  return `${Math.round(result.probability * 100)}% chance of AI from ${clips}${cached}`;
}

export function ScanStatus({ result, progressMessage, errorMessage }: ScanStatusProps) {
  let display = { Icon: AlertCircle, color: "text-ai-mid", label: "Ready to Scan" };
  let detail: string | null = "Open a TikTok video and press Scan.";
  let spin = false;

  if (progressMessage) {
    display = { Icon: Loader2, color: "text-ai-mid", label: "Scanning..." };
    detail = progressMessage;
    spin = true;
  } else if (errorMessage) {
    display = { Icon: AlertTriangle, color: "text-ai-red", label: "Scan Failed" };
    detail = errorMessage;
  } else if (result) {
    display = VERDICT_DISPLAY[result.verdict];
    detail = describeResult(result);
  }

  const { Icon, color, label } = display;
  const isIdle = !result && !progressMessage && !errorMessage;

  return (
    <section className="border-b px-4 py-6">
      <div className={cn("flex flex-col items-center rounded-xl px-3 py-4 text-center", isIdle && "bg-ai-forest")}>
        <Icon className={cn("mb-3 h-10 w-10", color, spin && "animate-spin")} />
        <p className="text-base font-medium text-ai-bright">{label}</p>
        {detail && <p className="mt-1 text-xs text-ai-mid">{detail}</p>}
      </div>
    </section>
  );
}
