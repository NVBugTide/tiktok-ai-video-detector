import { cn } from "./ui/utils";
import type { Verdict as VerdictValue } from "../types";

export const VERDICT_STYLES: Record<VerdictValue, { label: string; color: string }> = {
  likely_ai: { label: "Likely AI", color: "text-ai-red" },
  uncertain: { label: "Uncertain", color: "text-ai-amber" },
  likely_real: { label: "Likely real", color: "text-ai-lime" },
};

type VerdictProps = {
  verdict: VerdictValue;
  className?: string;
};

export function Verdict({ verdict, className }: VerdictProps) {
  const { label, color } = VERDICT_STYLES[verdict];

  return <span className={cn("text-xs font-medium", color, className)}>{label}</span>;
}
