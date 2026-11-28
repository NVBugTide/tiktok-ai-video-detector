import { Progress } from "./ui/progress";
import { Verdict } from "./Verdict";
import type { Signal } from "../types";

const AI_THRESHOLD = 50;

export function SignalBreakdown({ signals }: { signals: Signal[] }) {
  return (
    <section className="space-y-2 border-b p-4">
      {signals.map(({ label, value }) => (
        <div key={label}>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-xs text-ai-mid">{label}</span>
            <Verdict isAI={value >= AI_THRESHOLD} />
          </div>
          <Progress value={value} className="h-1 bg-white/8" />
        </div>
      ))}
    </section>
  );
}
