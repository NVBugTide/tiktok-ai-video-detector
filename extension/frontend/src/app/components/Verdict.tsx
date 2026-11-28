import { cn } from "./ui/utils";

type VerdictProps = {
  isAI: boolean;
  className?: string;
};

export function Verdict({ isAI, className }: VerdictProps) {
  return (
    <span className={cn("text-xs font-medium", isAI ? "text-ai-red" : "text-ai-lime", className)}>
      {isAI ? "AI" : "Authentic"}
    </span>
  );
}
