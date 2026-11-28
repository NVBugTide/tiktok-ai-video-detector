import { AlertCircle, CheckCircle, XCircle } from "lucide-react";
import { cn } from "./ui/utils";
import type { ScanResult } from "../types";

function getStatus(result: ScanResult | null) {
  if (!result) {
    return { Icon: AlertCircle, color: "text-ai-mid", label: "Ready to Scan" };
  }
  if (result.isAI) {
    return { Icon: XCircle, color: "text-ai-red", label: "AI-Generated Video" };
  }
  return { Icon: CheckCircle, color: "text-ai-lime", label: "Authentic Video" };
}

export function ScanStatus({ result }: { result: ScanResult | null }) {
  const { Icon, color, label } = getStatus(result);

  return (
    <section className="border-b px-4 py-6">
      <div className={cn("flex flex-col items-center rounded-xl py-4", !result && "bg-ai-forest")}>
        <Icon className={cn("mb-3 h-10 w-10", color)} />
        <p className="text-base font-medium text-ai-bright">{label}</p>
      </div>
    </section>
  );
}
