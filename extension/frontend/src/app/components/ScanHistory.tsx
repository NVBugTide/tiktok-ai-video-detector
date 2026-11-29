import { Video } from "lucide-react";
import { ScrollArea } from "./ui/scroll-area";
import { Verdict } from "./Verdict";
import { describeTimeAgo } from "../history";
import type { ScanRecord } from "../types";

export function ScanHistory({ history }: { history: ScanRecord[] }) {
  return (
    <section>
      <h2 className="px-4 pt-3 pb-2 text-xs font-medium text-ai-mid">Recent Scans</h2>

      {history.length === 0 ? (
        <p className="px-4 pb-4 text-xs text-ai-mid">No scans yet.</p>
      ) : (
        <ScrollArea className="h-44">
          <ul className="px-4 pb-4">
            {history.map((record) => (
              <li
                key={record.id}
                className="flex items-center justify-between border-t border-white/6 py-2.5 first:border-t-0"
              >
                <div className="flex min-w-0 flex-1 items-center gap-2">
                  <Video className="h-3.5 w-3.5 shrink-0 text-ai-mid" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs text-ai-white">{record.title}</p>
                    <p className="text-xs text-ai-mid">{describeTimeAgo(record.scannedAt)}</p>
                  </div>
                </div>
                <Verdict verdict={record.verdict} className="ml-3 shrink-0" />
              </li>
            ))}
          </ul>
        </ScrollArea>
      )}
    </section>
  );
}
