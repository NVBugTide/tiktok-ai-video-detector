import { Settings, Shield } from "lucide-react";

export function Header() {
  return (
    <header className="flex items-center justify-between border-b px-4 py-3">
      <div className="flex items-center gap-2">
        <Shield className="h-5 w-5 text-ai-lime" />
        <h1 className="text-sm font-semibold leading-tight text-ai-white">AI Video Detector</h1>
      </div>

      <button className="rounded p-1 text-ai-white">
        <Settings className="h-4 w-4" />
      </button>
    </header>
  );
}
