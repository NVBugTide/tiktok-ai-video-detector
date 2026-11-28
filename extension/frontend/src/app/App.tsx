import { useState } from "react";
import { Scan } from "lucide-react";
import { Button } from "./components/ui/button";
import { Header } from "./components/Header";
import { ScanStatus } from "./components/ScanStatus";
import { SignalBreakdown } from "./components/SignalBreakdown";
import { ScanHistory } from "./components/ScanHistory";
import type { ScanRecord, ScanResult } from "./types";

const SAMPLE_HISTORY: ScanRecord[] = [
  { id: "1", title: "Product Review - Tech Gadget 2026", timestamp: "2 hours ago", isAI: true },
  { id: "2", title: "Travel Vlog - Beach Sunset", timestamp: "5 hours ago", isAI: false },
  { id: "3", title: "Tutorial - Web Development", timestamp: "1 day ago", isAI: true },
];

const MAX_HISTORY = 5;

function randomBetween(min: number, max: number) {
  return Math.floor(Math.random() * (max - min)) + min;
}

function mockScan(): ScanResult {
  return {
    isAI: Math.random() > 0.5,
    signals: [
      { label: "Visual Analysis", value: randomBetween(70, 100) },
      { label: "Audio Analysis", value: randomBetween(60, 90) },
      { label: "Metadata Check", value: randomBetween(60, 100) },
    ],
  };
}

export default function App() {
  const [isScanning, setIsScanning] = useState(false);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [history, setHistory] = useState<ScanRecord[]>(SAMPLE_HISTORY);

  function handleScan() {
    setIsScanning(true);

    setTimeout(() => {
      const scan = mockScan();
      const record: ScanRecord = {
        id: Date.now().toString(),
        title: "Current Video",
        timestamp: "Just now",
        isAI: scan.isAI,
      };

      setResult(scan);
      setHistory((prev) => [record, ...prev].slice(0, MAX_HISTORY));
      setIsScanning(false);
    }, 2000);
  }

  return (
    <main>
      <Header />
      <ScanStatus result={result} />
      {result && <SignalBreakdown signals={result.signals} />}

      <section className="border-b p-4">
        <Button
          onClick={handleScan}
          disabled={isScanning}
          className="h-10 w-full rounded-xl font-semibold tracking-wide"
        >
          <Scan className={isScanning ? "animate-spin" : undefined} />
          {isScanning ? "Scanning..." : "Scan Current Video"}
        </Button>
      </section>

      <ScanHistory history={history} />
    </main>
  );
}
