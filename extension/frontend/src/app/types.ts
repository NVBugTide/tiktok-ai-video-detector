export type Signal = {
  label: string;
  value: number;
};

export type ScanResult = {
  isAI: boolean;
  signals: Signal[];
};

export type ScanRecord = {
  id: string;
  title: string;
  timestamp: string;
  isAI: boolean;
};
