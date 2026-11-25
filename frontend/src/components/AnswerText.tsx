import type { SourceItem } from "../types";

interface AnswerTextProps {
  content: string;
  sources?: SourceItem[];
  highlightedIndex: number | null;
  onSelectCitation: (index: number) => void;
  isStreaming?: boolean;
}

const CITATION_SPLIT_RE = /(\[\d+\])/g;
const CITATION_NUM_RE = /^\[(\d+)\]$/;

export function AnswerText({
  content,
  sources,
  highlightedIndex,
  onSelectCitation,
  isStreaming = false,
}: AnswerTextProps) {
  const validIndices = new Set((sources ?? []).map((s) => s.index));
  const parts = content.split(CITATION_SPLIT_RE);

  return (
    <div className="whitespace-pre-wrap break-words text-[15px] leading-relaxed text-slate-800">
      {parts.map((part, idx) => {
        const match = CITATION_NUM_RE.exec(part);
        if (!match) {
          return <span key={idx}>{part}</span>;
        }

        const citationNum = Number(match[1]);
        const isKnown = validIndices.size === 0 || validIndices.has(citationNum);
        const isActive = highlightedIndex === citationNum;

        if (!isKnown) {
          return <span key={idx}>{part}</span>;
        }

        return (
          <button
            key={idx}
            type="button"
            onClick={() => onSelectCitation(citationNum)}
            aria-label={`Highlight source ${citationNum}`}
            className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 text-xs font-semibold transition-colors cursor-pointer ${
              isActive
                ? "bg-indigo-600 text-white ring-2 ring-indigo-300"
                : "bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
            }`}
          >
            [{citationNum}]
          </button>
        );
      })}
      {isStreaming && (
        <span
          className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-500 align-middle"
          aria-hidden="true"
        />
      )}
    </div>
  );
}
