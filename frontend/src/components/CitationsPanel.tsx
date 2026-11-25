import { useEffect, useRef } from "react";
import type { SourceItem } from "../types";

interface CitationsPanelProps {
  sources: SourceItem[];
  highlightedIndex: number | null;
  onSelectCitation: (index: number) => void;
}

export function CitationsPanel({
  sources,
  highlightedIndex,
  onSelectCitation,
}: CitationsPanelProps) {
  const cardRefs = useRef<Record<number, HTMLElement | null>>({});

  useEffect(() => {
    if (highlightedIndex === null) {
      return;
    }
    const target = cardRefs.current[highlightedIndex];
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightedIndex]);

  return (
    <aside
      id="citations-panel"
      aria-label="Citations"
      className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-sm"
    >
      <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Citations</h2>
          <p className="text-xs text-slate-500">
            Click a [n] marker in the answer to highlight its source
          </p>
        </div>
        {sources.length > 0 && (
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
            {sources.length} {sources.length === 1 ? "source" : "sources"}
          </span>
        )}
      </div>

      <div className="space-y-3 p-4 lg:max-h-[calc(100vh-14rem)] lg:overflow-y-auto">
        {sources.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-5 text-center text-xs text-slate-500">
            Retrieved document passages and official source links will appear here when you ask a question.
          </div>
        ) : (
          sources.map((source) => {
            const isHighlighted = highlightedIndex === source.index;
            return (
              <article
                key={source.chunk_id}
                ref={(el) => {
                  cardRefs.current[source.index] = el;
                }}
                onClick={() => onSelectCitation(source.index)}
                className={`cursor-pointer rounded-xl border p-3.5 transition-all ${
                  isHighlighted
                    ? "border-indigo-500 bg-indigo-50/60 ring-2 ring-indigo-200"
                    : "border-slate-200 bg-slate-50/40 hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className={`inline-flex h-6 min-w-6 items-center justify-center rounded-md px-1.5 text-xs font-bold ${
                        isHighlighted
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-200 text-slate-800"
                      }`}
                    >
                      [{source.index}]
                    </span>
                    <h3 className="text-sm font-semibold text-slate-900">
                      {source.title}
                    </h3>
                  </div>
                  <span className="shrink-0 rounded-md bg-white px-2 py-0.5 text-xs font-medium text-slate-600 ring-1 ring-slate-200">
                    Page {source.page}
                  </span>
                </div>

                <p className="mt-2.5 whitespace-pre-wrap break-words text-xs leading-relaxed text-slate-700">
                  {source.passage}
                </p>

                {source.source_url && (
                  <div className="mt-2.5 pt-2 border-t border-slate-200/70">
                    <a
                      href={source.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-800 hover:underline break-all"
                    >
                      <span>Official source</span>
                      <span aria-hidden="true">↗</span>
                    </a>
                  </div>
                )}
              </article>
            );
          })
        )}
      </div>
    </aside>
  );
}
