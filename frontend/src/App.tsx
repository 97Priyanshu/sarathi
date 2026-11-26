import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { streamChat } from "./api/chatStream";
import { AnswerText } from "./components/AnswerText";
import { CitationsPanel } from "./components/CitationsPanel";
import { FeedbackControls } from "./components/FeedbackControls";
import type { ChatMessage, HistoryTurn, MessageFeedback, SourceItem } from "./types";

const EXAMPLE_QUESTIONS: Array<{ label: string; lang: string }> = [
  {
    label: "लाड़ली बहना योजना के लिए पात्रता क्या है?",
    lang: "HI",
  },
  {
    label: "PM-KISAN योजना में कितनी किस्त और राशि मिलती है?",
    lang: "HI",
  },
  {
    label: "What are the eligibility criteria for Ladli Behna Yojana?",
    lang: "EN",
  },
  {
    label: "How can a farmer apply for PM-KISAN Samman Nidhi?",
    lang: "EN",
  },
];

export function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [activeSources, setActiveSources] = useState<SourceItem[]>([]);
  const [highlightedCitation, setHighlightedCitation] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const handleSelectCitation = (index: number) => {
    setHighlightedCitation((prev) => (prev === index ? null : index));
  };

  const sendQuestion = async (rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (!question || isLoading) {
      return;
    }

    setErrorBanner(null);
    setHighlightedCitation(null);
    setActiveSources([]);
    setInput("");
    setIsLoading(true);

    const history: HistoryTurn[] = messages
      .filter((m) => !m.isStreaming && !m.error && m.content.trim().length > 0)
      .map((m) => ({ role: m.role, content: m.content }))
      .slice(-6);

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: question,
    };
    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      sources: [],
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        question,
        {
          onSources: (sources, abstained) => {
            setActiveSources(sources);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, sources, abstained } : m,
              ),
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + token } : m,
              ),
            );
          },
          onDone: (abstained, queryLogId) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, abstained, queryLogId, isStreaming: false }
                  : m,
              ),
            );
          },
          onError: (detail) => {
            setErrorBanner(detail);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, error: detail, isStreaming: false }
                  : m,
              ),
            );
          },
        },
        controller.signal,
        history,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, isStreaming: false } : m,
          ),
        );
      } else {
        const message =
          err instanceof Error ? err.message : "Unable to reach the server.";
        setErrorBanner(message);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, error: message, isStreaming: false }
              : m,
          ),
        );
      }
    } finally {
      abortRef.current = null;
      setIsLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void sendQuestion(input);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendQuestion(input);
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <div className="flex items-center gap-2">
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-sm font-bold text-white">
                सा
              </span>
              <h1 className="text-lg font-bold tracking-tight text-slate-900">
                Sarathi <span className="font-medium text-slate-500">· सारथी</span>
              </h1>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              MP &amp; Central Government Schemes Assistant (Hindi, English, Hinglish)
            </p>
          </div>
          <p className="rounded-lg bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 ring-1 ring-amber-200/80">
            Informational only; verify with the official office.
          </p>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-4 sm:px-6 lg:py-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_380px] xl:grid-cols-[minmax(0,1fr)_420px] items-start">
          {/* Chat Column */}
          <section
            aria-label="Chat"
            className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden"
          >
            {/* Example Question Chips */}
            <div className="border-b border-slate-100 bg-slate-50/70 px-4 py-3">
              <p className="mb-2 text-xs font-medium text-slate-500">
                Try an example question:
              </p>
              <div className="flex flex-wrap gap-2">
                {EXAMPLE_QUESTIONS.map((q) => (
                  <button
                    key={q.label}
                    type="button"
                    disabled={isLoading}
                    onClick={() => void sendQuestion(q.label)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-left text-xs font-medium text-slate-700 shadow-2xs transition hover:border-indigo-300 hover:bg-indigo-50/60 hover:text-indigo-700 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
                  >
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                      {q.lang}
                    </span>
                    <span>{q.label}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Messages List */}
            <div className="flex-1 space-y-4 overflow-y-auto px-4 py-5 min-h-[340px] max-h-[60vh] lg:max-h-[calc(100vh-22rem)]">
              {messages.length === 0 ? (
                <div className="flex h-full min-h-[240px] flex-col items-center justify-center text-center px-4">
                  <p className="text-base font-semibold text-slate-800">
                    Ask about MP or Central Government schemes
                  </p>
                  <p className="mt-1 max-w-md text-xs text-slate-500">
                    आप हिंदी, English या Hinglish में प्रश्न पूछ सकते हैं। उत्तर केवल आधिकारिक दस्तावेज़ों के आधार पर संदर्भों [n] के साथ दिए जाते हैं।
                  </p>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex ${
                      msg.role === "user" ? "justify-end" : "justify-start"
                    }`}
                  >
                    <div
                      className={`max-w-[92%] sm:max-w-[85%] rounded-2xl px-4 py-3 ${
                        msg.role === "user"
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100/90 text-slate-900 border border-slate-200/70"
                      }`}
                    >
                      {msg.role === "user" ? (
                        <p className="whitespace-pre-wrap break-words text-[15px] leading-relaxed">
                          {msg.content}
                        </p>
                      ) : (
                        <>
                          {msg.content.length === 0 && msg.isStreaming ? (
                            <div className="flex items-center gap-2 text-xs text-slate-500">
                              <span className="h-2 w-2 animate-ping rounded-full bg-indigo-500" />
                              <span>Searching official documents &amp; generating answer…</span>
                            </div>
                          ) : (
                            <AnswerText
                              content={msg.content}
                              sources={msg.sources}
                              highlightedIndex={highlightedCitation}
                              onSelectCitation={handleSelectCitation}
                              isStreaming={msg.isStreaming}
                            />
                          )}

                          {msg.error && (
                            <p className="mt-2 rounded-lg bg-red-50 px-2.5 py-1.5 text-xs text-red-700 ring-1 ring-red-200">
                              {msg.error}
                            </p>
                          )}

                          {!msg.isStreaming && msg.sources && msg.sources.length > 0 && (
                            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-slate-200/80 pt-2">
                              <span className="text-[11px] font-medium text-slate-500">
                                Sources:
                              </span>
                              {msg.sources.map((src) => (
                                <button
                                  key={src.chunk_id}
                                  type="button"
                                  onClick={() => handleSelectCitation(src.index)}
                                  className={`rounded px-1.5 py-0.5 text-[11px] font-semibold transition cursor-pointer ${
                                    highlightedCitation === src.index
                                      ? "bg-indigo-600 text-white"
                                      : "bg-white text-indigo-700 ring-1 ring-slate-200 hover:bg-indigo-50"
                                  }`}
                                >
                                  [{src.index}] {src.title} (p.{src.page})
                                </button>
                              ))}
                            </div>
                          )}

                          {!msg.isStreaming && !msg.error && msg.queryLogId && (
                            <FeedbackControls
                              queryLogId={msg.queryLogId}
                              submittedFeedback={msg.feedback}
                              onSubmitted={(feedback: MessageFeedback) => {
                                setMessages((prev) =>
                                  prev.map((m) =>
                                    m.id === msg.id ? { ...m, feedback } : m,
                                  ),
                                );
                              }}
                            />
                          )}
                        </>
                      )}
                    </div>
                  </div>
                ))
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Error Banner */}
            {errorBanner && (
              <div
                role="alert"
                className="mx-4 mb-3 flex items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800"
              >
                <span>{errorBanner}</span>
                <button
                  type="button"
                  onClick={() => setErrorBanner(null)}
                  className="shrink-0 font-semibold text-red-700 hover:underline cursor-pointer"
                >
                  Dismiss
                </button>
              </div>
            )}

            {/* Input Form */}
            <form
              onSubmit={handleSubmit}
              className="border-t border-slate-200 bg-white p-3 sm:p-4"
            >
              <div className="flex items-end gap-2">
                <textarea
                  rows={2}
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask in Hindi, English, or Hinglish… (Enter to send)"
                  disabled={isLoading}
                  className="flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-200 disabled:opacity-60"
                />
                {isLoading ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    className="h-11 shrink-0 rounded-xl bg-rose-600 px-4 text-sm font-semibold text-white transition hover:bg-rose-700 cursor-pointer"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={input.trim().length === 0}
                    className="h-11 shrink-0 rounded-xl bg-indigo-600 px-5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 cursor-pointer"
                  >
                    Send
                  </button>
                )}
              </div>
            </form>
          </section>

          {/* Citations Column */}
          <CitationsPanel
            sources={activeSources}
            highlightedIndex={highlightedCitation}
            onSelectCitation={handleSelectCitation}
          />
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-xs text-slate-500">
        Informational only; verify with the official office.
      </footer>
    </div>
  );
}

export default App;
