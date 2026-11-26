import { useState, type FormEvent } from "react";
import { submitFeedback } from "../api/feedback";
import type { MessageFeedback } from "../types";

interface FeedbackControlsProps {
  queryLogId: string;
  submittedFeedback?: MessageFeedback;
  onSubmitted: (feedback: MessageFeedback) => void;
}

export function FeedbackControls({
  queryLogId,
  submittedFeedback,
  onSubmitted,
}: FeedbackControlsProps) {
  const [showCommentBox, setShowCommentBox] = useState(false);
  const [comment, setComment] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = async (rating: "up" | "down", commentText?: string) => {
    setError(null);
    setIsSubmitting(true);
    try {
      await submitFeedback(queryLogId, rating, commentText);
      const cleaned = commentText?.trim();
      onSubmitted({ rating, comment: cleaned || undefined });
      setShowCommentBox(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save feedback.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDownSubmit = (e: FormEvent) => {
    e.preventDefault();
    void send("down", comment);
  };

  if (submittedFeedback) {
    return (
      <div className="mt-2 flex items-center gap-2 text-[11px] text-slate-500">
        <span>
          {submittedFeedback.rating === "up"
            ? "👍 Marked helpful"
            : "👎 Feedback recorded — thank you"}
        </span>
      </div>
    );
  }

  return (
    <div className="mt-2">
      <div className="flex items-center gap-1.5">
        <span className="text-[11px] text-slate-500">Helpful?</span>
        <button
          type="button"
          disabled={isSubmitting}
          onClick={() => void send("up")}
          aria-label="Thumbs up"
          className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-xs text-slate-600 transition hover:border-emerald-300 hover:bg-emerald-50 hover:text-emerald-700 disabled:opacity-50 cursor-pointer"
        >
          👍
        </button>
        <button
          type="button"
          disabled={isSubmitting}
          onClick={() => {
            setError(null);
            setShowCommentBox((prev) => !prev);
          }}
          aria-label="Thumbs down"
          className={`rounded-md border px-2 py-0.5 text-xs transition disabled:opacity-50 cursor-pointer ${
            showCommentBox
              ? "border-rose-300 bg-rose-50 text-rose-700"
              : "border-slate-200 bg-white text-slate-600 hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700"
          }`}
        >
          👎
        </button>
      </div>

      {showCommentBox && (
        <form onSubmit={handleDownSubmit} className="mt-2 space-y-2">
          <textarea
            rows={2}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="What was wrong or missing? (optional)"
            disabled={isSubmitting}
            maxLength={2000}
            className="w-full resize-none rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-200"
          />
          <div className="flex items-center gap-2">
            <button
              type="submit"
              disabled={isSubmitting}
              className="rounded-lg bg-rose-600 px-3 py-1 text-xs font-medium text-white transition hover:bg-rose-700 disabled:opacity-50 cursor-pointer"
            >
              {isSubmitting ? "Submitting…" : "Submit"}
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => setShowCommentBox(false)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {error && (
        <p className="mt-1.5 text-[11px] text-red-600">{error}</p>
      )}
    </div>
  );
}
