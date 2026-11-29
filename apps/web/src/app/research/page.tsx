"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import AnswerView, { type Selection } from "@/components/AnswerView";
import CitationPanel from "@/components/CitationPanel";
import ToolSteps, { type Step } from "@/components/ToolSteps";
import {
  type AgentDone,
  type AgentEvent,
  type Conversation,
  type StoredMessage,
  UnauthorizedError,
  createConversation,
  getConversation,
  listConversations,
  streamMessage,
} from "@/lib/api";

const ACCESS_KEY_STORAGE = "alphalens.accessKey";

const EXAMPLES = [
  "Rank all companies by fiscal 2025 operating margin",
  "What are Nvidia's biggest risks and how fast did its revenue grow?",
  "Compare Apple and Microsoft net margins and explain the difference",
  "What negative news has there been about Nvidia in the last two weeks?",
];

type Turn = {
  question: string;
  steps: Step[];
  draft: string; // text streamed since the last tool call
  result: AgentDone | null;
  error: string | null;
};

/** Saved messages to turns: each user message, with the assistant reply that follows it. */
function toTurns(messages: StoredMessage[]): Turn[] {
  const turns: Turn[] = [];
  for (const m of messages) {
    if (m.role === "user") {
      turns.push({ question: m.content.text, steps: [], draft: "", result: null, error: null });
    } else if (turns.length) {
      const steps: Step[] = m.content.tool_calls.map((c, i) => ({
        id: String(i),
        name: c.name,
        input: c.input,
        result: { summary: c.summary, is_error: c.is_error, sql: c.sql },
      }));
      turns[turns.length - 1] = { ...turns[turns.length - 1], steps, result: m.content };
    }
  }
  return turns.map((t) => (t.result ? t : { ...t, error: "No answer was saved for this question." }));
}

/** Keep the open conversation in the URL (?c=id) so a reload or a shared link reopens it. */
function setUrlConversation(id: string | null) {
  window.history.replaceState(null, "", id ? `?c=${encodeURIComponent(id)}` : window.location.pathname);
}

/** Apply one SSE event to the turn it belongs to (returns a new object for React). */
function applyEvent(turn: Turn, e: AgentEvent): Turn {
  switch (e.event) {
    case "tool_start":
      // Text before a tool call is the model's preamble ("Let me check..."), not the answer.
      return {
        ...turn,
        draft: "",
        steps: [...turn.steps, { id: e.data.id, name: e.data.name, input: e.data.input, result: null }],
      };
    case "tool_end":
      return {
        ...turn,
        steps: turn.steps.map((s) => (s.id === e.data.id ? { ...s, result: e.data } : s)),
      };
    case "text":
      return { ...turn, draft: turn.draft + e.data.text };
    case "done":
      return { ...turn, result: e.data };
    case "error":
      return { ...turn, error: e.data.message };
  }
}

export default function ResearchPage() {
  const [question, setQuestion] = useState("");
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [pageError, setPageError] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState<(Selection & { turn: number }) | null>(null);
  const [accessKey, setAccessKey] = useState("");
  const [needsKey, setNeedsKey] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  function handleError(err: unknown) {
    if (err instanceof UnauthorizedError) setNeedsKey(true);
    setPageError(err instanceof Error ? err.message : String(err));
  }

  async function refreshList(key: string) {
    try {
      setConversations(await listConversations(key));
    } catch (err) {
      handleError(err);
    }
  }

  async function openConversation(id: string, key: string) {
    setPageError(null);
    setSelected(null);
    try {
      const detail = await getConversation(id, key);
      setConversationId(detail.id);
      setTurns(toTurns(detail.messages));
      setUrlConversation(detail.id);
    } catch (err) {
      setUrlConversation(null);
      handleError(err);
    }
  }

  function newConversation() {
    setConversationId(null);
    setTurns([]);
    setSelected(null);
    setPageError(null);
    setUrlConversation(null);
  }

  // localStorage and the URL only exist in the browser, so read them after the first render.
  useEffect(() => {
    const key = window.localStorage.getItem(ACCESS_KEY_STORAGE) ?? "";
    setAccessKey(key);
    void refreshList(key);
    const id = new URLSearchParams(window.location.search).get("c");
    if (id) void openConversation(id, key);
    return () => abortRef.current?.abort(); // stop streaming if the page is left
    // eslint-disable-next-line react-hooks/exhaustive-deps -- run once on load
  }, []);

  function updateAccessKey(value: string) {
    setAccessKey(value);
    window.localStorage.setItem(ACCESS_KEY_STORAGE, value);
  }

  function updateLast(fn: (t: Turn) => Turn) {
    setTurns((ts) => [...ts.slice(0, -1), fn(ts[ts.length - 1])]);
  }

  async function submit(q: string) {
    q = q.trim();
    if (q.length < 3 || loading) return;
    setQuestion("");
    setLoading(true);
    setTurns((ts) => [...ts, { question: q, steps: [], draft: "", result: null, error: null }]);
    setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), 0);

    const key = accessKey.trim();
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      let id = conversationId;
      if (!id) {
        // The first question names the conversation.
        id = (await createConversation(q, key)).id;
        setConversationId(id);
        setUrlConversation(id);
      }
      setPageError(null);
      await streamMessage(id, q, key, (e) => updateLast((t) => applyEvent(t, e)), controller.signal);
    } catch (err) {
      if (err instanceof UnauthorizedError) setNeedsKey(true);
      const message =
        err instanceof DOMException && err.name === "AbortError"
          ? "Stopped."
          : err instanceof Error
            ? err.message
            : String(err);
      updateLast((t) => ({ ...t, error: message }));
    } finally {
      setLoading(false);
      abortRef.current = null;
      void refreshList(key); // new conversation or new order
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault(); // stop the browser from reloading the page
    void submit(question);
  }

  const selTurn = selected ? turns[selected.turn]?.result : null;
  const citation = selTurn && selected ? selTurn.parts[selected.part].citations[selected.citation] : null;
  const source = selTurn && citation ? selTurn.sources[citation.source] : null;

  return (
    <main className="mx-auto max-w-7xl px-6 py-10">
      <header className="mb-6">
        <h1 className="text-2xl font-semibold tracking-tight">AlphaLens Research</h1>
        <p className="text-sm text-neutral-500">
          Ask about SEC filings and reported financials. Claims from filings link to the passage they came
          from.
        </p>
      </header>

      <div className="grid gap-8 lg:grid-cols-[13rem_1fr_20rem]">
        <nav className="text-sm lg:sticky lg:top-6 lg:h-fit">
          <button
            type="button"
            onClick={newConversation}
            disabled={loading}
            className="mb-3 w-full rounded-md border border-neutral-300 px-3 py-1.5 text-left text-sm font-medium hover:bg-neutral-100 disabled:opacity-50 dark:border-neutral-700 dark:hover:bg-neutral-800"
          >
            + New conversation
          </button>
          <ul className="max-h-[70vh] space-y-0.5 overflow-y-auto">
            {conversations.map((c) => (
              <li key={c.id}>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void openConversation(c.id, accessKey.trim())}
                  title={c.title}
                  className={`w-full truncate rounded px-2 py-1 text-left text-xs disabled:opacity-50 ${
                    c.id === conversationId
                      ? "bg-blue-50 font-medium text-blue-700 dark:bg-blue-950/50 dark:text-blue-200"
                      : "text-neutral-600 hover:bg-neutral-100 dark:text-neutral-300 dark:hover:bg-neutral-800"
                  }`}
                >
                  {c.title}
                </button>
              </li>
            ))}
          </ul>
        </nav>

        <section className="min-w-0">
          {pageError && (
            <p className="mb-4 rounded-md border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-300">
              {pageError}
            </p>
          )}
          {turns.map((turn, ti) => (
            <article key={ti} className="mb-10">
              <p className="mb-3 rounded-lg bg-neutral-100 px-4 py-2 text-sm font-medium dark:bg-neutral-900">
                {turn.question}
              </p>
              <ToolSteps steps={turn.steps} />
              {turn.result ? (
                <>
                  <AnswerView
                    parts={turn.result.parts}
                    selected={selected?.turn === ti ? selected : null}
                    onSelect={(sel) => setSelected({ ...sel, turn: ti })}
                  />
                  <p className="mt-4 text-xs text-neutral-400">
                    {turn.result.model} · {turn.result.tool_calls.length} tool calls ·{" "}
                    {turn.result.sources.length} sources ·{" "}
                    {turn.result.cost_usd !== null ? `$${turn.result.cost_usd.toFixed(4)}` : "cost unknown"}
                    {turn.result.hit_tool_limit ? " · tool limit reached" : ""}
                  </p>
                </>
              ) : turn.draft ? (
                <AnswerView parts={[{ text: turn.draft, citations: [] }]} selected={null} onSelect={() => {}} />
              ) : (
                !turn.error &&
                loading &&
                ti === turns.length - 1 && <p className="text-sm text-neutral-400">Thinking…</p>
              )}
              {turn.error && (
                <p className="mt-3 rounded-md border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-300">
                  {turn.error}
                </p>
              )}
            </article>
          ))}

          {!turns.length && (
            <div className="mb-6 flex flex-wrap gap-2">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void submit(q)}
                  className="rounded-full border border-neutral-300 px-3 py-1 text-xs text-neutral-600 hover:bg-neutral-100 dark:border-neutral-700 dark:text-neutral-300 dark:hover:bg-neutral-800"
                >
                  {q}
                </button>
              ))}
            </div>
          )}

          <div ref={bottomRef} />
          <form onSubmit={onSubmit} className="flex gap-2">
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about a company's filings or financials…"
              aria-label="Question"
              className="flex-1 rounded-md border border-neutral-300 bg-transparent px-3 py-2 text-sm dark:border-neutral-700"
            />
            {loading ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="rounded-md border border-neutral-300 px-4 py-2 text-sm font-medium dark:border-neutral-700"
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={question.trim().length < 3}
                className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
              >
                Ask
              </button>
            )}
          </form>
          <p className="mt-2 text-xs text-neutral-400">
            Follow-up questions see the earlier questions and answers in this conversation.
          </p>

          {(needsKey || accessKey) && (
            <label className="mt-3 flex items-center gap-2 text-xs text-neutral-500">
              Access key
              <input
                type="password"
                value={accessKey}
                onChange={(e) => updateAccessKey(e.target.value)}
                autoComplete="off"
                className="w-56 rounded-md border border-neutral-300 bg-transparent px-2 py-1 text-xs dark:border-neutral-700"
              />
              <span>saved in this browser only</span>
            </label>
          )}
        </section>

        <aside className="h-fit rounded-lg border border-neutral-200 p-4 lg:sticky lg:top-6 dark:border-neutral-800">
          <CitationPanel citation={citation} source={source} />
        </aside>
      </div>

      <p className="mt-12 text-xs text-neutral-400">Not investment advice.</p>
    </main>
  );
}
