// Mirrors apps/api/app/routers/ask.py (AskRequest / AskResponse).

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Citation = {
  source: number; // index into AskResponse.sources
  cited_text: string;
};

export type AnswerPart = {
  text: string;
  citations: Citation[];
};

export type Source = {
  chunk_id: number;
  ticker: string;
  form_type: string;
  fiscal_year: number | null;
  item_code: string;
  section_title: string | null;
  context_header: string;
  url: string;
};

export type AskResponse = {
  answer: string;
  parts: AnswerPart[];
  sources: Source[];
  model: string;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null; // list-price estimate; null for models without a known price
  refused: boolean;
  tickers: string[]; // companies searched; empty = all companies
  tickers_resolved: boolean; // true if inferred from the question
};

export class UnauthorizedError extends Error {}

export async function askQuestion(
  question: string,
  tickers: string[],
  accessKey: string,
): Promise<AskResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  // The key is typed in by the user and kept in localStorage; it is never part of the
  // build (NEXT_PUBLIC_* values are embedded in the JavaScript anyone can read).
  if (accessKey) headers["X-Access-Key"] = accessKey;
  const res = await fetch(`${API_URL}/api/ask`, {
    method: "POST",
    headers,
    body: JSON.stringify({ question, tickers: tickers.length ? tickers : null }),
  });
  if (res.status === 401) {
    throw new UnauthorizedError("Access key missing or wrong. Enter the access key to ask questions.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    // 422 from FastAPI returns a list of validation errors; others return a string.
    const detail = Array.isArray(body?.detail)
      ? body.detail.map((d: { msg: string }) => d.msg).join("; ")
      : (body?.detail ?? res.statusText);
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

// ---------- research agent (apps/api/app/routers/agent.py) ----------

export type ToolCall = {
  name: string;
  input: Record<string, unknown>;
  summary: string;
  is_error: boolean;
  sql: string | null;
};

export type AgentDone = {
  answer: string;
  parts: AnswerPart[];
  sources: Source[];
  tool_calls: ToolCall[];
  model: string;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  cost_usd: number | null;
  hit_tool_limit: boolean;
};

export type AgentEvent =
  | { event: "tool_start"; data: { id: string; name: string; input: Record<string, unknown> } }
  | { event: "tool_end"; data: { id: string } & Omit<ToolCall, "input"> }
  | { event: "text"; data: { text: string } }
  | { event: "done"; data: AgentDone }
  | { event: "error"; data: { message: string } };

/** One SSE message ("event: x\ndata: {...}") to an AgentEvent. */
function parseMessage(raw: string): AgentEvent | null {
  let event = "";
  const data: string[] = [];
  for (const line of raw.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  if (!event || !data.length) return null;
  return { event, data: JSON.parse(data.join("\n")) } as AgentEvent;
}

function headersFor(accessKey: string): Record<string, string> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (accessKey) headers["X-Access-Key"] = accessKey;
  return headers;
}

async function check(res: Response): Promise<Response> {
  if (res.status === 401) {
    throw new UnauthorizedError("Access key missing or wrong. Enter the access key to ask questions.");
  }
  if (!res.ok) throw new Error(`${res.status}: ${res.statusText}`);
  return res;
}

/**
 * POST and call onEvent for each Server-Sent Event as it arrives.
 * EventSource cannot send a POST body or headers, so this reads the stream directly.
 */
async function streamEvents(
  path: string,
  body: unknown,
  accessKey: string,
  onEvent: (e: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await check(
    await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: headersFor(accessKey),
      body: JSON.stringify(body),
      signal,
    }),
  );
  if (!res.body) throw new Error("empty response");

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    // A network chunk can end mid-message: keep the incomplete tail for the next read.
    buffer += value;
    const messages = buffer.split("\n\n");
    buffer = messages.pop() ?? "";
    for (const m of messages) {
      const parsed = parseMessage(m);
      if (parsed) onEvent(parsed);
    }
  }
}

/** POST /api/agent: one question, no history. */
export function streamAgent(
  question: string,
  accessKey: string,
  onEvent: (e: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return streamEvents("/api/agent", { question }, accessKey, onEvent, signal);
}

// ---------- conversations (apps/api/app/routers/chat.py) ----------

export type Conversation = { id: string; title: string; created_at: string; updated_at: string };

export type StoredMessage =
  | { id: number; role: "user"; content: { text: string }; created_at: string }
  | { id: number; role: "assistant"; content: AgentDone; created_at: string };

export type ConversationDetail = Conversation & { messages: StoredMessage[] };

export async function createConversation(title: string, accessKey: string): Promise<Conversation> {
  const res = await fetch(`${API_URL}/api/chat/conversations`, {
    method: "POST",
    headers: headersFor(accessKey),
    body: JSON.stringify({ title }),
  });
  return (await check(res)).json();
}

export async function listConversations(accessKey: string): Promise<Conversation[]> {
  const res = await fetch(`${API_URL}/api/chat/conversations`, { headers: headersFor(accessKey) });
  return (await check(res)).json();
}

export async function getConversation(id: string, accessKey: string): Promise<ConversationDetail> {
  const res = await fetch(`${API_URL}/api/chat/conversations/${encodeURIComponent(id)}`, {
    headers: headersFor(accessKey),
  });
  return (await check(res)).json();
}

/** Ask within a conversation: the server adds earlier turns and saves this one. */
export function streamMessage(
  conversationId: string,
  question: string,
  accessKey: string,
  onEvent: (e: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return streamEvents(
    `/api/chat/conversations/${encodeURIComponent(conversationId)}/messages`,
    { question },
    accessKey,
    onEvent,
    signal,
  );
}
