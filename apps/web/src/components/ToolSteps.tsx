import type { ToolCall } from "@/lib/api";

export type Step = {
  id: string;
  name: string;
  input: Record<string, unknown>;
  result: Omit<ToolCall, "input" | "name"> | null; // null while the tool is running
};

function label(step: Step): string {
  if (step.name === "search_filings") {
    const tickers = step.input.tickers as string[] | undefined;
    return `Searching filings${tickers?.length ? ` (${tickers.join(", ")})` : ""}: "${String(step.input.query)}"`;
  }
  if (step.name === "query_financials") return "Querying financial data";
  return step.name;
}

export default function ToolSteps({ steps }: { steps: Step[] }) {
  if (!steps.length) return null;
  return (
    <ol className="mb-4 space-y-1 text-xs text-neutral-500">
      {steps.map((step) => (
        <li key={step.id}>
          <div className="flex items-start gap-2">
            <span className="w-3 shrink-0 text-center" aria-hidden>
              {step.result === null ? (
                <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-blue-500" />
              ) : step.result.is_error ? (
                <span className="text-amber-600">!</span>
              ) : (
                <span className="text-green-600">✓</span>
              )}
            </span>
            <span>
              {label(step)}
              {step.result && <span className="text-neutral-400"> · {step.result.summary}</span>}
            </span>
          </div>
          {step.result?.sql && (
            <details className="ml-5">
              <summary className="cursor-pointer text-neutral-400 hover:text-neutral-600">SQL</summary>
              <pre className="mt-1 overflow-x-auto whitespace-pre-wrap rounded bg-neutral-100 p-2 font-mono text-[11px] text-neutral-700 dark:bg-neutral-900 dark:text-neutral-300">
                {step.result.sql}
              </pre>
            </details>
          )}
        </li>
      ))}
    </ol>
  );
}
