import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";

import { ErrorBox, Loading } from "../components/ui";
import { Markdown } from "../lib/markdown";
import { useUi } from "../store/ui";

const PROMPTS = {
  US: [
    "Which funds hold Micron?",
    "What are Viking's largest positions?",
    "Which stocks do most funds hold?",
    "What is in the suggested portfolio?",
    "Tell me about Apple",
    "What is your forecast for Nvidia?",
    "Did it beat the market?",
  ],
  IN: [
    "What is in the suggested portfolio?",
    "Tell me about TCS",
    "Any news on Reliance Industries?",
    "Which funds hold Infosys?",
    "Did it beat the market?",
  ],
};

type Source = { title: string; source: string; url?: string };
type StockRef = { symbol: string; name: string };
type Message =
  | { role: "user"; text: string }
  | { role: "assistant"; text: string; sources: Source[]; stocks: StockRef[]; disclaimer: string };

export function Ask() {
  const market = useUi((s) => s.market);
  const risk = useUi((s) => s.riskProfile);
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (messages.length || pending) endRef.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }, [messages.length, pending]);

  const send = async (question: string) => {
    const text = question.trim();
    if (!text || pending) return;
    // Earlier questions let the server read "what about its debt?" as the last stock asked about.
    const history = messages
      .filter((message) => message.role === "user")
      .slice(-3)
      .map((message) => ({ role: message.role, text: message.text }));
    setPending(true);
    setError(null);
    setMessages((current) => [...current, { role: "user", text }]);
    setDraft("");
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question: text, market, risk_profile: risk, history }),
      });
      if (!response.ok) throw new Error("Could not answer that question");
      const body = (await response.json()) as {
        answer: string;
        sources?: Source[];
        stocks?: StockRef[];
        disclaimer?: string;
      };
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: body.answer,
          sources: body.sources ?? [],
          stocks: body.stocks ?? [],
          disclaimer: body.disclaimer ?? "",
        },
      ]);
    } catch (err) {
      setMessages((current) => current.slice(0, -1));
      setError(err instanceof Error ? err : new Error("Could not answer that question"));
    } finally {
      setPending(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send(draft);
  };

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <section>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="eyebrow">Research</p>
            <h1 className="page-title">Ask</h1>
          </div>
          {messages.length > 0 && (
            <button
              type="button"
              className="btn btn-quiet"
              disabled={pending}
              onClick={() => setMessages([])}
            >
              Clear
            </button>
          )}
        </div>
        <p className="muted mt-2 text-sm">
          Answers come from the data in this app: prices, company numbers, news, forecasts, fund reports and the suggested
          portfolios. Please do not type personal details here.
          {market === "IN" ? " Indian funds do not file the reports that show who holds a stock, so fund answers cover US-listed shares." : ""}
        </p>
        {messages.length === 0 && (
          <ul className="mt-3 flex flex-wrap gap-2" aria-label="Example questions">
            {PROMPTS[market].map((prompt) => (
              <li key={prompt}>
                <button type="button" className="prompt-chip" onClick={() => void send(prompt)}>
                  {prompt}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
      <div className="space-y-3" aria-live="polite" aria-label="Conversation" role="log">
        {messages.map((message, index) =>
          message.role === "user" ? (
            <p key={`user-${index}`} className="ml-auto w-fit max-w-[85%] rounded-2xl bg-[var(--series-1)] px-4 py-2 text-sm break-words text-white">
              {message.text}
            </p>
          ) : (
            <section key={`answer-${index}`} className="card text-sm break-words" aria-label="Answer">
              <Markdown text={message.text} />
              {message.stocks.length > 0 && (
                <p className="mt-3 flex flex-wrap gap-2">
                  {message.stocks.map((stock) => (
                    <Link key={stock.symbol} className="prompt-chip" to={`/ticker/${encodeURIComponent(stock.symbol)}`}>
                      Open {stock.symbol}
                    </Link>
                  ))}
                </p>
              )}
              {message.sources.length > 0 && (
                <details className="mt-3 text-xs">
                  <summary className="muted cursor-pointer">Where this comes from</summary>
                  <ul className="muted mt-1 list-disc pl-5">
                    {message.sources.map((source) => (
                      <li key={`${source.title}|${source.source}`}>
                        {source.url ? (
                          <a className="underline" href={source.url} target="_blank" rel="noreferrer">
                            {source.title}
                          </a>
                        ) : (
                          source.title
                        )}
                        : {source.source}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              {message.disclaimer && (
                <p className="muted mt-3 border-t border-[var(--border)] pt-2 text-xs" role="note">
                  {message.disclaimer}
                </p>
              )}
            </section>
          ),
        )}
        {pending && <Loading label="Looking it up" />}
        {error && <ErrorBox error={error} title="Could not answer" />}
      </div>
      <div ref={endRef} />
      <form className="card sticky bottom-2 flex gap-2" onSubmit={submit}>
        <input
          className="input min-w-0 flex-1"
          aria-label="Your question"
          value={draft}
          maxLength={500}
          placeholder={market === "IN" ? "Ask about an Indian stock or the portfolio" : "Ask about a stock, a fund or the portfolio"}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={!draft.trim() || pending}
        >
          Ask
        </button>
      </form>
    </div>
  );
}
