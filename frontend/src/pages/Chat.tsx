import { useEffect, useRef, useState } from "react";

import { useChat } from "../api/hooks";
import type { ChatReply, MarketCode } from "../api/types";
import { Disclaimer, Loading } from "../components/ui";
import { Markdown } from "../lib/markdown";
import { useConversation } from "../store/conversation";
import { useUi } from "../store/ui";

const EXAMPLES: Record<MarketCode, string[]> = {
  US: [
    "Which funds hold Micron?",
    "What are Viking's largest positions?",
    "Which stocks do most funds hold?",
    "What is in the suggested portfolio?",
    "What is your forecast for Nvidia?",
    "Did it beat the market?",
  ],
  IN: [
    "What is in the suggested portfolio?",
    "Any news on Reliance Industries?",
    "Which funds hold Infosys?",
    "Did it beat the market?",
  ],
};
const MAX_QUESTION = 500;
const HISTORY = 6; // earlier messages sent along, so "did they sell it?" makes sense
const MAX_MESSAGE = 4000;

export function Chat() {
  const { market, riskProfile } = useUi();
  const messages = useConversation((s) => s.messages);
  const [question, setQuestion] = useState("");
  const chat = useChat();
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (messages.length || chat.isPending) end.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }, [messages.length, chat.isPending]);

  const ask = (text: string) => {
    const asked = text.trim();
    if (!asked || chat.isPending) return;
    const history = messages.slice(-HISTORY).map((m) => ({ role: m.role, text: m.text.slice(0, MAX_MESSAGE) }));
    useConversation.setState({ messages: [...messages, { role: "user", text: asked }] });
    setQuestion("");
    chat.mutate(
      { question: asked, history, market, risk_profile: riskProfile },
      {
        onSuccess: (reply) =>
          useConversation.setState((s) => ({ messages: [...s.messages, { role: "assistant", text: reply.answer, reply }] })),
        onError: () => {
          useConversation.setState((s) => ({ messages: s.messages.slice(0, -1) }));
          setQuestion(asked);
        },
      },
    );
  };

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <section className="card">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <h1 className="text-lg font-semibold">Ask about stocks, funds and your portfolio</h1>
          {messages.length > 0 && (
            <button
              type="button"
              className="rounded-md border border-[var(--border)] px-3 py-1 text-sm"
              disabled={chat.isPending}
              onClick={() => useConversation.setState({ messages: [] })}
            >
              Clear
            </button>
          )}
        </div>
        <p className="muted mt-1 text-sm">
          Answers come from the data in this app: prices, company numbers, news, forecasts, fund reports and the suggested portfolios.
          {" "}Please do not type personal details here.
          {market === "IN" && " Indian funds do not file the reports that show who holds a stock, so fund answers cover US-listed shares."}
        </p>
        {messages.length === 0 && (
          <ul className="mt-3 flex flex-wrap gap-2" aria-label="Example questions">
            {EXAMPLES[market].map((q) => (
              <li key={q}>
                <button type="button" className="tap rounded-full border border-[var(--border)] px-3 py-1 text-left text-sm" onClick={() => ask(q)}>
                  {q}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <div className="space-y-3" aria-live="polite" aria-label="Conversation" role="log">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <p key={i} className="ml-auto w-fit max-w-[85%] rounded-lg bg-[var(--series-1)] px-3 py-2 text-sm break-words text-white">
              {m.text}
            </p>
          ) : (
            <Answer key={i} reply={m.reply} />
          ),
        )}
        {chat.isPending && <Loading label="Looking it up" />}
        {chat.error && (
          <p className="card border-[var(--sell)] text-sm" role="alert">
            Could not answer: {chat.error.message}
          </p>
        )}
      </div>
      <div ref={end} className="scroll-mb-28" />

      <form
        className="card sticky bottom-2 flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <input
          aria-label="Your question"
          value={question}
          maxLength={MAX_QUESTION}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={market === "IN" ? "Ask about an Indian stock or the portfolio" : "Ask about a stock, a fund or the portfolio"}
          className="min-w-0 flex-1 rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-sm"
        />
        <button
          type="submit"
          disabled={!question.trim() || chat.isPending}
          className="rounded-md bg-[var(--series-1)] px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
        >
          Ask
        </button>
      </form>
    </div>
  );
}

function Answer({ reply }: { reply: ChatReply }) {
  const sources = reply.sources ?? [];
  return (
    <section className="card text-sm break-words" aria-label="Answer">
      <Markdown text={reply.answer} />
      {sources.length > 0 && (
        <details className="mt-3 text-xs">
          <summary className="muted cursor-pointer">Where this comes from</summary>
          <ul className="muted mt-1 list-disc pl-5">
            {sources.map((s) => (
              <li key={`${s.title}|${s.source}`}>
                {s.title}: {s.source}
              </li>
            ))}
          </ul>
        </details>
      )}
      <Disclaimer text={reply.disclaimer} />
    </section>
  );
}
