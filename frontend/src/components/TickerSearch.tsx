import { useEffect, useId, useState, type KeyboardEvent } from "react";

import { useSearch } from "../api/hooks";
import type { MarketCode, SearchResult } from "../api/types";

const TICKER_PATTERN = /^\^?[A-Z0-9&.-]{1,20}$/;

interface Props {
  label: string;
  placeholder?: string;
  market?: MarketCode;
  submitLabel: string;
  /** Called with a ticker symbol: a picked suggestion, or the typed text if it looks like a ticker. */
  onSelect: (symbol: string) => void;
}

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return debounced;
}

/**
 * Company-name or ticker search with suggestions (ARIA combobox). "anthropic" -> ANT,
 * "astra microwave" -> ASTRAMICRO.NS. Enter picks the highlighted suggestion, else the top match,
 * else the typed text as a ticker.
 */
export function TickerSearch({ label, placeholder, market, submitLabel, onSelect }: Props) {
  const id = useId();
  const [text, setText] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const query = useDebounced(text.trim(), 250);
  const search = useSearch(query, market);
  const results: SearchResult[] = query ? (search.data ?? []) : [];
  const showList = open && query.length > 0;

  const choose = (symbol: string) => {
    onSelect(symbol);
    setText("");
    setOpen(false);
    setActive(-1);
  };

  const submit = () => {
    const typed = text.trim().toUpperCase();
    const picked = results[active];
    if (picked) return choose(picked.symbol);
    // an exact symbol match wins over a fuzzy top result (typing "TCS" should not become TCS.NS silently)
    const exact = results.find((r) => r.symbol === typed || r.symbol.split(".")[0] === typed);
    if (exact && query.toUpperCase() === typed) return choose(exact.symbol);
    if (results[0] && query.toUpperCase() === typed) return choose(results[0].symbol);
    if (TICKER_PATTERN.test(typed)) return choose(typed); // search unavailable or still loading
  };

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
      setActive((i) => Math.min(results.length - 1, i + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((i) => Math.max(-1, i - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      submit();
    } else if (e.key === "Escape") {
      setOpen(false);
      setActive(-1);
    }
  };

  return (
    <div className="relative flex w-full gap-2 sm:w-auto">
      <label className="sr-only" htmlFor={`${id}-input`}>
        {label}
      </label>
      <input
        id={`${id}-input`}
        role="combobox"
        aria-expanded={showList}
        aria-controls={`${id}-list`}
        aria-autocomplete="list"
        aria-activedescendant={active >= 0 ? `${id}-opt-${active}` : undefined}
        autoComplete="off"
        value={text}
        placeholder={placeholder}
        onChange={(e) => {
          setText(e.target.value);
          setOpen(true);
          setActive(-1);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)} // let a click on an option land first
        onKeyDown={onKeyDown}
        className="min-w-0 flex-1 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm sm:w-56 sm:flex-none"
      />
      <button type="button" className="rounded-md border border-[var(--border)] px-3 py-1 text-sm" onClick={submit}>
        {submitLabel}
      </button>
      {showList && (
        <ul
          id={`${id}-list`}
          role="listbox"
          aria-label={`${label} suggestions`}
          className="absolute top-full left-0 z-20 mt-1 max-h-72 w-full min-w-[min(20rem,100%)] overflow-auto sm:w-80 rounded-md border border-[var(--border)] bg-[var(--surface)] py-1 text-sm shadow-lg"
        >
          {search.isFetching && results.length === 0 && <li className="muted px-3 py-1 text-xs">Searching...</li>}
          {!search.isFetching && results.length === 0 && (
            <li className="muted px-3 py-1 text-xs">
              {search.error ? "Search unavailable; press Enter to use it as a ticker." : "No matches. Enter a ticker symbol instead."}
            </li>
          )}
          {results.map((r, i) => (
            <li
              key={r.symbol}
              id={`${id}-opt-${i}`}
              role="option"
              aria-selected={i === active}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => choose(r.symbol)}
              onMouseEnter={() => setActive(i)}
              className={`flex cursor-pointer items-baseline gap-2 px-3 py-1 pointer-coarse:py-3 ${i === active ? "bg-[var(--page)]" : ""}`}
            >
              <span className="font-semibold">{r.symbol}</span>
              <span className="truncate">{r.name}</span>
              <span className="muted ml-auto shrink-0 text-xs">
                {r.exchange}
                {r.quote_type !== "EQUITY" ? ` - ${r.quote_type}` : ""}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
