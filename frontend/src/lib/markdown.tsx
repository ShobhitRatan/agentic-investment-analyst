import type { ReactNode } from "react";

/**
 * Minimal, safe renderer for the report narrative: "### heading", "- bullet" lists, paragraphs
 * and **bold**. Everything becomes React text nodes (no HTML injection from LLM output).
 */
export function Markdown({ text }: { text: string }) {
  const blocks = text
    .replace(/\r\n/g, "\n")
    .replace(/^(?!\s*[-*]\s)(.+)\n(?=\s*[-*]\s)/gm, "$1\n\n") // a list right under a line of text
    .split(/\n{2,}/);
  const out: ReactNode[] = [];
  blocks.forEach((block, i) => {
    const lines = block.split("\n").filter((l) => l.trim());
    if (!lines.length) return;
    const first = lines[0] ?? "";
    const heading = /^#{1,6}\s+(.*)$/.exec(first);
    if (heading) {
      out.push(
        <h4 key={`h-${i}`} className="mt-4 text-sm font-semibold first:mt-0">
          {inline(heading[1] ?? "")}
        </h4>,
      );
      const rest = lines.slice(1);
      if (!rest.length) return;
      if (rest.every((l) => /^\s*[-*]\s+/.test(l))) {
        out.push(
          <ul key={`l-${i}`} className="mt-2 list-disc space-y-1 pl-5 text-sm">
            {rest.map((l, j) => (
              <li key={j}>{inline(l.replace(/^\s*[-*]\s+/, ""))}</li>
            ))}
          </ul>,
        );
        return;
      }
      out.push(
        <p key={`p-${i}`} className="mt-2 text-sm leading-relaxed">
          {inline(rest.join(" "))}
        </p>,
      );
      return;
    }
    if (lines.every((l) => /^\s*[-*]\s+/.test(l))) {
      out.push(
        <ul key={i} className="mt-2 list-disc space-y-1 pl-5 text-sm">
          {lines.map((l, j) => (
            <li key={j}>{inline(l.replace(/^\s*[-*]\s+/, ""))}</li>
          ))}
        </ul>,
      );
      return;
    }
    out.push(
      <p key={i} className="mt-2 text-sm leading-relaxed">
        {inline(lines.join(" ").replace(/^#{1,6}\s+/, ""))}
      </p>,
    );
  });
  return <div>{out}</div>;
}

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4 ? <strong key={i}>{part.slice(2, -2)}</strong> : part,
  );
}
