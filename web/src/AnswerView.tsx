import { useState } from "react";
import type { Answer, Passage, Query, Usage } from "./api";

export function pages({ page_start, page_end }: Passage): string {
  return page_start === page_end ? `page ${page_start}` : `pages ${page_start}–${page_end}`;
}

/** The answer's text, with each [D1] or [S1] it contains as a button that points at its source. */
function CitedText({ answer, onPick }: { answer: Answer; onPick: (label: string) => void }) {
  const known = new Set(answer.sources.map((source) => source.label));
  return (
    <p className="answer-text">
      {answer.answer.split(/(\[[DS]\d+\])/).map((part, index) => {
        const label = part.slice(1, -1);
        return known.has(label) && part.startsWith("[") ? (
          <button type="button" className="cite" key={index} onClick={() => onPick(label)}>
            {label}
          </button>
        ) : (
          part
        );
      })}
    </p>
  );
}

export function QueryTable({ query }: { query: Query }) {
  return (
    <>
      <pre className="sql">{query.sql}</pre>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {query.columns.map((column) => (
                <th key={column}>{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {query.rows.map((row, index) => (
              <tr key={index}>
                {row.map((value, column) => (
                  <td key={column}>{value === null ? "NULL" : value}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {query.truncated && <p className="note">The query had more rows than are shown.</p>}
    </>
  );
}

export function UsageLine({ usage }: { usage: Usage }) {
  const cost = usage.cost_usd === null ? "cost unknown" : `$${usage.cost_usd.toFixed(4)}`;
  return (
    <p className="note usage">
      {usage.seconds.toFixed(1)} s, {usage.input_tokens} tokens in, {usage.output_tokens} out,{" "}
      {cost}.
    </p>
  );
}

export function AnswerView({ answer }: { answer: Answer }) {
  const [picked, setPicked] = useState<string | null>(null);

  if (answer.refusal) {
    return (
      <section className="refusal">
        <h2>{answer.answer}</h2>
        <p>Reason: {answer.refusal}.</p>
        {answer.usage && <UsageLine usage={answer.usage} />}
      </section>
    );
  }

  const pick = (label: string) => {
    setPicked(label);
    document.getElementById(`source-${label}`)?.scrollIntoView?.({ block: "nearest" });
  };

  return (
    <div className="result">
      <section aria-label="Answer">
        <CitedText answer={answer} onPick={pick} />
        {answer.usage && <UsageLine usage={answer.usage} />}
      </section>
      <section aria-label="Sources" className="sources">
        <h2>Sources</h2>
        {answer.sources.map(({ label, passage, query }) => (
          <article
            key={label}
            id={`source-${label}`}
            className={picked === label ? "source picked" : "source"}
          >
            <header>
              <span className="tag">{label}</span>
              {passage ? (
                <div>
                  <strong>
                    {passage.document}, {pages(passage)}
                  </strong>
                  <span>{passage.section || "Before the first section"}</span>
                </div>
              ) : (
                <strong>Query on the machine data</strong>
              )}
            </header>
            {passage && (
              <details open={picked === label || undefined}>
                <summary>Read the passage</summary>
                <p>{passage.text}</p>
              </details>
            )}
            {query && <QueryTable query={query} />}
          </article>
        ))}
      </section>
    </div>
  );
}
