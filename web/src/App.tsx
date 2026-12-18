import { type FormEvent, useState } from "react";
import { type Answer, ask, type Hit, search } from "./api";
import { AnswerView, pages } from "./AnswerView";

const EXAMPLES = [
  "What does NIST SP 800-82 recommend for remote access to an OT network?",
  "How many failures did each machine type have?",
  "What causes cavitation in a centrifugal pump?",
];

type Result = { kind: "answer"; answer: Answer } | { kind: "hits"; hits: Hit[] };

export function App() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function run(kind: Result["kind"], text: string) {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(
        kind === "answer"
          ? { kind, answer: await ask(text) }
          : { kind, hits: await search(text) },
      );
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void run("answer", question);
  }

  return (
    <main>
      <header className="masthead">
        <h1>Industrial Knowledge Assistant</h1>
        <p>
          Answers from NIST SP 800-82r3, the DOE handbooks and 10,000 machine readings. Each one
          names its page or shows its query.
        </p>
      </header>

      <form onSubmit={submit}>
        <label htmlFor="question">Your question</label>
        <textarea
          id="question"
          rows={3}
          maxLength={2000}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
        <div className="actions">
          <button type="submit" disabled={busy || !question.trim()}>
            Ask
          </button>
          <button
            type="button"
            className="secondary"
            disabled={busy || !question.trim()}
            onClick={() => void run("hits", question)}
          >
            Search passages only
          </button>
        </div>
      </form>

      {!result && !error && !busy && (
        <ul className="examples" aria-label="Example questions">
          {EXAMPLES.map((example) => (
            <li key={example}>
              <button type="button" onClick={() => setQuestion(example)}>
                {example}
              </button>
            </li>
          ))}
        </ul>
      )}

      <div aria-live="polite">
        {busy && <p className="note">Looking through the sources…</p>}
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
        {result?.kind === "answer" && <AnswerView answer={result.answer} />}
        {result?.kind === "hits" && (
          <section aria-label="Passages">
            <h2>{result.hits.length ? "Passages found" : "No passage matches these words."}</h2>
            {result.hits.map(({ passage }, index) => (
              <article className="source" key={index}>
                <header>
                  <div>
                    <strong>
                      {passage.document}, {pages(passage)}
                    </strong>
                    <span>{passage.section || "Before the first section"}</span>
                  </div>
                </header>
                <p>{passage.text}</p>
              </article>
            ))}
          </section>
        )}
      </div>
    </main>
  );
}
