/** The shapes of the FastAPI responses (src/ieka/api/schemas.py) and the two calls. */

export interface Passage {
  document: string;
  section: string;
  page_start: number;
  page_end: number;
  text: string;
}

export interface Query {
  sql: string;
  columns: string[];
  rows: (string | number | null)[][];
  truncated: boolean;
}

export interface Source {
  label: string;
  passage: Passage | null;
  query: Query | null;
}

export interface Usage {
  seconds: number;
  tools: string[];
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
}

export interface Answer {
  answer: string;
  refusal: string | null;
  sources: Source[];
  usage?: Usage | null;
}

export interface Hit {
  score: number;
  passage: Passage;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new Error("The server cannot be reached. Start it with `ieka serve`.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : response.statusText;
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json() as Promise<T>;
}

export function ask(question: string): Promise<Answer> {
  return request("/api/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export function search(query: string): Promise<Hit[]> {
  return request(`/api/search?${new URLSearchParams({ q: query, k: "8" })}`);
}
