import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";

const passage = {
  document: "nist.pdf",
  section: "Remote Access",
  page_start: 139,
  page_end: 140,
  text: "Use a VPN.",
};

function serve(body: unknown, status = 200) {
  const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

function type(text: string) {
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: text } });
}

describe("App", () => {
  it("shows the answer with its pages, and a citation selects its source", async () => {
    const fetch = serve({
      answer: "Use a VPN [D1].",
      refusal: null,
      sources: [{ label: "D1", passage, query: null }],
    });
    render(<App />);
    type("remote access?");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    fireEvent.click(await screen.findByRole("button", { name: "D1" }));

    expect(screen.getByText("nist.pdf, pages 139–140")).toBeTruthy();
    expect(document.getElementById("source-D1")?.className).toContain("picked");
    expect(JSON.parse(fetch.mock.calls[0]![1].body)).toEqual({ question: "remote access?" });
  });

  it("shows the query and its rows", async () => {
    const query = { sql: "SELECT type FROM readings", columns: ["type"], rows: [["L"]] };
    serve({
      answer: "L.",
      refusal: null,
      sources: [{ label: "S1", passage: null, query: { ...query, truncated: true } }],
    });
    render(<App />);
    type("types?");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect(await screen.findByText("SELECT type FROM readings")).toBeTruthy();
    expect(screen.getByRole("cell", { name: "L" })).toBeTruthy();
    expect(screen.getByText("The query had more rows than are shown.")).toBeTruthy();
  });

  it("shows what the answer took", async () => {
    const usage = { seconds: 2.34, tools: [], input_tokens: 2000, output_tokens: 180 };
    serve({ answer: "A.", refusal: null, sources: [], usage: { ...usage, cost_usd: 0.0116 } });
    render(<App />);
    type("x");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect(await screen.findByText("2.3 s, 2000 tokens in, 180 out, $0.0116.")).toBeTruthy();
  });

  it("says why a question was refused", async () => {
    serve({ answer: "Not enough evidence.", refusal: "no evidence was found", sources: [] });
    render(<App />);
    type("who won?");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect(await screen.findByText("Reason: no evidence was found.")).toBeTruthy();
  });

  it("shows the server's message when a request fails", async () => {
    serve({ detail: "no language model is configured on this server" }, 503);
    render(<App />);
    type("x");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));

    expect((await screen.findByRole("alert")).textContent).toBe(
      "503: no language model is configured on this server",
    );
  });

  it("searches passages without asking the model", async () => {
    const fetch = serve([{ score: 1.5, passage }]);
    render(<App />);
    type("vpn & access");
    fireEvent.click(screen.getByRole("button", { name: "Search passages only" }));

    expect(await screen.findByText("Use a VPN.")).toBeTruthy();
    expect(fetch.mock.calls[0]![0]).toBe("/api/search?q=vpn+%26+access&k=8");
  });
});
