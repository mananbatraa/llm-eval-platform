import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { mockFetch } from "../test/fixtures";
import type { Calibration, ReviewItem } from "../types";

afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
});

const answer = (id: string): ReviewItem => ({
  key: id.repeat(64).slice(0, 64),
  case_id: `case-${id}`,
  rendered_prompt: `question ${id}`,
  expected: "yes",
  output: `answer ${id}`,
  n_results: id === "b" ? 3 : 1,
});

const calibration = (over: Partial<Calibration> = {}): Calibration => ({
  run_id: "r1", suite_name: "triage", scorer: "judge", is_judge: true,
  n_answers: 3, n_labels: 0, n_judgements: 0, n_scorer_errors: 0,
  confusion: { true_pass: 0, false_pass: 0, false_fail: 0, true_fail: 0 },
  agreement: null, kappa: null, kappa_ci: null, strength: null, false_pass_rate: null, false_fail_rate: null,
  cutoffs: [], suggested_cutoff: null, disagreements: [],
  reviewers: [], human: null, split_answers: [], n_hidden: 0,
  ...over,
});

/** A tiny in-memory label API. */
function server({ failSaves = false } = {}) {
  const items = ["a", "b", "c"].map(answer);
  const labels = new Map<string, { passed: boolean; note: string }>();
  // the unnamed reviewer's labels are keyed by answer alone, everyone else's by name and answer
  const id = (reviewer: string | null, key: string) => (reviewer ? `${reviewer}/${key}` : key);
  const fetch = mockFetch([
    [/\/calibration\?blind_for=/, () => [calibration({ n_labels: labels.size }), calibration({ scorer: "label", is_judge: false })]],
    [/\/review\?/, (url) => {
      const todo = items.filter((i) => !labels.has(id(url.searchParams.get("reviewer"), i.key)));
      return { scorer: "judge", total: 3, labelled: 3 - todo.length, items: todo };
    }],
    [/\/labels/, (url, init) => {
      if (failSaves) return new Response(JSON.stringify({ detail: "database is locked" }), { status: 500 });
      if (init?.method === "DELETE") {
        labels.delete(id(url.searchParams.get("reviewer"), url.searchParams.get("key")!));
        return new Response(null, { status: 204 });
      }
      const body = JSON.parse(String(init!.body)) as { key: string; reviewer: string; passed: boolean; note: string };
      labels.set(id(body.reviewer, body.key), body);
      return body;
    }],
  ]);
  return { labels, fetch };
}

const open = () =>
  render(
    <MemoryRouter initialEntries={["/runs/r1/review"]}>
      <AppRoutes />
    </MemoryRouter>,
  );

const shown = (id: string) => waitFor(() => expect(screen.getByTestId("answer")).toHaveTextContent(`answer ${id}`));

describe("ReviewPage", () => {
  it("labels answers with buttons, notes and keys until none is left", async () => {
    const { labels } = server();
    open();
    await shown("a");
    expect(screen.getByLabelText("Scorer")).toHaveValue("judge");
    expect(screen.getByRole("status")).toHaveTextContent("0 of 3 labelled");

    // typing p and f in the note must not label anything
    await userEvent.type(screen.getByLabelText("Note (optional)"), "pf");
    expect(labels.size).toBe(0);
    await userEvent.click(screen.getByRole("button", { name: /Pass/ }));
    await shown("b");
    expect(labels.get(answer("a").key)).toMatchObject({ passed: true, note: "pf" });
    expect(screen.getByLabelText("Note (optional)")).toHaveValue("");
    expect(screen.getByText(/given 3 times in this run/)).toBeInTheDocument();

    (document.activeElement as HTMLElement).blur();
    await userEvent.keyboard("f");
    await shown("c");
    expect(labels.get(answer("b").key)).toMatchObject({ passed: false });
    await userEvent.keyboard("p");
    expect(await screen.findByText("You have labelled every answer.")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("3 of 3 labelled");
  });

  it("skips to the end of the queue and undoes the last verdict", async () => {
    const { labels } = server();
    open();
    await shown("a");
    await userEvent.keyboard("s");
    await shown("b");
    await userEvent.keyboard("p");
    await shown("c");
    await userEvent.keyboard("u");
    await shown("b");
    expect(labels.size).toBe(0);
    expect(screen.getByRole("status")).toHaveTextContent("0 of 3 labelled");
    await userEvent.keyboard("s");
    await shown("c");
    await userEvent.keyboard("s");
    await shown("a");
  });

  it("keeps the answer and shows the error when saving fails", async () => {
    server({ failSaves: true });
    open();
    await shown("a");
    await userEvent.click(screen.getByRole("button", { name: /Fail/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("database is locked");
    await shown("a");
  });

  it("gives each reviewer a queue of their own and remembers the name", async () => {
    const { labels } = server();
    const page = open();
    await shown("a");
    await userEvent.click(screen.getByRole("button", { name: /Pass/ }));
    await shown("b");

    // typing a name full of shortcut keys labels nothing; Enter applies it
    await userEvent.type(screen.getByLabelText("Your name"), "  Pip  Fuss {Enter}");
    await shown("a");
    expect(screen.getByRole("status")).toHaveTextContent("0 of 3 labelled");
    expect(labels.size).toBe(1);
    await userEvent.click(screen.getByRole("button", { name: /Fail/ }));
    await shown("b");
    expect(labels.get(`Pip Fuss/${answer("a").key}`)).toMatchObject({ passed: false });
    expect(labels.get(answer("a").key)).toMatchObject({ passed: true });

    // undo takes back this reviewer's verdict only
    await userEvent.click(screen.getByRole("button", { name: "Undo" }));
    await shown("a");
    expect([...labels.keys()]).toEqual([answer("a").key]);

    page.unmount();
    open();
    await shown("a");
    expect(screen.getByLabelText("Your name")).toHaveValue("Pip Fuss");
  });

  it("shows how far people agree, where they are split and what is held back", async () => {
    mockFetch([
      [/\/calibration\?blind_for=/, () => [calibration({
        n_labels: 3, kappa: 0.62, strength: "substantial", agreement: 0.8,
        reviewers: [{ reviewer: "", n_labels: 3 }, { reviewer: "ana", n_labels: 2 }],
        human: {
          n_answers: 2, n_split: 1, agreement: 0.5, alpha: 0.4, alpha_ci: [0.1, 0.7], strength: "fair",
          scorer_at_ceiling: true,
        },
        split_answers: [{
          key: "k", case_id: "t09", output: "Team plan",
          votes: [{ reviewer: "", passed: true, note: "" }, { reviewer: "ana", passed: false, note: "old name" }],
        }],
        n_hidden: 2,
      })]],
      [/\/review\?/, () => ({ scorer: "judge", total: 3, labelled: 3, items: [] })],
    ]);
    open();
    const people = await screen.findByTestId("human-agreement");
    expect(people).toHaveTextContent("alpha 0.40 (fair, 95% CI 0.10 to 0.70), 50.0% agreement on 2 answers");
    expect(people).toHaveTextContent("Labels: unnamed 3, ana 2.");
    expect(people).toHaveTextContent("judge agrees with people as well as they agree with each other");
    const split = screen.getByRole("table", { name: "split answers" });
    const votes = within(within(split).getByRole("row", { name: /t09/ })).getAllByRole("listitem");
    expect(votes[0]).toHaveTextContent(/pass unnamed$/);
    expect(votes[1]).toHaveTextContent(/fail ana: old name$/);
    expect(screen.getByText(/2 more rows appear here once you have labelled/)).toBeInTheDocument();
  });

  it("shows agreement, pass marks and disagreements", async () => {
    const mark = (raw: number, kappa: number, current = false) => ({
      cutoff: (raw - 1) / 4, raw_score: raw, current, agreement: 0.8, kappa, false_pass: 1, false_fail: 2,
    });
    mockFetch([
      [/\/calibration\?blind_for=/, () => [calibration({
        n_labels: 3, kappa: 0.62, kappa_ci: [0.31, 0.88], strength: "substantial", agreement: 0.8,
        false_pass_rate: 0.25, false_fail_rate: 0.1,
        confusion: { true_pass: 9, false_pass: 2, false_fail: 1, true_fail: 6 },
        cutoffs: [mark(3, 0.7), mark(4, 0.62, true)], suggested_cutoff: mark(3, 0.7),
        disagreements: [{
          key: "k", case_id: "t07", cell: "v1/opus", repeat: 0, human_passed: false, scorer_passed: true,
          value: 1, reason: "looks right", note: "wrong plan", output: "Team plan",
        }],
      })]],
      [/\/review\?/, () => ({ scorer: "judge", total: 3, labelled: 3, items: [] })],
    ]);
    open();
    expect(await screen.findByTestId("kappa")).toHaveTextContent("0.62 substantial, 95% CI 0.31 to 0.88");
    const marks = screen.getByRole("table", { name: "pass marks" });
    expect(within(marks).getByRole("row", { name: /3 of 5/ })).toHaveTextContent("best on these labels");
    expect(within(marks).getByRole("row", { name: /4 of 5/ })).toHaveTextContent("current");
    const row = within(screen.getByRole("table", { name: "disagreements" })).getByRole("row", { name: /t07/ });
    expect(row).toHaveTextContent("wrong plan");
  });
});
