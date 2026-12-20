import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cell, comparison, mockFetch, results, run, trendPoints } from "../test/fixtures";
import { ComparePage } from "./ComparePage";
import { RunPage } from "./RunPage";
import { SuitePage } from "./SuitePage";
import { SuitesPage } from "./SuitesPage";

afterEach(() => vi.unstubAllGlobals());

function Where() {
  const loc = useLocation();
  return <output data-testid="location">{loc.pathname + loc.search}</output>;
}

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/" element={<SuitesPage />} />
        <Route path="/suites/:name" element={<SuitePage />} />
        <Route path="/runs/:id" element={<RunPage />} />
        <Route path="/compare" element={<ComparePage />} />
      </Routes>
      <Where />
    </MemoryRouter>,
  );
}

describe("SuitesPage", () => {
  it("lists suites and starts a run", async () => {
    const fetch = mockFetch([
      [/\/api\/suites$/, () => [{ name: "triage", run_count: 3, last_run_at: null, latest_run_id: "r2", latest_overall: 0.8, latest_pass_rate: 0.75 }]],
      [/\/api\/suite-files/, () => [
        { file: "triage.yaml", name: "triage", valid: true, error: null, models: ["baseline", "candidate"], prompts: ["v1"], n_cases: 12 },
        { file: "broken.yaml", name: null, valid: false, error: "invalid suite", models: [], prompts: [], n_cases: 0 },
      ]],
      [/\/api\/runs$/, () => ({ run_id: "new-run", status: "running" })],
      [/\/api\/runs\/new-run/, () => run("new-run", { status: "running" })],
    ]);
    renderAt("/");
    const card = await screen.findByRole("link", { name: /triage/ });
    expect(card).toHaveTextContent("80.0%");
    expect(card).toHaveTextContent("75.0%");
    expect(screen.getByText("1 invalid suite file(s)")).toBeInTheDocument();

    const run_btn = screen.getByRole("button", { name: "Run" });
    expect(run_btn).toBeDisabled();
    await userEvent.selectOptions(screen.getByLabelText("Suite file"), "triage.yaml");
    await userEvent.click(screen.getByLabelText("candidate"));
    await userEvent.type(screen.getByLabelText("Label"), "try");
    await userEvent.click(run_btn);
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/runs/new-run"));
    const post = fetch.mock.calls.find(([, init]) => init?.method === "POST")!;
    expect(JSON.parse(String(post[1]!.body))).toEqual({ suite_file: "triage.yaml", models: ["candidate"], label: "try" });
  });

  it("asks the server to reuse cached outputs when ticked", async () => {
    const fetch = mockFetch([
      [/\/api\/suites$/, () => []],
      [/\/api\/suite-files/, () => [{ file: "triage.yaml", name: "triage", valid: true, error: null, models: ["m"], prompts: ["v1"], n_cases: 1 }]],
      [/\/api\/runs$/, () => ({ run_id: "c1", status: "running" })],
      [/\/api\/runs\/c1/, () => run("c1")],
    ]);
    renderAt("/");
    await userEvent.selectOptions(await screen.findByLabelText("Suite file"), "triage.yaml");
    await userEvent.click(screen.getByLabelText("Reuse cached outputs"));
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/runs/c1"));
    const post = fetch.mock.calls.find(([, init]) => init?.method === "POST")!;
    expect(JSON.parse(String(post[1]!.body))).toMatchObject({ suite_file: "triage.yaml", cache: "use" });
  });

  it("sends samples per case when set and shows a suite's default", async () => {
    const fetch = mockFetch([
      [/\/api\/suites$/, () => []],
      [/\/api\/suite-files/, () => [{ file: "flaky.yaml", name: "flaky", valid: true, error: null, models: ["m"], prompts: ["v1"], n_cases: 12, repeats: 5 }]],
      [/\/api\/runs$/, () => ({ run_id: "s1", status: "running" })],
      [/\/api\/runs\/s1/, () => run("s1")],
    ]);
    renderAt("/");
    const select = await screen.findByLabelText("Suite file");
    expect(within(select).getByText("flaky.yaml (12 cases × 5 samples)")).toBeInTheDocument();
    await userEvent.selectOptions(select, "flaky.yaml");
    const samples = screen.getByLabelText("Samples per case");
    expect(samples).toHaveAttribute("placeholder", "5");
    await userEvent.type(samples, "3");
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    await waitFor(() => expect(screen.getByTestId("location")).toHaveTextContent("/runs/s1"));
    const post = fetch.mock.calls.find(([, init]) => init?.method === "POST")!;
    expect(JSON.parse(String(post[1]!.body))).toMatchObject({ suite_file: "flaky.yaml", repeats: 3 });
  });

  it("shows an empty state and API errors", async () => {
    mockFetch([[/\/api\/suites$/, () => []], [/\/api\/suite-files/, () => new Response("{}", { status: 500, statusText: "Server Error" })]]);
    renderAt("/");
    expect(await screen.findByText(/No runs stored yet/)).toBeInTheDocument();
    expect(await screen.findByRole("alert")).toHaveTextContent("500 Server Error");
  });
});

describe("SuitePage", () => {
  it("charts the trend and compares two selected runs, older one as base", async () => {
    mockFetch([
      [/\/api\/suites\/triage\/trend/, () => trendPoints],
      [/\/api\/runs\?suite=triage/, () => [run("r2"), run("r1"), run("r0", { status: "failed" })]],
    ]);
    renderAt("/suites/triage");
    expect(await screen.findByRole("img", { name: /Weighted score/ })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Metric"), "scorer:label");
    expect(screen.getByRole("img", { name: /label/ })).toBeInTheDocument();

    const compare = screen.getByRole("button", { name: /Compare selected/ });
    expect(compare).toBeDisabled();
    expect(screen.getByLabelText("select r0")).toBeDisabled();
    await userEvent.click(screen.getByLabelText("select r2"));
    await userEvent.click(screen.getByLabelText("select r1"));
    await userEvent.click(compare);
    expect(screen.getByTestId("location")).toHaveTextContent("/compare?base=r1&head=r2");
  });
});

describe("RunPage", () => {
  it("shows scores, results with reasons and a link to the previous run", async () => {
    const fetch = mockFetch([
      [/\/api\/runs\/r2\/results/, () => results],
      [/\/api\/runs\/r2$/, () => run("r2", { label: "nightly" })],
      [/\/api\/runs\?suite=triage/, () => [run("r3"), run("r2"), run("r1", { status: "failed" }), run("r0")]],
    ]);
    renderAt("/runs/r2");
    const table = await screen.findByRole("table", { name: "scores per prompt and model" });
    expect(within(table).getByText("v1/opus")).toBeInTheDocument();
    expect(within(table).getByText("×2")).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /Compare with previous run \(r0\)/ })).toHaveAttribute(
      "href",
      "/compare?base=r0&head=r2",
    );
    expect(await screen.findByText("model refused (category: cyber)", { selector: "span" })).toBeInTheDocument();
    await userEvent.click(screen.getByText("t01"));
    expect(screen.getByText("matches expected")).toBeVisible();

    await userEvent.selectOptions(screen.getByLabelText("Outcome"), "failed");
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => String(u).includes("outcome=failed"))).toBe(true));
  });

  it("shows estimated cost per cell and run, and marks cached outputs", async () => {
    const base = run("rc");
    const c = { ...cell("v1", "opus", 0.75, { label: 0.75 }), cost_usd: 0.012, judge_cost_usd: 0.003, n_cached: 1, saved_usd: 0.004 };
    const priced = run("rc", {
      summary: { ...base.summary, cells: { "v1/opus": c }, cost_usd: 0.015, n_cached: 1, saved_usd: 0.004 },
    });
    const items = [
      { ...results.items[0], cached: true, cost_usd: 0.004, judge_cost_usd: 0.001 },
      results.items[1],
    ];
    mockFetch([
      [/\/api\/runs\/rc\/results/, () => ({ total: 2, items })],
      [/\/api\/runs\/rc$/, () => priced],
      [/\/api\/runs\?suite=triage/, () => [priced]],
    ]);
    renderAt("/runs/rc");
    const table = await screen.findByRole("table", { name: "scores per prompt and model" });
    const cost = within(table).getByText("$0.0150");
    expect(cost).toHaveAttribute("title", "model $0.0120 · judge $0.0030 · 1 cached, saved $0.0040");
    expect(screen.getByText("(1 cached, saved $0.0040)")).toBeInTheDocument();
    expect(await screen.findByText("cached")).toBeInTheDocument();
    await userEvent.click(screen.getByText("t01"));
    expect(screen.getByText(/cost \$0 \+ judge \$0\.0010/)).toBeVisible();
  });

  it("shows pass^k, flaky cases and sample numbers for repeated runs", async () => {
    const base = run("rr");
    const c = { ...cell("v1", "opus", 0.8, { label: 0.8 }), repeats: 3, n_samples: 12, pass_all_rate: 0.5, flaky_cases: ["t01", "t02"] };
    const sampled = run("rr", { summary: { ...base.summary, cells: { "v1/opus": c }, repeats: 3, n_flaky: 2 } });
    const items = [
      { ...results.items[0], repeat: 0 },
      { ...results.items[0], repeat: 1 },
    ];
    const fetch = mockFetch([
      [/\/api\/runs\/rr\/results/, () => ({ total: 2, items })],
      [/\/api\/runs\/rr$/, () => sampled],
      [/\/api\/runs\?suite=triage/, () => [sampled]],
    ]);
    renderAt("/runs/rr");
    const table = await screen.findByRole("table", { name: "scores per prompt and model" });
    expect(within(table).getByText("pass^3")).toBeInTheDocument();
    expect(within(table).getByText("50.0%")).toBeInTheDocument();
    expect(within(table).getByTitle("t01, t02")).toHaveTextContent("2");
    expect(screen.getByText("3 per case, 2 flaky")).toBeInTheDocument();
    expect(await screen.findByText("#1")).toHaveAttribute("title", "Sample 1 of 3");
    expect(screen.getByText("#2")).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Outcome"), "flaky");
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => String(u).includes("outcome=flaky"))).toBe(true));
  });

  it("hides sample columns for single-sample runs", async () => {
    mockFetch([
      [/\/api\/runs\/r1\/results/, () => results],
      [/\/api\/runs\/r1$/, () => run("r1")],
      [/\/api\/runs\?suite=triage/, () => [run("r1")]],
    ]);
    renderAt("/runs/r1");
    const table = await screen.findByRole("table", { name: "scores per prompt and model" });
    expect(within(table).queryByText(/pass\^/)).toBeNull();
    expect(screen.queryByRole("option", { name: "flaky cases" })).toBeNull();
    expect(await screen.findByText("t01")).toBeInTheDocument();
    expect(screen.queryByText("#1")).toBeNull();
  });

  it("polls while a run is executing", async () => {
    let calls = 0;
    mockFetch([
      [/\/api\/runs\/r9\/results/, () => ({ total: 0, items: [] })],
      [/\/api\/runs\?suite/, () => []],
      [/\/api\/runs\/r9$/, () => (++calls < 2 ? run("r9", { status: "running", summary: { cells: {}, overall: 0, pass_rate: 0, n_results: 0, n_errors: 0 } }) : run("r9"))],
    ]);
    renderAt("/runs/r9");
    expect(await screen.findByText(/Running/)).toBeInTheDocument();
    expect(await screen.findByRole("table", { name: "scores per prompt and model" }, { timeout: 4000 })).toBeInTheDocument();
    expect(calls).toBeGreaterThanOrEqual(2);
  });

  it("shows a failed run's error", async () => {
    mockFetch([[/\/api\/runs\/rf$/, () => run("rf", { status: "failed", error: "RuntimeError: boom" })]]);
    renderAt("/runs/rf");
    expect(await screen.findByText(/Run failed: RuntimeError: boom/)).toBeInTheDocument();
  });
});

describe("ComparePage", () => {
  it("shows the verdict, score deltas and filterable side-by-side cases", async () => {
    const fetch = mockFetch([[/\/api\/compare/, () => comparison]]);
    renderAt("/compare?base=r1&head=r2");
    expect(await screen.findByText("✕ Regression detected")).toBeInTheDocument();
    expect(screen.getByText(/suite config changed/)).toBeInTheDocument();
    expect(screen.queryByText(/Estimated cost/)).toBeNull();
    const scores = screen.getByRole("table", { name: "score changes" });
    expect(scores).toHaveTextContent("−30.0 pts");
    expect(scores).toHaveTextContent("[-50.0, -10.0]");
    expect(scores).toHaveTextContent("regressed");
    expect(scores).toHaveTextContent("improved");

    expect(screen.getByText("t03")).toBeInTheDocument();
    expect(screen.getByText("t04")).toBeInTheDocument();
    expect(screen.queryByText("t05")).toBeNull();
    await userEvent.click(screen.getByLabelText("same (1)"));
    expect(screen.getByText("t05")).toBeInTheDocument();
    await userEvent.click(screen.getByLabelText("regressed (1)"));
    expect(screen.queryByText("t03")).toBeNull();

    await userEvent.click(screen.getByRole("button", { name: "swap" }));
    expect(screen.getByTestId("location")).toHaveTextContent("base=r2&head=r1");
    await waitFor(() => expect(fetch.mock.calls.some(([u]) => String(u).includes("base=r2&head=r1"))).toBe(true));
  });

  it("shows the cost change and a blown budget", async () => {
    mockFetch([[/\/api\/compare/, () => ({ ...comparison, base_cost_usd: 0.5, head_cost_usd: 2, over_budget: true })]]);
    renderAt("/compare?base=r1&head=r2");
    const line = await screen.findByText(/Estimated cost/);
    expect(line).toHaveTextContent("Estimated cost $0.5000 → $2.00 (over budget)");
  });

  it("marks flaky cases and shows sample pass rates", async () => {
    const flakyCase = { ...comparison.cases[0], head_flaky: true, base_pass_rate: 1, head_pass_rate: 1 / 3 };
    mockFetch([[/\/api\/compare/, () => ({ ...comparison, cases: [flakyCase], counts: { ...comparison.counts, flaky_cases: 1 } })]]);
    renderAt("/compare?base=r1&head=r2");
    expect(await screen.findByText(/1 flaky in head/)).toBeInTheDocument();
    expect(screen.getByText("flaky")).toHaveAttribute("title", "Passed on some samples and failed on others");
    expect(screen.getByText("samples passed 100.0% → 33.3%")).toBeInTheDocument();
  });

  it("asks for two runs when parameters are missing", () => {
    mockFetch([]);
    renderAt("/compare");
    expect(screen.getByText(/Pick two runs/)).toBeInTheDocument();
  });
});
