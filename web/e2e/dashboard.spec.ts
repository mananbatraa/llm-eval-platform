import { expect, test } from "@playwright/test";

test("suite trend, run selection and comparison", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: /ticket-triage/ }).click();
  await expect(page.getByRole("heading", { name: "ticket-triage", exact: true })).toBeVisible();
  await expect(page.getByTestId("trend-svg")).toBeVisible();

  const boxes = page.getByRole("checkbox", { name: /^select / });
  await expect(boxes).toHaveCount(2);
  await boxes.nth(0).check();
  await boxes.nth(1).check();
  await page.getByRole("button", { name: /Compare selected/ }).click();

  await expect(page.getByText("✕ Regression detected")).toBeVisible();
  const scores = page.getByRole("table", { name: "score changes" });
  await expect(scores).toContainText("v1/candidate");
  await expect(scores).toContainText("−25.0 pts");
  // regressed cases open by default with both outputs side by side
  const t03 = page.locator("li.result", { hasText: "t03" });
  await expect(t03.getByText("feature_request", { exact: true })).toBeVisible();
  await expect(t03.getByText("bug", { exact: true })).toBeVisible();
});

test("start a run from the dashboard and inspect failures", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Suite file").selectOption("invoice-extraction.yaml");
  await page.getByLabel("mock-fenced").check();
  await page.getByLabel("Label").fill("from e2e");
  await page.getByRole("button", { name: "Run", exact: true }).click();

  await expect(page).toHaveURL(/\/runs\//);
  const scores = page.getByRole("table", { name: "scores per prompt and model" });
  await expect(scores).toContainText("json-v1/mock-fenced");
  await expect(page.getByText("from e2e")).toBeVisible();

  await page.getByLabel("Outcome").selectOption("failed");
  await expect(page.getByText("2 results")).toBeVisible();
  await page.locator("li.result summary", { hasText: "initech" }).click();
  await expect(page.getByText("not valid JSON", { exact: false }).first()).toBeVisible();
});

test("trend tooltip and table view", async ({ page }) => {
  await page.goto("/suites/ticket-triage");
  const svg = page.getByTestId("trend-svg");
  const box = (await svg.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await expect(page.getByTestId("trend-tooltip")).toBeVisible();
  await page.getByRole("button", { name: "Show table" }).click();
  await expect(page.locator("figure table")).toContainText("v1/baseline");
});

test("runs of priced models show their estimated cost", async ({ page }) => {
  await page.goto("/suites/ticket-triage");
  const runs = page.getByRole("table", { name: "runs" });
  await expect(runs.getByRole("columnheader", { name: "cost" })).toBeVisible();
  await runs.locator("a.mono").first().click();
  await expect(page).toHaveURL(/\/runs\//);
  await expect(page.locator("dl.meta")).toContainText(/est\. cost\s*\$0\.0\d{3}/);
  const scores = page.getByRole("table", { name: "scores per prompt and model" });
  await expect(scores.getByRole("columnheader", { name: "cost" })).toBeVisible();
});
