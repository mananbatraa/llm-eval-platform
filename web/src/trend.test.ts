import { describe, expect, it } from "vitest";
import { linePath, xFor, yFor } from "./components/TrendChart";
import { trendPoints } from "./test/fixtures";
import { buildSeries, metricLabel, scorerNames } from "./trend";

describe("trend series", () => {
  it("builds one series per cell with gaps for missing cells", () => {
    const s = buildSeries(trendPoints, "overall");
    expect(s.map((x) => x.key)).toEqual(["v1/a", "v1/b"]);
    expect(s[0]!.values).toEqual([0.9, 0.7]);
    expect(s[1]!.values).toEqual([null, 0.5]);
  });

  it("selects pass rate and scorer means", () => {
    expect(buildSeries(trendPoints, "pass_rate")[0]!.values).toEqual([0.9, 0.7]);
    expect(buildSeries(trendPoints, "scorer:label")[0]!.values).toEqual([0.9, 0.6]);
    expect(buildSeries(trendPoints, "scorer:nope")[0]!.values).toEqual([null, null]);
    expect(scorerNames(trendPoints)).toEqual(["label"]);
    expect(metricLabel("scorer:label")).toContain("label");
  });

  it("maps values to chart coordinates and splits lines at gaps", () => {
    expect(yFor(1)).toBeLessThan(yFor(0));
    expect(xFor(0, 3)).toBeLessThan(xFor(2, 3));
    expect(xFor(0, 1)).toBe(xFor(0, 1));
    const d = linePath([0.5, null, 0.5, 1]);
    expect(d.match(/M/g)).toHaveLength(2);
    expect(d.match(/L/g)).toHaveLength(1);
    expect(linePath([])).toBe("");
  });
});
