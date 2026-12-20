import { describe, expect, it } from "vitest";
import { display, ms, pct, pts, shortSha, sumKnown, usd, when } from "./format";

describe("format", () => {
  it("formats percentages and point deltas", () => {
    expect(pct(0.756)).toBe("75.6%");
    expect(pct(null)).toBe("–");
    expect(pts(-0.25)).toBe("−25.0 pts");
    expect(pts(0.1)).toBe("+10.0 pts");
    expect(pts(0)).toBe("±0.0 pts");
    expect(pts(null)).toBe("–");
  });

  it("formats durations, shas and values", () => {
    expect(ms(12.4)).toBe("12 ms");
    expect(ms(2500)).toBe("2.50 s");
    expect(ms(null)).toBe("–");
    expect(shortSha("0123456789")).toBe("0123456");
    expect(shortSha(null)).toBe("–");
    expect(display({ a: 1 })).toBe('{\n  "a": 1\n}');
    expect(display(null)).toBe("");
    expect(display("x")).toBe("x");
  });

  it("formats dollar amounts and sums only known costs", () => {
    expect(usd(null)).toBe("–");
    expect(usd(undefined)).toBe("–");
    expect(usd(0)).toBe("$0");
    expect(usd(0.00123)).toBe("$0.0012");
    expect(usd(0.000029)).toBe("<$0.0001");
    expect(usd(1234.5)).toBe("$1,234.50");
    expect(sumKnown(0.5, null, 0.25)).toBe(0.75);
    expect(sumKnown(null, undefined)).toBeNull();
    expect(sumKnown(0)).toBe(0);
  });

  it("formats relative times", () => {
    const now = new Date("2026-12-20T12:00:00Z");
    expect(when("2026-12-20T11:59:30Z", now)).toBe("just now");
    expect(when("2026-12-20T11:30:00Z", now)).toBe("30 min ago");
    expect(when("2026-12-20T07:00:00Z", now)).toBe("5 h ago");
    expect(when("2026-12-01T07:00:00Z", now)).toMatch(/2026/);
    expect(when(null)).toBe("–");
  });
});
