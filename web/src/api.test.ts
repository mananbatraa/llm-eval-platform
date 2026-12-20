import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "./api";
import { mockFetch } from "./test/fixtures";

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("builds query strings and skips empty params", async () => {
    const fetch = mockFetch([[/\/api\/runs/, () => []]]);
    await api.runs({ suite: "a b", limit: 5, offset: undefined });
    expect(String(fetch.mock.calls[0]![0])).toBe("/api/runs?suite=a+b&limit=5");
    await api.results("r/1", { cell: "", outcome: "failed" });
    expect(String(fetch.mock.calls[1]![0])).toBe("/api/runs/r%2F1/results?outcome=failed");
  });

  it("posts JSON when starting a run", async () => {
    const fetch = mockFetch([[/\/api\/runs$/, () => ({ run_id: "x", status: "running" })]]);
    expect(await api.startRun({ suite_file: "s.yaml", label: "l" })).toEqual({ run_id: "x", status: "running" });
    const init = fetch.mock.calls[0]![1]!;
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({ suite_file: "s.yaml", label: "l" });
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("raises ApiError with the server's detail", async () => {
    mockFetch([
      [/nope/, () => new Response(JSON.stringify({ detail: "run 'nope' not found" }), { status: 404 })],
      [/bad/, () => new Response(JSON.stringify({ detail: [{ msg: "field required" }] }), { status: 422 })],
      [/html/, () => new Response("<html>", { status: 502, statusText: "Bad Gateway" })],
      [/gone/, () => new Response(null, { status: 204 })],
    ]);
    await expect(api.run("nope")).rejects.toMatchObject({ status: 404, message: "run 'nope' not found" });
    await expect(api.run("bad")).rejects.toThrow("field required");
    const err = await api.run("html").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).message).toBe("502 Bad Gateway");
    await expect(api.deleteRun("gone")).resolves.toBeUndefined();
  });
});
