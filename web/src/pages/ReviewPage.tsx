import { useEffect, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { api } from "../api";
import { CalibrationPanel } from "../components/CalibrationPanel";
import { Empty, ErrorBox, Loading } from "../components/common";
import { display } from "../format";
import type { ReviewItem } from "../types";
import { useApi } from "../useApi";

const REVIEWER_KEY = "llm-eval.reviewer";

/** The reviewer's name, remembered in this browser. Storage may be blocked. */
function useReviewer(): [string, (name: string) => void] {
  const [name, setName] = useState(() => {
    try {
      return localStorage.getItem(REVIEWER_KEY) ?? "";
    } catch {
      return "";
    }
  });
  const save = (next: string) => {
    const clean = next.trim().replace(/\s+/g, " ");
    setName(clean);
    try {
      localStorage.setItem(REVIEWER_KEY, clean);
    } catch {
      /* keep it for this page only */
    }
  };
  return [name, save];
}

/** Label a run's answers without seeing the scorer's verdict, then compare the two. */
export function ReviewPage() {
  const { id = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const [reviewer, setReviewer] = useReviewer();
  const calibration = useApi(`calibration:${id}:${reviewer}`, (s) => api.calibration(id, reviewer, s));
  const all = calibration.data;
  // the API lists LLM judges first, so the default is the scorer that most needs checking
  const scorer = params.get("scorer") ?? all?.[0]?.scorer ?? "";
  const current = all?.find((c) => c.scorer === scorer);

  return (
    <>
      <header className="page-head">
        <p className="crumbs">
          <Link to="/">Suites</Link> /{" "}
          {all?.[0] && <Link to={`/suites/${encodeURIComponent(all[0].suite_name)}`}>{all[0].suite_name}</Link>} /{" "}
          <Link to={`/runs/${encodeURIComponent(id)}`} className="mono">
            {id}
          </Link>{" "}
          /
        </p>
        <h1>Check scorers against people</h1>
      </header>
      {calibration.error && <ErrorBox error={calibration.error} />}
      {calibration.loading && !all && <Loading />}
      {all?.length === 0 && <Empty>This run has no scores to check.</Empty>}
      {/* applied on blur or Enter: every name has its own queue */}
      <form
        className="toolbar"
        onSubmit={(e) => {
          e.preventDefault();
          setReviewer(String(new FormData(e.currentTarget).get("reviewer") ?? ""));
        }}
      >
        <label>
          Your name
          <input
            key={reviewer}
            name="reviewer"
            defaultValue={reviewer}
            maxLength={100}
            placeholder="unnamed"
            autoComplete="off"
            onBlur={(e) => e.target.value !== reviewer && setReviewer(e.target.value)}
          />
        </label>
        {all && all.length > 0 && (
          <label>
            Scorer
            <select value={scorer} onChange={(e) => setParams({ scorer: e.target.value })} aria-label="Scorer">
              {all.map((c) => (
                <option key={c.scorer} value={c.scorer}>
                  {c.scorer}
                  {c.is_judge ? " (LLM judge)" : ""}
                </option>
              ))}
            </select>
          </label>
        )}
      </form>
      {all && all.length > 0 && (
        <Queue
          key={`${id}:${scorer}:${reviewer}`}
          runId={id}
          scorer={scorer}
          reviewer={reviewer}
          onChange={calibration.reload}
        />
      )}
      {current && <CalibrationPanel c={current} />}
    </>
  );
}

interface QueueProps {
  runId: string;
  scorer: string;
  reviewer: string;
  onChange: () => void;
}

function Queue({ runId, scorer, reviewer, onChange }: QueueProps) {
  const queue = useApi(`review:${runId}:${scorer}:${reviewer}`, (s) => api.review(runId, scorer, reviewer, s));
  // answers labelled here since the queue was fetched, oldest first
  const [done, setDone] = useState<string[]>([]);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [error, setError] = useState<Error>();
  const busy = useRef(false);

  const items = queue.data?.items ?? [];
  const open = items.filter((i) => !done.includes(i.key));
  const todo = [
    ...open.filter((i) => !skipped.includes(i.key)),
    ...skipped.flatMap((k) => open.filter((i) => i.key === k)),
  ];
  const item = todo[0];
  const total = queue.data?.total ?? 0;
  const labelled = (queue.data?.labelled ?? 0) + (items.length - open.length);

  const attempt = async (action: () => Promise<void>) => {
    if (busy.current) return; // a second key press must not label the next answer unseen
    busy.current = true;
    setError(undefined);
    try {
      await action();
      onChange();
    } catch (e) {
      setError(e instanceof Error ? e : new Error(String(e)));
    } finally {
      busy.current = false;
    }
  };

  const label = (target: ReviewItem, passed: boolean) =>
    attempt(async () => {
      await api.saveLabel(runId, { scorer, key: target.key, reviewer, passed, note: note.trim() });
      setDone((d) => [...d, target.key]);
      setNote("");
      if (todo.length === 1 && labelled + 1 < total) queue.reload(); // more than one page
    });

  const skip = (target: ReviewItem) => {
    setSkipped((s) => [...s.filter((k) => k !== target.key), target.key]);
    setNote("");
  };

  const last = done.at(-1);
  const undo = () => {
    if (!last) return;
    void attempt(async () => {
      await api.deleteLabel(runId, scorer, last, reviewer);
      setDone((d) => d.filter((k) => k !== last));
      queue.reload();
    });
  };

  const onKey = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (e.target instanceof HTMLElement && e.target.closest("input, select, textarea")) return;
    const key = e.key.toLowerCase();
    if (key === "u") undo();
    else if (item && key === "p") void label(item, true);
    else if (item && key === "f") void label(item, false);
    else if (item && key === "s") skip(item);
  };
  const handler = useRef(onKey);
  useEffect(() => {
    handler.current = onKey;
  });
  useEffect(() => {
    const listen = (e: KeyboardEvent) => handler.current(e);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);

  return (
    <section className="panel" aria-label="answer to label">
      <div className="toolbar">
        <h2>
          {item ? <>Does this answer pass “{scorer}”?</> : "Your verdicts"}{" "}
          {queue.data && (
            <span className="muted small" role="status">
              {labelled} of {total} labelled
            </span>
          )}
        </h2>
        <button type="button" disabled={!last} onClick={undo}>
          Undo
        </button>
      </div>
      {(error ?? queue.error) && <ErrorBox error={(error ?? queue.error)!} />}
      {queue.loading && !queue.data && <Loading />}
      {queue.data && !item && <Empty>{total ? "You have labelled every answer." : "This scorer graded no answers."}</Empty>}
      {item && (
        <>
          <p className="muted small">
            <span className="mono">{item.case_id}</span>
            {item.n_results > 1 && `, given ${item.n_results} times in this run`}. The scorer's verdict and other
            people's stay hidden until you have given yours.
          </p>
          <div className="pair">
            <div>
              <h3>Prompt</h3>
              <pre>{item.rendered_prompt}</pre>
            </div>
            <div>
              <h3>Expected</h3>
              <pre>{display(item.expected) || <span className="muted">none</span>}</pre>
            </div>
          </div>
          <h3>Answer</h3>
          <pre data-testid="answer">{item.output}</pre>
          <div className="review-actions">
            <label className="grow">
              Note (optional)
              <input value={note} maxLength={2000} onChange={(e) => setNote(e.target.value)} />
            </label>
            <button type="button" onClick={() => void label(item, true)} aria-keyshortcuts="p">
              Pass<kbd aria-hidden="true">P</kbd>
            </button>
            <button type="button" onClick={() => void label(item, false)} aria-keyshortcuts="f">
              Fail<kbd aria-hidden="true">F</kbd>
            </button>
            <button type="button" onClick={() => skip(item)} aria-keyshortcuts="s">
              Skip<kbd aria-hidden="true">S</kbd>
            </button>
          </div>
        </>
      )}
    </section>
  );
}
