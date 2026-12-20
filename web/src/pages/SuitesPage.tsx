import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api } from "../api";
import { Empty, ErrorBox, Loading, ScoreBar } from "../components/common";
import { pct, when } from "../format";
import { useApi } from "../useApi";

export function SuitesPage() {
  const suites = useApi("suites", (s) => api.suites(s));
  return (
    <>
      <header className="page-head">
        <h1>Eval suites</h1>
        <p className="muted">Every suite with stored runs, newest score first. Start a run from a suite file below.</p>
      </header>
      {suites.error && <ErrorBox error={suites.error} />}
      {suites.loading && !suites.data && <Loading />}
      {suites.data && suites.data.length === 0 && (
        <Empty>
          No runs stored yet. Run <code>llm-eval run examples/suites/ticket-triage.yaml</code> or start one below.
        </Empty>
      )}
      <div className="cards">
        {suites.data?.map((s) => (
          <Link key={s.name} to={`/suites/${encodeURIComponent(s.name)}`} className="card suite-card">
            <h2>{s.name}</h2>
            <ScoreBar value={s.latest_overall} label="latest weighted score" />
            <dl className="kv">
              <dt>pass rate</dt>
              <dd>{pct(s.latest_pass_rate)}</dd>
              <dt>runs</dt>
              <dd>{s.run_count}</dd>
              <dt>last run</dt>
              <dd>{when(s.last_run_at)}</dd>
            </dl>
          </Link>
        ))}
      </div>
      <StartRun onStarted={suites.reload} />
    </>
  );
}

function StartRun({ onStarted }: { onStarted: () => void }) {
  const files = useApi("suite-files", (s) => api.suiteFiles(s));
  const navigate = useNavigate();
  const [file, setFile] = useState("");
  const [models, setModels] = useState<string[]>([]);
  const [label, setLabel] = useState("");
  const [useCache, setUseCache] = useState(false);
  const [repeats, setRepeats] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error>();

  const valid = useMemo(() => (files.data ?? []).filter((f) => f.valid), [files.data]);
  const selected = valid.find((f) => f.file === file);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected) return;
    setBusy(true);
    setError(undefined);
    try {
      const res = await api.startRun({
        suite_file: selected.file,
        models: models.length ? models : undefined,
        label: label || undefined,
        cache: useCache ? "use" : undefined,
        repeats: repeats ? Number(repeats) : undefined,
      });
      onStarted();
      navigate(`/runs/${encodeURIComponent(res.run_id)}`);
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setBusy(false);
    }
  };

  if (files.error) return <ErrorBox error={files.error} />;
  if (!files.data?.length) return null;
  const invalid = files.data.filter((f) => !f.valid);

  return (
    <section className="panel">
      <h2>Start a run</h2>
      <form className="start-form" onSubmit={submit}>
        <label>
          Suite file
          <select
            value={file}
            onChange={(e) => {
              setFile(e.target.value);
              setModels([]);
              setRepeats("");
            }}
          >
            <option value="">Choose…</option>
            {valid.map((f) => (
              <option key={f.file} value={f.file}>
                {f.file} ({f.n_cases} cases{(f.repeats ?? 1) > 1 ? ` × ${f.repeats} samples` : ""})
              </option>
            ))}
          </select>
        </label>
        {selected && (
          <fieldset>
            <legend>Models (none ticked = all)</legend>
            {selected.models.map((m) => (
              <label key={m} className="check">
                <input
                  type="checkbox"
                  checked={models.includes(m)}
                  onChange={(e) => setModels((cur) => (e.target.checked ? [...cur, m] : cur.filter((x) => x !== m)))}
                />
                {m}
              </label>
            ))}
          </fieldset>
        )}
        <label>
          Label
          <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="optional" maxLength={200} />
        </label>
        <label title="Run every case this many times to measure how consistent the model is">
          Samples per case
          <input
            type="number"
            min={1}
            max={50}
            value={repeats}
            onChange={(e) => setRepeats(e.target.value)}
            placeholder={String(selected?.repeats ?? 1)}
            className="narrow"
          />
        </label>
        <label className="check" title="Replay outputs of identical earlier model calls instead of paying for them again">
          <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
          Reuse cached outputs
        </label>
        <button type="submit" className="primary" disabled={!selected || busy}>
          {busy ? "Starting…" : "Run"}
        </button>
      </form>
      {error && <ErrorBox error={error} />}
      {invalid.length > 0 && (
        <details className="muted small">
          <summary>{invalid.length} invalid suite file(s)</summary>
          {invalid.map((f) => (
            <pre key={f.file}>
              {f.file}: {f.error}
            </pre>
          ))}
        </details>
      )}
    </section>
  );
}
