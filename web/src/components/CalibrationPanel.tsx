import { pct } from "../format";
import type { Calibration, CutoffStats } from "../types";
import { Badge } from "./common";

const num = (v: number | null): string => (v === null ? "–" : v.toFixed(2));

const passMark = (c: CutoffStats): string => (c.raw_score !== null ? `${c.raw_score} of 5` : c.cutoff.toFixed(3));

/** How far one scorer's verdicts agree with the human labels, and where they part. */
export function CalibrationPanel({ c }: { c: Calibration }) {
  if (c.n_labels === 0) {
    return (
      <section className="panel">
        <h2>Agreement with people</h2>
        <p className="muted">Label a few answers to see how far {c.scorer} agrees with you.</p>
      </section>
    );
  }
  return (
    <section className="panel" aria-label="agreement with people">
      <h2>
        Agreement with people{" "}
        <span className="muted small">
          {c.n_labels} of {c.n_answers} answers labelled
          {c.n_scorer_errors > 0 && `, ${c.n_scorer_errors} failed gradings left out`}
        </span>
      </h2>
      <dl className="stats">
        <div>
          <dt title="Agreement beyond chance: 1 is perfect, 0 is what guessing would get">Cohen's kappa</dt>
          <dd data-testid="kappa">
            {num(c.kappa)}{" "}
            <span className="muted small">
              {c.kappa === null
                ? "needs both passes and fails"
                : `${c.strength}${c.kappa_ci ? `, 95% CI ${num(c.kappa_ci[0])} to ${num(c.kappa_ci[1])}` : ""}`}
            </span>
          </dd>
        </div>
        <div>
          <dt>Agreement</dt>
          <dd>{pct(c.agreement)}</dd>
        </div>
        <div>
          <dt>Passes what people fail</dt>
          <dd>{pct(c.false_pass_rate)}</dd>
        </div>
        <div>
          <dt>Fails what people pass</dt>
          <dd>{pct(c.false_fail_rate)}</dd>
        </div>
      </dl>
      <HumanCeiling c={c} />
      <div className="calibration-tables">
        <table className="data compact" aria-label="verdict counts">
          <thead>
            <tr>
              <th />
              <th className="num">people pass</th>
              <th className="num">people fail</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">{c.scorer} passes</th>
              <td className="num">{c.confusion.true_pass}</td>
              <td className="num">{c.confusion.false_pass}</td>
            </tr>
            <tr>
              <th scope="row">{c.scorer} fails</th>
              <td className="num">{c.confusion.false_fail}</td>
              <td className="num">{c.confusion.true_fail}</td>
            </tr>
          </tbody>
        </table>
        {c.cutoffs.length > 1 && (
          <table className="data compact" aria-label="pass marks">
            <thead>
              <tr>
                <th>pass mark</th>
                <th className="num">kappa</th>
                <th className="num">agreement</th>
                <th className="num">wrong pass</th>
                <th className="num">wrong fail</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {c.cutoffs.map((k) => (
                <tr key={k.cutoff} className={k.current ? "selected" : undefined}>
                  <td>{passMark(k)}</td>
                  <td className="num">{num(k.kappa)}</td>
                  <td className="num">{pct(k.agreement)}</td>
                  <td className="num">{k.false_pass}</td>
                  <td className="num">{k.false_fail}</td>
                  <td>
                    {k.current && <span className="tag">current</span>}
                    {k.cutoff === c.suggested_cutoff?.cutoff && <span className="tag">best on these labels</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {c.disagreements.length > 0 && (
        <>
          <h3>Disagreements</h3>
          <div className="table-wrap">
            <table className="data compact" aria-label="disagreements">
              <thead>
                <tr>
                  <th>case</th>
                  <th>{c.scorer}</th>
                  <th>people</th>
                  <th>answer</th>
                  <th>{c.scorer}'s reason</th>
                  <th>note</th>
                </tr>
              </thead>
              <tbody>
                {c.disagreements.map((d) => (
                  <tr key={`${d.key}:${d.cell}:${d.repeat}`}>
                    <td className="mono" title={d.cell}>
                      {d.case_id}
                    </td>
                    <td>
                      <Verdict passed={d.scorer_passed} />
                    </td>
                    <td>
                      <Verdict passed={d.human_passed} />
                    </td>
                    <td>{d.output}</td>
                    <td className="reason">{d.reason}</td>
                    <td className="reason">{d.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {c.split_answers.length > 0 && (
        <>
          <h3>People are split</h3>
          <div className="table-wrap">
            <table className="data compact" aria-label="split answers">
              <thead>
                <tr>
                  <th>case</th>
                  <th>answer</th>
                  <th>verdicts</th>
                </tr>
              </thead>
              <tbody>
                {c.split_answers.map((s) => (
                  <tr key={s.key}>
                    <td className="mono">{s.case_id}</td>
                    <td>{s.output}</td>
                    <td>
                      <ul className="votes">
                        {s.votes.map((v) => (
                          <li key={v.reviewer}>
                            <Verdict passed={v.passed} /> {v.reviewer || "unnamed"}
                            {v.note && <span className="muted">: {v.note}</span>}
                          </li>
                        ))}
                      </ul>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {c.n_hidden > 0 && (
        <p className="muted small">
          {c.n_hidden} more {c.n_hidden === 1 ? "row appears" : "rows appear"} here once you have labelled those answers
          yourself.
        </p>
      )}
    </section>
  );
}

/** How far people agree with each other: what one can expect of a scorer. */
function HumanCeiling({ c }: { c: Calibration }) {
  const h = c.human;
  if (!h) {
    return (
      <p className="muted small">
        Ask a second person to label some of these answers to see how far people agree with each other.
      </p>
    );
  }
  const ci = h.alpha_ci ? `, 95% CI ${num(h.alpha_ci[0])} to ${num(h.alpha_ci[1])}` : "";
  return (
    <div data-testid="human-agreement">
      <p>
        Between people:{" "}
        <strong title="Krippendorff's alpha: agreement beyond chance, on the same scale as kappa">
          alpha {num(h.alpha)}
        </strong>
        {h.alpha !== null && ` (${h.strength}${ci})`}, {pct(h.agreement)} agreement on {h.n_answers}{" "}
        {h.n_answers === 1 ? "answer" : "answers"} with several labels.{" "}
        <span className="muted">
          Labels: {c.reviewers.map((r) => `${r.reviewer || "unnamed"} ${r.n_labels}`).join(", ")}.
        </span>
      </p>
      {h.scorer_at_ceiling && (
        <p>
          {c.scorer} agrees with people as well as they agree with each other. Settle the split answers before tuning it
          further.
        </p>
      )}
    </div>
  );
}

function Verdict({ passed }: { passed: boolean }) {
  return <Badge status={passed ? "completed" : "regressed"}>{passed ? "pass" : "fail"}</Badge>;
}
