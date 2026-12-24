import { useEffect, useState } from "react";
import { day, percent, useApi, type Meta, type Prediction } from "../api";
import { Form, OutcomeBar } from "../shared";

function initialTeams(teams: string[]): [string, string] {
  const query = new URLSearchParams(location.search);
  const home = query.get("home") ?? "", away = query.get("away") ?? "";
  if (teams.includes(home) && teams.includes(away) && home !== away) return [home, away];
  return teams.includes("Liverpool") && teams.includes("Arsenal") ? ["Liverpool", "Arsenal"] : [teams[0], teams[1]];
}

function ScoreGrid({ p }: { p: Prediction }) {
  const [active, setActive] = useState<[number, number] | null>(null);
  const top = p.top_scores[0];
  const [h, a] = active ?? [top.home, top.away];
  const max = Math.max(...p.grid.flat());
  const goals = p.grid.map((_, i) => i);

  return (
    <div className="coupon">
      <p className="readout" aria-live="off">
        <strong>{p.home} {h}–{a} {p.away}</strong>
        <span>{percent(p.grid[h][a], 1)}{active ? "" : ", the likeliest score"}</span>
      </p>
      <table className="grid" onMouseLeave={() => setActive(null)}>
        <caption className="sr">Probability of each score. Rows are {p.home} goals, columns are {p.away} goals.</caption>
        <thead>
          <tr><td /><th colSpan={6} scope="colgroup" className="axis">{p.away} goals</th></tr>
          <tr><td />{goals.map((g) => <th key={g} scope="col" className={g === a ? "on" : ""}>{g}</th>)}</tr>
        </thead>
        <tbody>
          {p.grid.map((row, i) => (
            <tr key={i}>
              <th scope="row" className={i === h ? "on" : ""}>{i}</th>
              {row.map((value, j) => {
                const strength = value / max;
                const side = i > j ? 0 : i === j ? 1 : 2;
                return (
                  <td key={j} onMouseEnter={() => setActive([i, j])} onClick={() => setActive([i, j])}
                    className={`cell o${side} ${strength > (side === 2 ? 0.85 : 0.6) ? "strong" : ""} ${i === top.home && j === top.away ? "top" : ""} ${active && i === h && j === a ? "active" : ""}`}
                    style={{ "--s": `${Math.round(6 + strength * 94)}%` } as React.CSSProperties}>
                    {value >= 0.005 ? Math.round(value * 100) : <span className="muted">{"<1"}</span>}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="axis-side" aria-hidden="true">{p.home} goals</p>
      <p className="key"><i className="o0" />{p.home} win <i className="o1" />Draw <i className="o2" />{p.away} win <span>Chance of each score, %</span></p>
    </div>
  );
}

export function Predict({ meta }: { meta: Meta }) {
  const [[home, away], setTeams] = useState(() => initialTeams(meta.teams));
  const query = `?home=${encodeURIComponent(home)}&away=${encodeURIComponent(away)}`;
  const { data: p, error } = useApi<Prediction>(`/predict${query}`);

  useEffect(() => { history.replaceState(null, "", `/${query}`); }, [query]);

  // Choosing the team already on the other side swaps them.
  const choose = (side: 0 | 1, team: string) => setTeams(([h, a]) =>
    side === 0 ? [team, team === a ? h : a] : [team === h ? a : h, team]);

  const select = (side: 0 | 1, label: string, value: string) => (
    <label>{label}
      <select value={value} onChange={(e) => choose(side, e.target.value)}>
        {meta.teams.map((t) => <option key={t}>{t}</option>)}
      </select>
    </label>
  );

  return (
    <>
      <section className="field">
        <div className="field-inner">
          <div className="pitch">
            <h1>Pick two teams, see every score.</h1>
            <p>The model rates each side's attack and defence from {meta.matches} Premier League results, then works out how likely every scoreline is.</p>
            <div className="teams">
              {select(0, "Home team", home)}
              <button className="swap" onClick={() => setTeams([away, home])}>Swap sides</button>
              {select(1, "Away team", away)}
            </div>
            {p && <OutcomeBar probabilities={p.probabilities} home={p.home} away={p.away} />}
            {error && <p className="notice" role="alert">{error}</p>}
          </div>
          {p ? <ScoreGrid key={`${p.home}-${p.away}`} p={p} /> : <div className="coupon placeholder" />}
        </div>
      </section>

      {p && (
        <section className="page detail">
          <div>
            <h2>What to expect</h2>
            <dl className="facts">
              <div><dt>Goals for {p.home}, on average</dt><dd>{p.expected_goals[0].toFixed(1)}</dd></div>
              <div><dt>Goals for {p.away}, on average</dt><dd>{p.expected_goals[1].toFixed(1)}</dd></div>
              <div><dt>Three or more goals in the match</dt><dd>{percent(p.over_2_5)}</dd></div>
              <div><dt>Both teams score</dt><dd>{percent(p.both_score)}</dd></div>
            </dl>
          </div>
          <div>
            <h2>Last five matches</h2>
            <dl className="facts">
              <div><dt>{p.home}</dt><dd><Form items={p.form.home} /></dd></div>
              <div><dt>{p.away}</dt><dd><Form items={p.form.away} /></dd></div>
            </dl>
          </div>
          <div>
            <h2>When they last met</h2>
            {p.meetings.length ? (
              <dl className="facts">
                {p.meetings.map((m) => <div key={m.date}><dt>{day(m.date)}</dt><dd>{m.home} {m.hg}–{m.ag} {m.away}</dd></div>)}
              </dl>
            ) : <p>No meetings in the data.</p>}
          </div>
        </section>
      )}
    </>
  );
}
