import { useEffect, useState, type KeyboardEvent } from "react";
import { day, kickoff, matchPath, percent, useApi, type Fixture, type LeagueCode, type Match, type Meta, type Metric, type Prediction } from "../api";
import { Headlines } from "../Headlines";
import { Lineups } from "../Lineups";
import { transition } from "../motion";
import { Shirt } from "../Shirt";
import { Form, matchStatus, OutcomeBar, Scoreboard, Share } from "../shared";

function initialTeams(teams: string[], fixtures: { home: string; away: string }[]): [string, string] {
  const query = new URLSearchParams(location.search);
  const home = query.get("home") ?? "", away = query.get("away") ?? "";
  if (teams.includes(home) && teams.includes(away) && home !== away) return [home, away];
  return fixtures.length ? [fixtures[0].home, fixtures[0].away] : [teams[0], teams[1]];
}

function ScoreGrid({ p }: { p: Prediction }) {
  // Kept with its match, so the choice clears when the match changes while the cells stay and shift colour.
  const [chosen, setChosen] = useState<{ p: Prediction; cell: [number, number] } | null>(null);
  const active = chosen?.p === p ? chosen.cell : null;
  const top = p.top_scores[0];
  const [h, a] = active ?? [top.home, top.away];
  const max = Math.max(...p.grid.flat());
  const goals = p.grid.map((_, i) => i);

  // Arrow keys move between scores. Tab enters and leaves the grid in one step.
  const move = (event: KeyboardEvent<HTMLTableElement>) => {
    const step = ({ ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] } as Record<string, [number, number]>)[event.key];
    if (!step) return;
    event.preventDefault();
    event.currentTarget.tBodies[0].rows[h + step[0]]?.querySelectorAll("td")[a + step[1]]?.focus();
  };

  return (
    <div className="coupon">
      <p className="readout" aria-live="off">
        <strong>{p.home} {h}–{a} {p.away}</strong>
        <span>{percent(p.grid[h][a], 1)}{active ? "" : ", the likeliest score"}</span>
      </p>
      <table className="grid" role="grid" onKeyDown={move} onMouseLeave={() => setChosen(null)}>
        <caption className="sr">Probability of each score. Rows are {p.home} goals, columns are {p.away} goals. Use the arrow keys to move between scores.</caption>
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
                  <td key={j} tabIndex={i === h && j === a ? 0 : -1} onFocus={() => setChosen({ p, cell: [i, j] })} onMouseEnter={() => setChosen({ p, cell: [i, j] })} onClick={() => setChosen({ p, cell: [i, j] })}
                    className={`cell o${side} ${strength > (side === 1 ? 0.62 : 0.85) ? "strong" : ""} ${i === top.home && j === top.away ? "top" : ""} ${active && i === h && j === a ? "active" : ""}`}
                    style={{ "--s": `${Math.round(6 + strength * 94)}%`, "--from-top": Math.abs(i - top.home) + Math.abs(j - top.away) } as React.CSSProperties}>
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

function FixtureStrip({ matches, fixtures, home, away, onPick }: {
  matches: Match[]; fixtures: Fixture[]; home: string; away: string; onPick: (home: string, away: string) => void;
}) {
  return (
    <div className="strip" role="group" aria-label="Today's and next matches">
      {matches.map((m) => (
        <button key={m.id} aria-pressed={m.home === home && m.away === away} onClick={() => onPick(m.home, m.away)}>
          <span className={`status ${m.state}`}>{matchStatus(m)}</span>
          {[m.home, m.away].map((team, i) => <span key={team} className="side"><Shirt team={team} />{team}<b>{m.score[i]}</b></span>)}
        </button>
      ))}
      {fixtures.map((f) => (
        <button key={f.id} aria-pressed={f.home === home && f.away === away} onClick={() => onPick(f.home, f.away)}>
          <time dateTime={f.kickoff}>{kickoff(f.kickoff)}</time>
          <span className="side"><Shirt team={f.home} />{f.home}</span><span className="side"><Shirt team={f.away} />{f.away}</span>
          <span className="outcome-bar" aria-hidden="true">{f.probabilities.map((v, i) => <i key={i} className={`o${i}`} style={{ flexGrow: v }} />)}</span>
        </button>
      ))}
    </div>
  );
}

export function Predict({ meta, league, fixtures, matches }: { meta: Meta; league: LeagueCode; fixtures: Fixture[]; matches: Match[] }) {
  const [metric, setMetric] = useState<Metric>("score");
  const [[home, away], setTeams] = useState(() => initialTeams(meta.teams, [...matches.filter((m) => m.state === "live"), ...fixtures]));
  const page = matchPath(home, away, league);
  const { data: p, error } = useApi<Prediction>(page);
  const started = matches.find((m) => m.home === home && m.away === away);
  // Matches being played come before today's finished ones.
  const inState = (state: Match["state"]) => matches.filter((m) => m.state === state);

  useEffect(() => { history.replaceState(null, "", page); document.title = `${home} v ${away} prediction | Coupon`; }, [page, home, away]);

  // Choosing the team already on the other side swaps them.
  const choose = (side: 0 | 1, team: string) => transition(() => setTeams(([h, a]) =>
    side === 0 ? [team, team === a ? h : a] : [team === h ? a : h, team]));

  const select = (side: 0 | 1, label: string, value: string) => (
    <label><Shirt team={value} glides />{label}
      <select value={value} onChange={(e) => choose(side, e.target.value)}>
        {meta.teams.map((t) => <option key={t}>{t}</option>)}
      </select>
    </label>
  );

  return (
    <>
      <section className="field">
        {fixtures.length + matches.length > 0 && <FixtureStrip matches={[...inState("live"), ...inState("finished")]} fixtures={fixtures} home={home} away={away} onPick={(h, a) => transition(() => setTeams([h, a]))} />}
        <div className="field-inner">
          <div className="pitch">
            <h1>Every {meta.name} score, before kick-off.</h1>
            <p>Choose a match. {meta.has_chances ? "You get the chance of each scoreline, and who's likeliest to score, set one up or get booked." : "You get the chance of each scoreline, from how both teams have been playing."}</p>
            <div className="teams">
              {select(0, "Home team", home)}
              <button className="swap" onClick={() => transition(() => setTeams([away, home]))}>Swap sides</button>
              {select(1, "Away team", away)}
            </div>
            {started && <Scoreboard m={started} />}
            {started && <p>These chances are from before kick-off. They don't change with the score.</p>}
            {p && <OutcomeBar probabilities={p.probabilities} home={p.home} away={p.away} odds />}
            {p && <Share label="Share this prediction" path={page} text={`${p.home} v ${p.away}: ${p.home} win ${percent(p.probabilities[0])}, draw ${percent(p.probabilities[1])}, ${p.away} win ${percent(p.probabilities[2])}.`} />}
            {error && <p className="notice" role="alert">{error}</p>}
          </div>
          {p ? <ScoreGrid p={p} /> : <div className="coupon placeholder" />}
        </div>
      </section>

      {p && <Lineups key={`${p.home}-${p.away}`} p={p} started={started} metric={metric} onMetric={setMetric} />}
      {p && <Headlines home={p.home} away={p.away} />}

      {p && (
        <section className="page detail">
          <div>
            <h2>What to expect</h2>
            <dl className="facts">
              <div><dt>Goals for {p.home}, on average</dt><dd>{p.expected_goals[0].toFixed(1)}</dd></div>
              <div><dt>Goals for {p.away}, on average</dt><dd>{p.expected_goals[1].toFixed(1)}</dd></div>
              <div><dt>Both teams score</dt><dd>{percent(p.both_score)}</dd></div>
            </dl>
          </div>
          <div>
            <h2>How many goals?</h2>
            <dl className="facts ladder">
              {p.goals_over.map((chance, i) => <div key={i}><dt>{i + 1} or more</dt><dd><i aria-hidden="true" style={{ width: percent(chance * 0.7, 1) }} />{percent(chance)}</dd></div>)}
            </dl>
          </div>
          <div>
            <h2>Side by side</h2>
            <table className="data duel">
              <thead><tr><th scope="col"><span className="sr">Chance</span></th><th scope="col">{p.home}</th><th scope="col">{p.away}</th></tr></thead>
              <tbody>
                <tr><th scope="row">Win or draw</th><td>{percent(p.probabilities[0] + p.probabilities[1])}</td><td>{percent(p.probabilities[2] + p.probabilities[1])}</td></tr>
                <tr><th scope="row">Score first</th><td>{percent(p.first_goal[0])}</td><td>{percent(p.first_goal[1])}</td></tr>
                <tr><th scope="row">Let none in</th><td>{percent(p.clean_sheet[0])}</td><td>{percent(p.clean_sheet[1])}</td></tr>
                <tr><th scope="row">Win by two or more</th><td>{percent(p.win_by_two[0])}</td><td>{percent(p.win_by_two[1])}</td></tr>
              </tbody>
            </table>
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
