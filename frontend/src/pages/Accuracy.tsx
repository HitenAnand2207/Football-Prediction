import { useState } from "react";
import { day, inLeague, percent, useApi, type Evaluation, type LeagueCode, type Metric } from "../api";
import { Loading } from "../shared";

function Calibration({ bins }: { bins: Evaluation["calibration"] }) {
  const [active, setActive] = useState<number | null>(null);
  const x = (v: number) => 44 + v * 340, y = (v: number) => 356 - v * 340;
  const b = active === null ? null : bins[active];
  return (
    <figure>
      <svg viewBox="0 0 400 400" role="group" aria-label="Predicted chance against how often it happened. The same numbers are in the table below.">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line className="gridline" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
            <text x={36} y={y(t) + 4} textAnchor="end">{percent(t)}</text>
            <text x={x(t)} y={376} textAnchor="middle">{percent(t)}</text>
          </g>
        ))}
        <line className="ideal" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
        <text x={x(0.8)} y={y(0.8) + 28} textAnchor="start">Perfect</text>
        <polyline className="series" pathLength={1} points={bins.map((d) => `${x(d.predicted)},${y(d.observed)}`).join(" ")} />
        {bins.map((d, i) => (
          <g key={i} role="img" tabIndex={0} aria-label={`Predicted ${percent(d.predicted)}, happened ${percent(d.observed)}`}
            onMouseEnter={() => setActive(i)} onMouseLeave={() => setActive(null)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
            <circle cx={x(d.predicted)} cy={y(d.observed)} r={18} fill="transparent" />
            <circle className="dot" cx={x(d.predicted)} cy={y(d.observed)} r={active === i ? 7 : 5} />
          </g>
        ))}
        <text x={x(0.5)} y={396} textAnchor="middle">Chance the model gave</text>
        <text x={x(0) + 6} y={y(1) - 4}>How often it happened</text>
      </svg>
      <figcaption>{b ? `Given ${percent(b.predicted)} on average, happened ${percent(b.observed)} of the time (${b.count} forecasts).`
        : "Point at a dot for its numbers."}</figcaption>
      <details>
        <summary>Show as a table</summary>
        <table className="data">
          <thead><tr><th scope="col">Chance given</th><th scope="col">Happened</th><th scope="col">Forecasts</th></tr></thead>
          <tbody>{bins.map((d) => <tr key={d.predicted}><td>{percent(d.predicted)}</td><td>{percent(d.observed)}</td><td>{d.count}</td></tr>)}</tbody>
        </table>
      </details>
    </figure>
  );
}

const KIND: Record<Metric, string> = { score: "Score", assist: "Assist", booked: "Be booked" };

export function Accuracy({ league }: { league: LeagueCode }) {
  const { data: e, error } = useApi<Evaluation>(inLeague("/evaluation", league));
  if (error) return <section className="page"><p className="notice" role="alert">{error}</p></section>;
  if (!e) return <section className="page"><Loading /></section>;
  const ours = e.rows.find((r) => r.kind === "model")!;
  const market = e.rows.find((r) => r.kind === "market");
  const margin = 1.96 * Math.sqrt((ours.accuracy * (1 - ours.accuracy)) / e.matches);
  return (
    <section className="page">
      <h1>It calls {percent(ours.accuracy)} of matches right{market && `. Bookmakers manage ${percent(market.accuracy)}`}.</h1>
      <p className="lede">Tested on {e.matches} matches from {day(e.from)} to {day(e.to)}. Each was predicted using only earlier results, the way you'd have to do it in real life.</p>
      <div className="columns">
        <div>
          <h2>Against the alternatives</h2>
          <table className="data compare">
            <thead><tr><th scope="col">Forecaster</th><th scope="col">Right result</th><th scope="col">Log loss</th><th scope="col">Rank score</th></tr></thead>
            <tbody>
              {e.rows.map((r) => (
                <tr key={r.name} className={r.kind === "model" ? "me" : ""}>
                  <th scope="row">{r.name}<span className="bar" aria-hidden="true"><i className={r.kind} style={{ width: percent(r.accuracy, 1) }} /></span></th>
                  <td>{percent(r.accuracy, 1)}</td><td>{r.log_loss.toFixed(3)}</td><td>{r.rps.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>Log loss and ranked probability score judge the percentages, not just the pick. Lower is better.</p>
          <h2>How to read this</h2>
          <p>{e.matches} matches is a small sample, so the true accuracy could be about {Math.round(margin * 100)} points either way. Match chances come from results and shots alone. Injuries change the player chances, but not the match result.</p>
          <p>Settings were chosen on {e.tuned_on} matches from 2021 to 2024. The matches on this page had no say in them.</p>
        </div>
        <div>
          <h2>When it says 60%, does it happen 60% of the time?</h2>
          <Calibration bins={e.calibration} />
        </div>
      </div>
      <div className="columns after">
        {e.players && (
          <div>
            <h2>Player chances</h2>
            <p>Checked on gameweeks {e.players.from_week} to {e.players.to_week} this season, for everyone who played. The comparison is an average player in the same position.</p>
            <table className="data compare">
              <thead><tr><th scope="col">Chance to</th><th scope="col">Log loss</th><th scope="col">Average player</th><th scope="col">Forecasts</th></tr></thead>
              <tbody>
                {(Object.keys(KIND) as Metric[]).map((k) => {
                  const r = e.players!.kinds[k];
                  return <tr key={k}><th scope="row">{KIND[k]}</th><td>{r.log_loss.toFixed(3)}</td><td>{r.baseline_log_loss.toFixed(3)}</td><td>{r.forecasts}</td></tr>;
                })}
              </tbody>
            </table>
            <p>Lower is better. All three beat the average, bookings only just, so treat those as a rough guide.</p>
          </div>
        )}
        <div>
          <h2>If you're thinking of betting</h2>
          <p>Bookmaker odds were more accurate than this model.{league === "pl" && " Mixing the two was tested as well, and the best mix was the odds on their own."}</p>
          <p>So when the model disagrees with a bookmaker, the bookmaker is usually closer. Betting on those gaps should be expected to lose money.</p>
        </div>
      </div>
    </section>
  );
}
