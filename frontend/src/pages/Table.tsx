import { inLeague, useApi, type LeagueCode, type Meta, type TableRow } from "../api";
import { Shirt } from "../Shirt";
import { Loading } from "../shared";

function Strength({ value, max }: { value: number; max: number }) {
  const width = `${(Math.abs(value) / max) * 50}%`;
  const label = `${value > 0 ? "+" : ""}${Math.round((Math.exp(value) - 1) * 100)}%`;
  return (
    <span className="strength">
      <span className="track" aria-hidden="true"><i className={value >= 0 ? "up" : "down"} style={value >= 0 ? { left: "50%", width } : { right: "50%", width }} /></span>
      {label}
    </span>
  );
}

export function Table({ meta, league }: { meta?: Meta; league: LeagueCode }) {
  const { data: rows, error } = useApi<TableRow[]>(inLeague("/table", league));
  const max = rows ? Math.max(...rows.flatMap((r) => [Math.abs(r.attack), Math.abs(r.defence)])) : 1;
  return (
    <section className="page">
      <h1>{meta?.name} table and team strength {meta?.season}</h1>
      <p className="lede">Points say what happened. Strength is the model's view of how well a team is playing now: attack is goals scored compared with an average side, defence is goals prevented. Recent matches and shots on target count for more.</p>
      {error && <p className="notice" role="alert">{error}</p>}
      {!rows && !error && <Loading />}
      {rows && (
        <div className="scroll" tabIndex={0} role="region" aria-label="League table">
          <table className="data league">
            <thead>
              <tr>
                <th scope="col"><span className="sr">Position</span></th><th scope="col">Team</th>
                <th scope="col">Played</th><th scope="col">Won</th><th scope="col">Drawn</th><th scope="col">Lost</th>
                <th scope="col">Goals</th><th scope="col">Points</th>
                <th scope="col" className="left">Attack</th><th scope="col" className="left">Defence</th><th scope="col" className="left">Last five</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.team}>
                  <td>{r.position}</td><th scope="row"><Shirt team={r.team} />{r.team}</th>
                  <td>{r.played}</td><td>{r.won}</td><td>{r.drawn}</td><td>{r.lost}</td>
                  <td>{r.gf}–{r.ga}</td><td><strong>{r.points}</strong></td>
                  <td className="left"><Strength value={r.attack} max={max} /></td>
                  <td className="left"><Strength value={r.defence} max={max} /></td>
                  <td className="left"><span className="form-run">{r.form.map((f, i) => <span key={i} className={f}>{f}</span>)}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
