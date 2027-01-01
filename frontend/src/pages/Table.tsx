import { inLeague, percent, useApi, type LeagueCode, type Meta, type Season, type TableRow } from "../api";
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

const small = (p: number) => (p === 0 ? "–" : p < 0.01 ? "<1%" : p > 0.99 && p < 1 ? ">99%" : percent(p));

function Finish({ league }: { league: LeagueCode }) {
  const { data, error } = useApi<Season>(inLeague("/season", league));
  if (error) return <p className="notice" role="alert">{error}</p>;
  if (!data) return <Loading />;
  const most = Math.max(...data.rows.flatMap((r) => r.finishes));
  return (
    <>
      <div className="scroll" tabIndex={0} role="region" aria-label="How the season could finish">
        <table className="data league finish">
          <thead><tr><th scope="col"><span className="sr">Expected place</span></th><th scope="col">Team</th><th scope="col">Points, on average</th><th scope="col">Title</th><th scope="col">Top four</th><th scope="col">Bottom {data.relegated === 2 ? "two" : "three"}</th>
            <th scope="col" className="left">Where they finish, 1st to {data.rows.length}th</th></tr></thead>
          <tbody>{data.rows.map((r, i) => (
            <tr key={r.team} style={{ "--row": i } as React.CSSProperties}>
              <td>{i + 1}</td><th scope="row"><Shirt team={r.team} />{r.team}</th><td>{Math.round(r.points)}</td>
              <td>{small(r.title)}</td><td>{small(r.top_four)}</td><td>{small(r.relegated)}</td>
              <td className="left"><span className="places" aria-hidden="true">{r.finishes.map((p, place) => <i key={place} title={`Place ${place + 1}: ${small(p)}`} style={{ "--s": `${Math.round(Math.sqrt(p / most) * 100)}%` } as React.CSSProperties} />)}</span></td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="muted">We tested this on the last two seasons in all five leagues, stopping each one at three dates. Chances that averaged {percent(data.check.calibration[2].predicted)} came true {percent(data.check.calibration[2].observed)} of the time.{data.relegated === 2 && " The club third from last plays off to stay up, which isn't counted here."} Points deductions aren't included.</p>
    </>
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
      <h2 className="section-heading">How it could finish</h2>
      <p>We play the rest of the season 10,000 times. Brighter squares are likelier places.</p>
      <Finish league={league} />
    </section>
  );
}
