import { useCallback, useEffect, useState, type MouseEvent } from "react";
import { inLeague, kickoff, LEAGUES, useApi, type Fixture, type LeagueCode, type Picked, type Ranked } from "../api";
import { transition, useTween } from "../motion";
import { Loading } from "../shared";
import { Shirt } from "../Shirt";
import { loadPicks, playAsGuest, savePick, useAccount } from "../store";

type Go = (event: MouseEvent<HTMLAnchorElement>) => void;
const MOST = 20;

function Goals({ team, value, onChange }: { team: string; value: number; onChange: (goals: number) => void }) {
  return (
    <div className="goals-picker" role="group" aria-label={`${team} goals`}>
      <button aria-label={`One more for ${team}`} disabled={value === MOST} onClick={() => onChange(value + 1)}>+</button>
      <output key={value}>{value}</output>
      <button aria-label={`One fewer for ${team}`} disabled={value === 0} onClick={() => onChange(value - 1)}>−</button>
    </div>
  );
}

function Ticket({ f, league, mine, onSaved }: { f: Fixture; league: LeagueCode; mine?: Picked; onSaved: () => void }) {
  const [score, setScore] = useState<[number, number]>(mine?.pick ?? [0, 0]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const saved = mine?.pick.join() === score.join();
  async function save() {
    setBusy(true);
    setError("");
    try { await savePick(f, league, score); onSaved(); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }
  return (
    <li className={`ticket ${saved ? "saved" : ""}`}>
      <time dateTime={f.kickoff}>{kickoff(f.kickoff)}</time>
      <div className="sides">
        <strong><Shirt team={f.home} />{f.home}</strong>
        <Goals team={f.home} value={score[0]} onChange={(g) => setScore([g, score[1]])} />
        <Goals team={f.away} value={score[1]} onChange={(g) => setScore([score[0], g])} />
        <strong><Shirt team={f.away} />{f.away}</strong>
      </div>
      <div className="ticket-foot">
        <span className="muted" role="status">{saved ? `Saved. The model says ${mine!.model.join("–")}.` : mine ? `Your saved pick is ${mine.pick.join("–")}.` : "The model's pick shows once you save yours."}</span>
        <button className="primary" disabled={saved || busy} onClick={save}>{saved ? "Saved" : mine ? "Change pick" : "Save pick"}</button>
      </div>
      {error && <p className="notice" role="alert">{error}</p>}
    </li>
  );
}

const Points = ({ value }: { value: number }) => <>{Math.round(useTween(value))}</>;

function Leaderboard({ me }: { me: string | null }) {
  const { data, error } = useApi<Ranked[]>("/leaderboard", 120);
  if (error) return <p className="muted">{error}</p>;
  if (!data) return <Loading />;
  if (!data.length) return <p>Nobody has points yet. They're given out as soon as matches finish.</p>;
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Leaderboard">
      <table className="data league">
        <thead><tr><th scope="col"><span className="sr">Position</span></th><th scope="col">Name</th><th scope="col">Points</th><th scope="col">Exact scores</th><th scope="col">Matches</th><th scope="col">Model, same matches</th></tr></thead>
        <tbody>{data.map((r, i) => (
          <tr key={r.name} className={r.name === me ? "me" : ""}><td>{i + 1}</td><th scope="row">{r.name}</th><td><strong>{r.points}</strong></td><td>{r.exact}</td><td>{r.played}</td><td>{r.model_points}</td></tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function Play({ league, fixtures, go }: { league: LeagueCode; fixtures?: Fixture[]; go: Go }) {
  const { accounts, name, guest } = useAccount();
  const [picks, setPicks] = useState<Picked[]>();
  const [error, setError] = useState("");
  const playing = !!name || guest;
  const refresh = useCallback(() => { loadPicks().then(setPicks, (e: Error) => setError(e.message)); }, []);
  useEffect(() => { if (playing) refresh(); }, [playing, name, refresh]);

  const done = picks?.filter((p) => p.points !== null) ?? [];
  const sum = (key: "points" | "model_points") => done.reduce((total, p) => total + p[key]!, 0);
  const mine = (f: Fixture) => picks?.find((p) => p.home === f.home && p.away === f.away && p.points === null);

  return (
    <section className="page">
      <h1>Pick the score. Beat the model.</h1>
      <p className="lede">Three points for the exact score, one for the right result. Change a pick as often as you like until kick-off.</p>
      {error && <p className="notice" role="alert">{error}</p>}
      {!playing ? (
        <div className="slip gate">
          <h2>How do you want to play?</h2>
          <p>Guests play in this browser only. An account puts you on the leaderboard.</p>
          <p className="choices"><button className="primary" onClick={() => transition(playAsGuest)}>Play as a guest</button>
            {accounts && <a href="/account" onClick={go}>Sign in or make an account</a>}</p>
        </div>
      ) : !fixtures || !picks ? !error && <Loading /> : (
        <div className="play">
          <div>
            <h2>Next matches</h2>
            {fixtures.length ? <ul className="tickets">{fixtures.map((f) => <Ticket key={`${f.id} ${mine(f)?.pick}`} f={f} league={league} mine={mine(f)} onSaved={refresh} />)}</ul> : <p>No dates set yet. Try another league.</p>}
          </div>
          <aside>
            <h2>{name ?? "Guest"}</h2>
            <dl className="facts">
              <div><dt>Your points</dt><dd className="big"><Points value={sum("points")} /></dd></div>
              <div><dt>The model, same matches</dt><dd>{sum("model_points")}</dd></div>
              <div><dt>Exact scores</dt><dd>{done.filter((p) => p.points === 3).length}</dd></div>
              <div><dt>Waiting for a result</dt><dd>{picks.length - done.length}</dd></div>
            </dl>
            {!name && <p className="muted">Kept in this browser only.{accounts && <> <a href="/account" onClick={go}>Make an account</a> to join the leaderboard.</>}</p>}
            {picks.length > 0 && <>
              <h2 className="section-heading">All your picks</h2>
              <ul className="history">{picks.slice(0, 20).map((p) => (
                <li key={`${p.season}${p.home}${p.away}`}>
                  <span>{p.home} {p.pick.join("–")} {p.away}<small>{p.score ? `Finished ${p.score.join("–")}. Model said ${p.model.join("–")}.` : `${LEAGUES[p.league]}, ${kickoff(p.kickoff)}`}</small></span>
                  <b className={`p${p.points}`}>{p.points === null ? "" : `+${p.points}`}</b>
                </li>
              ))}</ul>
            </>}
          </aside>
        </div>
      )}
      {accounts && <><h2 className="section-heading">Leaderboard, all leagues</h2><Leaderboard me={name} /></>}
      <p className="muted section-heading">Just for fun: there are no prizes and no money. Want something quicker? <a href={inLeague("/challenge", league)} onClick={go}>Guess a past match</a>.</p>
    </section>
  );
}
