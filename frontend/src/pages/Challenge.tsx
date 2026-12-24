import { useCallback, useEffect, useState } from "react";
import { api, day, useApi, type ChallengeMatch, type Leaderboard, type Reveal, type Tally } from "../api";
import { Form, OutcomeBar } from "../shared";

const EMPTY: Tally = { played: 0, correct: 0, model_correct: 0 };

export function Challenge({ user, onSignIn }: { user: string | null; onSignIn: () => void }) {
  const [match, setMatch] = useState<ChallengeMatch | null>();
  const [reveal, setReveal] = useState<Reveal | null>(null);
  const [tally, setTally] = useState<Tally>(EMPTY);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { data: board } = useApi<Leaderboard>(`/leaderboard?after=${tally.played}`);

  const next = useCallback(async () => {
    setError("");
    try {
      const r = await api<{ match: ChallengeMatch | null; record: Tally | null }>("/challenge");
      setMatch(r.match);
      setReveal(null);
      if (r.record) setTally(r.record);
    } catch (e) { setError((e as Error).message); }
  }, []);

  useEffect(() => { void next(); }, [next]);

  async function choose(pick: number) {
    if (!match || busy) return;
    setBusy(true);
    setError("");
    try {
      const r = await api<Reveal>("/challenge", { match_id: match.id, pick });
      setReveal(r);
      setTally((t) => r.record ?? {
        played: t.played + 1, correct: t.correct + +r.correct, model_correct: t.model_correct + +r.model_correct,
      });
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  const options = match ? [`${match.home} win`, "Draw", `${match.away} win`] : [];

  return (
    <section className="page challenge">
      <div>
        <h1>Beat the model</h1>
        <p className="lede">Here's a real Premier League match. Like the model, you only get results from before kick-off. Who won?</p>
        {error && <p className="notice" role="alert">{error}</p>}
        {match === null && <p>You've picked every match. Check the leaderboard to see how you did.</p>}
        {match && (
          <div className="slip">
            <p className="muted">{day(match.date)}</p>
            <div className="versus">
              <div><h2>{match.home}</h2><Form items={match.form.home} /></div>
              <p className="final" aria-live="polite">{reveal ? `${reveal.score[0]}–${reveal.score[1]}` : "v"}</p>
              <div><h2>{match.away}</h2><Form items={match.form.away} /></div>
            </div>
            <div className="options">
              {options.map((label, i) => (
                <button key={i} disabled={!!reveal || busy} onClick={() => choose(i)}
                  className={reveal ? `${reveal.pick === i ? "picked" : ""} ${reveal.result === i ? "right" : ""}` : ""}>
                  <span className="box" aria-hidden="true">{reveal?.pick === i && <svg viewBox="0 0 20 20"><path d="M3 3l14 14M17 3L3 17" /></svg>}</span>
                  {label}
                  {reveal?.result === i && <small>Result</small>}
                </button>
              ))}
            </div>
            {reveal && (
              <div className="verdict">
                <p role="status"><strong>{reveal.correct ? "You got it." : "Not this time."}</strong>{" "}
                  The model went for {reveal.model_pick === 1 ? "a draw" : `a ${options[reveal.model_pick]}`} and was {reveal.model_correct ? "right" : "wrong"}.</p>
                <OutcomeBar probabilities={reveal.model_probabilities} home={match.home} away={match.away} />
                <button className="primary" onClick={next}>Next match</button>
              </div>
            )}
          </div>
        )}
      </div>
      <aside>
        <h2>Your score</h2>
        <dl className="facts">
          <div><dt>You</dt><dd>{tally.correct} of {tally.played}</dd></div>
          <div><dt>The model, same matches</dt><dd>{tally.model_correct} of {tally.played}</dd></div>
        </dl>
        {!user && <p>This score disappears when you leave. <button className="link inline" onClick={onSignIn}>Sign in</button> to save your next picks.</p>}
        <h2>Leaderboard</h2>
        {board?.rows.length ? (
          <table className="data">
            <thead><tr><th scope="col">Player</th><th scope="col">Right</th><th scope="col">Model</th></tr></thead>
            <tbody>{board.rows.map((r) => (
              <tr key={r.username} className={r.username === user ? "me" : ""}>
                <th scope="row">{r.username}</th><td>{r.correct} of {r.played}</td><td>{r.model_correct}</td>
              </tr>))}
            </tbody>
          </table>
        ) : <p>Nobody has qualified yet. Make {board?.min_picks ?? 10} picks while signed in to be first.</p>}
      </aside>
    </section>
  );
}
