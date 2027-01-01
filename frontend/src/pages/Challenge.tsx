import { useCallback, useEffect, useState } from "react";
import { api, day, inLeague, LEAGUES, type ChallengeMatch, type LeagueCode, type Reveal, type Tally } from "../api";
import { transition } from "../motion";
import { Form, Loading, OutcomeBar, Share } from "../shared";
import { Shirt } from "../Shirt";
import { keep, read } from "../store";

const keyFor = (league: LeagueCode) => (league === "pl" ? "challenge-score" : `challenge-score-${league}`);
const EMPTY: Tally = { played: 0, correct: 0, model_correct: 0 };

function savedTally(key: string): Tally {
  try {
    return { ...EMPTY, ...JSON.parse(read(key) ?? "{}") };
  } catch {
    return EMPTY;
  }
}

export function Challenge({ league }: { league: LeagueCode }) {
  const key = keyFor(league);
  const [match, setMatch] = useState<ChallengeMatch>();
  const [reveal, setReveal] = useState<Reveal | null>(null);
  const [tally, setTally] = useState<Tally>(() => savedTally(key));
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const next = useCallback(async () => {
    setError("");
    try {
      const match = await api<ChallengeMatch>(inLeague("/challenge", league));
      transition(() => { setMatch(match); setReveal(null); });
    } catch (e) { setError((e as Error).message); }
  }, [league]);

  useEffect(() => { void next(); }, [next]);

  useEffect(() => keep(key, JSON.stringify(tally)), [key, tally]);

  async function choose(pick: number) {
    if (!match || busy) return;
    setBusy(true);
    setError("");
    try {
      const r = await api<Reveal>(`/challenge/${encodeURIComponent(match.id)}?pick=${pick}`);
      setReveal(r);
      setTally((t) => ({
        played: t.played + 1, correct: t.correct + +r.correct, model_correct: t.model_correct + +r.model_correct,
      }));
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  const options = match ? [`${match.home} win`, "Draw", `${match.away} win`] : [];

  return (
    <section className="page challenge">
      <div>
        <h1>Beat the model</h1>
        <p className="lede">Here's a real {LEAGUES[league]} match. Like the model, you only get results from before kick-off. Who won?</p>
        {error && <p className="notice" role="alert">{error}</p>}
        {!match && !error && <Loading />}
        {match && (
          <div className="slip">
            <p className="muted">{day(match.date)}</p>
            <div className="versus">
              <div><Shirt team={match.home} /><h2>{match.home}</h2><Form items={match.form.home} /></div>
              <p className="final" aria-live="polite"><span key={reveal ? "score" : "v"} className={reveal ? "revealed" : ""}>{reveal ? `${reveal.score[0]}–${reveal.score[1]}` : "v"}</span></p>
              <div><Shirt team={match.away} /><h2>{match.away}</h2><Form items={match.form.away} /></div>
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
                {reveal.correct && <span className="burst" aria-hidden="true">{Array.from({ length: 18 }, (_, i) => <i key={i} style={{ "--n": i } as React.CSSProperties} />)}</span>}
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
        <p className="muted">Kept in this browser, and in your account if you're signed in.</p>
        {tally.played > 0 && <Share label="Share your score" path={inLeague("/challenge", league)}
          text={`I called ${tally.correct} of ${tally.played} ${LEAGUES[league]} results. The model got ${tally.model_correct}. Can you beat it?`} />}
        {tally.played > 0 && <button className="link" onClick={() => setTally(EMPTY)}>Start again from zero</button>}
      </aside>
    </section>
  );
}
