import { useState } from "react";
import { fairOdds, kickoff, percent, type FormItem, type Match, type Scorer, type Triple } from "./api";
import { useTween } from "./motion";
import { Shirt } from "./Shirt";

const WORD = { W: "Won", D: "Drew", L: "Lost" };

export function Form({ items }: { items: FormItem[] }) {
  if (!items.length) return <span className="muted">No matches yet this season</span>;
  return (
    <ol className="form-run" aria-label="Recent results, oldest first">
      {items.map((f) => {
        const text = `${WORD[f.result]} ${f.score} ${f.venue === "home" ? "at home to" : "away at"} ${f.opponent}`;
        return <li key={f.date} className={f.result} title={text}><span aria-hidden="true">{f.result}</span><span className="sr">{text}</span></li>;
      })}
    </ol>
  );
}

/** Opens the phone's share menu, or copies the text and link where there isn't one. */
export function Share({ label, text, path }: { label: string; text: string; path: string }) {
  const [said, setSaid] = useState("");
  async function share() {
    const url = location.origin + path;
    try {
      if (navigator.share) await navigator.share({ text, url });
      else { await navigator.clipboard.writeText(`${text} ${url}`); setSaid("Copied. Paste it anywhere."); }
    } catch (e) {
      if ((e as Error).name !== "AbortError") setSaid(`Couldn't share it. The link is ${url}`);
    }
  }
  return <p className="share"><button className="link" onClick={share}>{label}</button> <span role="status">{said}</span></p>;
}

/** Stays hidden for a moment, so quick loads never flash it. */
export const Loading = () => <p className="loading" role="status">Loading</p>;

const Chance = ({ value }: { value: number }) => <>{percent(useTween(value))}</>;

export function OutcomeBar({ probabilities, home, away, odds }: { probabilities: Triple; home: string; away: string; odds?: boolean }) {
  const names = [`${home} win`, "Draw", `${away} win`];
  return (
    <div className="outcome">
      <dl>
        {names.map((name, i) => (
          <div key={i} className={`o${i}`}><dt>{name}</dt><dd><Chance value={probabilities[i]} /></dd>{odds && <dd className="odds">Fair odds {fairOdds(probabilities[i])}</dd>}</div>
        ))}
      </dl>
      <div className="outcome-bar" aria-hidden="true">
        {probabilities.map((p, i) => <i key={i} className={`o${i}`} style={{ flexGrow: p }} />)}
      </div>
    </div>
  );
}

export const matchStatus = (m: Match) => (m.state === "live" ? `Live, ${m.minute} min` : "Full time");

const Scorers = ({ items }: { items: Scorer[] }) => (
  <ul>{items.map((s) => <li key={`${s.name}${s.own}`}>{s.name}{s.goals > 1 && ` (${s.goals})`}{s.own && " (own goal)"}</li>)}</ul>
);

/** A match that has started: score, minute and scorers. */
export function Scoreboard({ m }: { m: Match }) {
  return (
    <div className="scoreboard">
      <p className={`status ${m.state}`}><strong>{matchStatus(m)}</strong> <time dateTime={m.kickoff}>{kickoff(m.kickoff)}</time></p>
      <div className="versus">
        <div><Shirt team={m.home} /><h2>{m.home}</h2><Scorers items={m.scorers[0]} /></div>
        <p className="final"><span key={m.score.join()} className="revealed">{m.score[0]}–{m.score[1]}</span></p>
        <div><Shirt team={m.away} /><h2>{m.away}</h2><Scorers items={m.scorers[1]} /></div>
      </div>
      {m.state === "live" && <p className="status">Live scores can run a few minutes behind.</p>}
    </div>
  );
}
