import { fairOdds, percent, type FormItem, type Triple } from "./api";
import { useTween } from "./motion";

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
