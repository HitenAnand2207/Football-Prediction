import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { fairOdds, percent, useApi, type Headline, type LineupPlayer, type Match, type Metric, type Player, type Prediction } from "./api";
import { HeadlineList } from "./Headlines";
import { still } from "./motion";
import { Shirt } from "./Shirt";

const METRICS: { key: Metric; tab: string; list: string }[] = [
  { key: "score", tab: "Score", list: "Likeliest to score" },
  { key: "assist", tab: "Assist", list: "Likeliest to set one up" },
  { key: "booked", tab: "Get booked", list: "Likeliest to be booked" },
];
const FORM = {
  rising: "Creating more than usual lately",
  falling: "Creating less than usual lately",
  steady: "Much the same as all season",
  unknown: "Not enough recent minutes to judge form",
};
type Side = 0 | 1;
type Pick = { player: Player; side: Side };

function place<P extends { line: 1 | 2 | 3 | 4 }>(players: P[], side: Side) {
  const depth = { 1: 5, 2: 16.5, 3: 30, 4: 42.5 };
  return players.map((player) => {
    const line = players.filter((q) => q.line === player.line);
    const along = depth[player.line];
    return { player, side, along: side === 0 ? along : 100 - along, across: ((line.indexOf(player) + 1) / (line.length + 1)) * 100 };
  });
}

function Detail({ pick, team }: { pick: Pick; team: string }) {
  const { player: p } = pick;
  const { data: news } = useApi<Headline[]>(`/news?team=${encodeURIComponent(team)}`);
  const surname = p.name.split(/[. ]/).pop()!;
  const named = surname.length > 3 ? news?.filter((n) => new RegExp(`(^|[^\\p{L}])${surname.replace(/[^\p{L}'-]/gu, "")}([^\\p{L}]|$)`, "u").test(n.title)).slice(0, 2) : [];
  return (
    <div className="player">
      <h3><Shirt team={team} />{p.name}</h3>
      <p className="muted">{p.position}, {team}. About {p.expected_minutes} minutes expected.</p>
      <table className="data">
        <thead><tr><th scope="col">Chance to</th><th scope="col">Chance</th><th scope="col">Fair odds</th></tr></thead>
        <tbody>{METRICS.map((m) => (
          <tr key={m.key}><th scope="row">{m.tab}<small>{p.reasons[m.key]}</small></th><td>{percent(p.chances[m.key])}</td><td>{fairOdds(p.chances[m.key])}</td></tr>
        ))}</tbody>
      </table>
      <p>{FORM[p.form]}: {p.recent_goals} scored, {p.recent_assists} assisted in the last six gameweeks.</p>
      {p.fitness && <p className="fitness">{p.fitness}</p>}
      {!!named?.length && <HeadlineList items={named} />}
    </div>
  );
}

function Tabs({ label, options, value, onChange }: { label: string; options: [string, string][]; value: string; onChange: (key: string) => void }) {
  return (
    <div className="tabs" role="group" aria-label={label} style={{ "--tab": options.findIndex(([key]) => key === value), "--tabs": options.length } as CSSProperties}>
      {options.map(([key, text]) => <button key={key} aria-pressed={key === value} onClick={() => onChange(key)}>{text}</button>)}
    </div>
  );
}

function Board({ home, away, children }: { home: string; away: string; children: ReactNode }) {
  const board = useRef<HTMLDivElement>(null);
  const [out, setOut] = useState(still); // with reduced motion they are already in place
  useEffect(() => { // the players run out when the pitch comes into view
    if (!board.current) return;
    const seen = new IntersectionObserver(([entry]) => { if (entry.isIntersecting) { setOut(true); seen.disconnect(); } }, { rootMargin: "0px 0px -25% 0px" });
    seen.observe(board.current);
    return () => seen.disconnect();
  }, []);
  return (
    <div className={`board ${out ? "out" : ""}`} ref={board}>
      <svg className="markings" viewBox="0 0 105 68" preserveAspectRatio="none" aria-hidden="true">
        <path d="M52.5 0V68M0 13.8H16.5V54.2H0M105 13.8H88.5V54.2H105M0 24.8H5.5V43.2H0M105 24.8H99.5V43.2H105" />
        <ellipse cx="52.5" cy="34" rx="9.15" ry="9.15" />
      </svg>
      <span className="team-name"><Shirt team={home} />{home}</span><span className="team-name away"><Shirt team={away} />{away}</span>
      {children}
    </div>
  );
}

/** What a player did, in words. */
function events(q: LineupPlayer) {
  const times = (n: number, word: string) => (n ? [n > 1 ? `${n} ${word}s` : word] : []);
  return [...times(q.goals, "goal"), ...times(q.assists, "assist"), ...times(q.own_goals, "own goal"),
    ...(q.reds ? ["sent off"] : q.yellows ? ["booked"] : []), ...(q.off && !q.reds ? [`off after ${q.minutes} min`] : [])].join(", ");
}

function RealLineup({ p, sides }: { p: Prediction; sides: [LineupPlayer[], LineupPlayer[]] }) {
  const teams = [p.home, p.away];
  return (
    <>
      <Board home={p.home} away={p.away}>
        {sides.flatMap((side, i) => place(side.filter((q) => q.started), i as Side)).map(({ player: q, side, along, across }) => (
          <div key={q.id} className={`spot real ${q.off ? "gone" : ""}`} style={{ "--along": along, "--across": across, "--line": q.line } as CSSProperties}>
            <b aria-hidden="true"><Shirt team={teams[side]} />{q.goals > 0 && <i className="goals">{q.goals}</i>}{q.yellows + q.reds > 0 && <i className={q.reds ? "card red" : "card"} />}</b>
            <span>{q.name}<span className="sr">{events(q) && `, ${events(q)}`}</span></span>
          </div>
        ))}
      </Board>
      <p className="key"><i className="goals" />Goals <i className="card" />Booked <i className="card red" />Sent off <span>Faded shirts have gone off. Players stand by their usual position, not the exact formation.</span></p>
      <div className="columns">
        {sides.map((side, i) => {
          const guess = new Set([p.squads.home, p.squads.away][i].players.filter((q) => q.likely_starter).map((q) => q.id));
          const starters = side.filter((q) => q.started), surprises = starters.filter((q) => !guess.has(q.id));
          const subs = side.filter((q) => !q.started), busy = starters.filter(events);
          return (
            <div key={teams[i]}>
              <h3><Shirt team={teams[i]} />{teams[i]}</h3>
              <dl className="facts">
                <div><dt>Starters we predicted</dt><dd>{11 - surprises.length} of 11</dd></div>
                {surprises.length > 0 && <div><dt>Started, not predicted</dt><dd>{surprises.map((q) => q.name).join(", ")}</dd></div>}
                {busy.map((q) => <div key={q.id}><dt>{q.name}</dt><dd>{events(q)}</dd></div>)}
                {subs.map((q) => <div key={q.id}><dt>{q.name}</dt><dd>{["came on", events(q)].filter(Boolean).join(", ")}</dd></div>)}
              </dl>
            </div>
          );
        })}
      </div>
    </>
  );
}

export function Lineups({ p, started, metric, onMetric }: { p: Prediction; started?: Match; metric: Metric; onMetric: (m: Metric) => void }) {
  const [view, setView] = useState<string>();
  const real = useApi<[LineupPlayer[], LineupPlayer[]] | null>(
    started ? `/lineup?home=${encodeURIComponent(p.home)}&away=${encodeURIComponent(p.away)}` : null, 60);
  const showing = view ?? (started && real.data !== null && !real.error ? "real" : "predicted");
  const teams = [p.home, p.away];
  const everyone: Pick[] = [p.squads.home, p.squads.away].flatMap((s, side) => s.players.map((player) => ({ player, side: side as Side })));
  const ranked = [...everyone].sort((a, b) => b.player.chances[metric] - a.player.chances[metric]).slice(0, 5);
  const [chosen, setChosen] = useState<Pick>();
  const pick = chosen ?? ranked[0];
  const spots = [p.squads.home, p.squads.away].flatMap((s, side) => place(s.players.filter((q) => q.likely_starter), side as Side));
  if (!everyone.length) return null;

  return (
    <section className="lineups">
      <div className="lineups-inner">
        <header>
          <div>
            <h2>{showing === "real" ? "Who's playing" : "Who could decide it"}</h2>
            <p>{showing === "real" ? "The real line-ups, with goals, cards and substitutions."
              : "Our predicted line-ups, from recent minutes and fitness news. Bigger circles mean a bigger chance. Choose a player for the reasons."}</p>
          </div>
          <Tabs label="Line-up" options={[["predicted", "Predicted"], ["real", started?.state === "finished" ? "Actual" : "Live"]]} value={showing} onChange={setView} />
        </header>

        {showing === "real" ? real.data ? <RealLineup p={p} sides={real.data} />
          : <p className="notice waiting">{!started ? "The real line-ups appear here once the match kicks off." : real.data === null || real.error ? "The real line-ups aren't available yet. This page checks again every minute." : "Loading the line-ups."}</p>
        : <>
        <Tabs label="Show chance to" options={METRICS.map((m) => [m.key, m.tab])} value={metric} onChange={(key) => { onMetric(key as Metric); setChosen(undefined); }} />

        <Board home={p.home} away={p.away}>
          {spots.map(({ player, side, along, across }) => {
            const chance = player.chances[metric];
            return (
              <button key={player.id} className={`spot s${side}`} aria-pressed={pick.player.id === player.id}
                onClick={() => setChosen({ player, side })}
                aria-label={`${player.name}, ${teams[side]}, ${percent(chance)}`}
                style={{ "--along": along, "--across": across, "--line": player.line, "--size": 0.42 + 0.58 * Math.sqrt(Math.min(chance, 0.6) / 0.6) } as CSSProperties}>
                <b>{Math.round(chance * 100)}</b><span>{player.name}</span>
              </button>
            );
          })}
        </Board>

        <div className="picks">
          <div>
            <h3>{METRICS.find((m) => m.key === metric)!.list}</h3>
            <ol className="ranking">
              {ranked.map(({ player, side }) => (
                <li key={player.id}>
                  <button aria-pressed={pick.player.id === player.id} onClick={() => setChosen({ player, side })}>
                    <Shirt team={teams[side]} />
                    <span><strong>{player.name}</strong> {teams[side]}<small>{player.reasons[metric]}</small></span>
                    <b>{percent(player.chances[metric])}</b>
                  </button>
                </li>
              ))}
            </ol>
          </div>
          <Detail key={pick.player.id} pick={pick} team={teams[pick.side]} />
          <div>
            <h3>Missing</h3>
            {[p.squads.home, p.squads.away].map((s, i) => (
              <div key={i} className="missing">
                <h4>{teams[i]}</h4>
                {s.missing.length ? <ul>{s.missing.slice(0, 5).map((m) => <li key={m.name}><strong>{m.name}</strong> {m.fitness}</li>)}</ul> : <p>No regular players out.</p>}
              </div>
            ))}
          </div>
        </div>
        </>}
      </div>
    </section>
  );
}
