import { useEffect, useRef, useState, type MouseEvent } from "react";
import { inLeague, kickoff, LEAGUES, matchPath, percent, useApi, type HomeData, type LeagueFixture, type Triple } from "../api";
import { still, transition } from "../motion";
import { Loading } from "../shared";
import { Shirt } from "../Shirt";

type Go = (event: MouseEvent<HTMLAnchorElement>) => void;
const MATCHES = 1000, LENGTH = 5200, FALL = 650, W = 600, H = 400, DOT = 9, GAP = 24;
const COLOURS = ["#3987e5", "#8d9b94", "#e8475a"];

/** Each dot is one pretend match, drawn at random with the model's chances, falling onto the pile for its result. */
function deal(chances: Triple) {
  const width = (W - 2 * GAP) / 3, across = Math.floor(width / DOT), counts: Triple = [0, 0, 0];
  return Array.from({ length: MATCHES }, (_, i) => {
    const r = Math.random(), pile = r < chances[0] ? 0 : r < chances[0] + chances[1] ? 1 : 2;
    const n = counts[pile]++;
    // Dots come quickly at first, then slow down for the last few.
    return { pile, start: (LENGTH - FALL) * (i / MATCHES) ** 1.35, x: pile * (width + GAP) + (n % across + 0.5) * DOT, row: Math.floor(n / across) };
  });
}

function Simulator({ f, go }: { f: LeagueFixture; go: Go }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [counts, setCounts] = useState<Triple>([0, 0, 0]);
  const [run, setRun] = useState(0);
  const [done, setDone] = useState(false);
  const [a, b, c] = f.probabilities;

  useEffect(() => {
    const paint = canvas.current!.getContext("2d")!, scale = Math.min(2, devicePixelRatio || 1);
    canvas.current!.width = W * scale;
    canvas.current!.height = H * scale;
    paint.scale(scale, scale);
    const dots = deal([a, b, c]);
    const begin = performance.now() - (still() ? LENGTH : 0);
    setDone(false);
    let frame = requestAnimationFrame(function draw(time) {
      const at = Math.max(0, time - begin), landed: Triple = [0, 0, 0];
      // A very likely result makes a pile too tall to fit, so rows close up as it grows.
      const tallest = Math.max(...dots.filter((d) => d.start <= at).map((d) => d.row), 0);
      const rise = Math.min(DOT, (H - 40) / (tallest + 1));
      paint.clearRect(0, 0, W, H);
      for (const d of dots) {
        if (d.start > at) break;
        const t = Math.min(1, (at - d.start) / FALL), floor = H - (d.row + 0.5) * rise;
        // Falls under gravity, with one small bounce at the end.
        const drop = t < 0.75 ? (t / 0.75) ** 2 : 1 - 0.06 * (1 - ((t - 0.875) / 0.125) ** 2);
        if (t === 1) landed[d.pile]++;
        paint.fillStyle = COLOURS[d.pile];
        paint.beginPath();
        paint.arc(d.x, -DOT + (floor + DOT) * drop, 3.6, 0, 7);
        paint.fill();
      }
      setCounts(landed);
      if (at < LENGTH) frame = requestAnimationFrame(draw); else setDone(true);
    });
    return () => cancelAnimationFrame(frame);
  }, [a, b, c, run]);

  const names = [`${f.home} win`, "Draw", `${f.away} win`];
  return (
    <figure className="simulator">
      <p className="versus-line"><span><Shirt team={f.home} />{f.home}</span><span>{f.away}<Shirt team={f.away} /></span></p>
      <p className="status">{LEAGUES[f.league]}, <time dateTime={f.kickoff}>{kickoff(f.kickoff)}</time></p>
      <canvas ref={canvas} aria-hidden="true" />
      <dl>{names.map((name, i) => <div key={i} className={`o${i}`}><dt>{name}</dt><dd aria-hidden={!done}>{counts[i]}</dd></div>)}</dl>
      <figcaption>
        <span>Pretend results, drawn with the model's chances: {percent(a)}, {percent(b)} and {percent(c)}.</span>
        <button className="link" disabled={!done} onClick={() => setRun(run + 1)}>Play it again</button>
        <a href={matchPath(f.home, f.away, f.league)} onClick={go}>See every score</a>
      </figcaption>
    </figure>
  );
}

const pickOf = (f: LeagueFixture) => { const i = f.probabilities.indexOf(Math.max(...f.probabilities)); return { text: [`${f.home} to win`, "Draw", `${f.away} to win`][i], team: [f.home, f.home, f.away][i], chance: f.probabilities[i] }; };

export function Home({ go }: { go: Go }) {
  const { data, error } = useApi<HomeData>("/home", 60);
  const [chosen, setChosen] = useState<number>();
  if (!data) return <section className="field hero">{error ? <p className="notice" role="alert">{error}</p> : <Loading />}</section>;
  const match = data.next.find((f) => f.id === chosen) ?? data.next[0];
  const tested = data.leagues.reduce((n, l) => n + l.tested, 0);
  const right = (key: "accuracy" | "market") => data.leagues.reduce((n, l) => n + (l[key] ?? 0) * l.tested, 0) / tested;
  return (
    <>
      <section className="field hero">
        <div className="field-inner">
          <div className="pitch">
            <h1>We play it 1,000 times before kick-off.</h1>
            <p>Chances for every score in five leagues, from a model that shows its mistakes.</p>
            <p className="choices"><a className="primary as-button" href="/predict" onClick={go}>See the predictions</a><a href="/play" onClick={go}>Pick your own scores</a></p>
          </div>
          {match ? <Simulator key={match.id} f={match} go={go} /> : <p>No matches have dates yet.</p>}
        </div>
        {data.next.length > 0 && (
          <div className="strip" role="group" aria-label="Choose a match to play out">
            {data.next.map((f) => (
              <button key={f.id} aria-pressed={f.id === match.id} onClick={() => transition(() => setChosen(f.id))}>
                <time dateTime={f.kickoff}>{kickoff(f.kickoff)}</time>
                <span className="side"><Shirt team={f.home} />{f.home}</span><span className="side"><Shirt team={f.away} />{f.away}</span>
                <span className="outcome-bar" aria-hidden="true">{f.probabilities.map((v, i) => <i key={i} className={`o${i}`} style={{ flexGrow: v }} />)}</span>
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="page">
        <h2 className="reveal">Who wins each league?</h2>
        <p className="lede reveal">We play out the rest of every season 10,000 times and count who finishes top.</p>
        <ul className="races">
          {data.leagues.map((l) => (
            <li key={l.code} className="reveal">
              <a href={inLeague("/table", l.code)} onClick={go}>
                <h3>{l.name}</h3>
                {l.favourites.length ? l.favourites.map((t) => (
                  <span key={t.team} className="race"><Shirt team={t.team} /><span>{t.team}<i style={{ width: percent(t.title, 1) }} /></span><b>{t.title < 0.01 ? "<1%" : percent(t.title)}</b></span>
                )) : <span className="race"><Shirt team={l.leader} /><span>{l.leader} lead now</span></span>}
              </a>
            </li>
          ))}
        </ul>
      </section>

      {data.surest.length > 0 && (
        <section className="page columns">
          <div className="reveal">
            <h2>What it's surest about this week</h2>
            <ol className="ranking">
              {data.surest.map((f) => { const p = pickOf(f); return (
                <li key={f.id}><a href={matchPath(f.home, f.away, f.league)} onClick={go}><Shirt team={p.team} /><span><strong>{p.text}</strong><small>{f.home} v {f.away}, {kickoff(f.kickoff)}</small></span><b>{percent(p.chance)}</b></a></li>
              ); })}
            </ol>
          </div>
          <div className="reveal">
            <h2>How often is it right?</h2>
            <dl className="scores">
              <div><dt>Our model</dt><dd>{percent(right("accuracy"))}</dd></div>
              <div><dt>Bookmakers</dt><dd>{percent(right("market"))}</dd></div>
            </dl>
            <p>Measured on {tested.toLocaleString("en-GB")} matches it hadn't seen. Picking win, draw or loss at random gets about a third. Bookmakers are still ahead of us.</p>
            <p className="choices"><a href="/accuracy" onClick={go}>See the test</a><a href="/record" onClick={go}>See the locked record</a></p>
          </div>
        </section>
      )}
    </>
  );
}
