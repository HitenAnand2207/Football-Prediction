import { useEffect, useState, type MouseEvent } from "react";
import { day, useApi, type Fixture, type Match, type Meta } from "./api";
import { transition } from "./motion";
import { Accuracy } from "./pages/Accuracy";
import { Challenge } from "./pages/Challenge";
import { MyTeam } from "./pages/MyTeam";
import { Predict } from "./pages/Predict";
import { Record } from "./pages/Record";
import { Table } from "./pages/Table";
import { Loading } from "./shared";

const PAGES = [
  { path: "/", label: "Predict" },
  { path: "/my-team", label: "My team" },
  { path: "/challenge", label: "Challenge" },
  { path: "/table", label: "Table" },
  { path: "/accuracy", label: "Accuracy" },
  { path: "/record", label: "Record" },
];

export function App() {
  const [path, setPath] = useState(location.pathname);
  const { data: meta, error } = useApi<Meta>("/meta");
  const fixtures = useApi<Fixture[]>("/fixtures", 600);
  const scores = useApi<Match[]>("/live", 60);

  useEffect(() => {
    const onPop = () => setPath(location.pathname);
    addEventListener("popstate", onPop);
    return () => removeEventListener("popstate", onPop);
  }, []);

  const go = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    history.pushState(null, "", event.currentTarget.href);
    document.documentElement.classList.add("lit"); // the floodlights come on once per visit
    transition(() => { setPath(location.pathname); scrollTo(0, 0); });
  };

  return (
    <>
      <header className="masthead">
        <a className="brand" href="/" onClick={go}>
          <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 3l14 14M17 3L3 17" /></svg>
          Coupon
        </a>
        <nav aria-label="Main">
          {PAGES.map((p) => (
            <a key={p.path} href={p.path} onClick={go} aria-current={path === p.path ? "page" : undefined}>{p.label}</a>
          ))}
        </nav>
        <p className="league-name"><strong>Premier League</strong><small>More leagues coming soon</small></p>
      </header>

      <main>
        {error && <p className="notice" role="alert">{error}</p>}
        {path === "/my-team" ? meta ? <MyTeam teams={meta.teams} go={go} /> : !error && <Loading />
          : path === "/challenge" ? <Challenge />
          : path === "/table" ? <Table meta={meta} />
          : path === "/accuracy" ? <Accuracy />
          : path === "/record" ? <Record />
          : path === "/" ? meta && (fixtures.data || fixtures.error) && (scores.data || scores.error) ? <Predict meta={meta} fixtures={fixtures.data ?? []} matches={scores.data ?? []} /> : !error && <Loading />
          : <section className="page"><h1>There's no page here</h1><p><a href="/" onClick={go}>Go to match predictions</a></p></section>}
      </main>

      <footer>
        <div>
          {meta && <p>Results up to {day(meta.through)}. Players and fitness updated {new Date(meta.players_updated).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}.</p>}
          <p>Data from football-data.co.uk and Fantasy Premier League. Headlines from the BBC and the Guardian. Not affiliated with any of them.</p>
          <p>These are estimates, not betting advice. If gambling stops being fun, <a href="https://www.begambleaware.org">GambleAware</a> can help.</p>
        </div>
        <p><a href="/docs">Free API</a></p>
      </footer>
    </>
  );
}
