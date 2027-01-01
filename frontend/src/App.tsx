import { useEffect, useState, type MouseEvent } from "react";
import { day, inLeague, LEAGUES, leagueInUrl, useApi, type Fixture, type LeagueCode, type Match, type Meta } from "./api";
import { transition } from "./motion";
import { Account } from "./pages/Account";
import { Accuracy } from "./pages/Accuracy";
import { Challenge } from "./pages/Challenge";
import { Home } from "./pages/Home";
import { CONTACT, Privacy, Terms } from "./pages/Legal";
import { MyTeam } from "./pages/MyTeam";
import { Players } from "./pages/Players";
import { Play } from "./pages/Play";
import { Predict } from "./pages/Predict";
import { Record } from "./pages/Record";
import { Table } from "./pages/Table";
import { Loading } from "./shared";
import { loadAccount, useAccount } from "./store";

const PAGES = [
  { path: "/predict", label: "Predict" },
  { path: "/table", label: "Table" },
  { path: "/play", label: "Play" },
  { path: "/challenge", label: "Challenge" },
  { path: "/my-team", label: "My team" },
  { path: "/players", label: "Players" },
  { path: "/accuracy", label: "Accuracy" },
  { path: "/record", label: "Record" },
];
const LEGAL = [
  { path: "/privacy", label: "Privacy" },
  { path: "/terms", label: "Terms" },
];
const OTHERS = [{ path: "/", label: "Football predictions" }, { path: "/account", label: "Your account" }];
const EVERY_LEAGUE = ["/", "/account", "/record", "/privacy", "/terms"]; // pages that don't belong to one league

export function App() {
  const [path, setPath] = useState(location.pathname);
  const [league, setLeague] = useState(leagueInUrl);
  const { ready, name, guest } = useAccount();

  useEffect(() => { void loadAccount(); }, []);

  useEffect(() => {
    const onPop = () => { setPath(location.pathname); setLeague(leagueInUrl()); };
    addEventListener("popstate", onPop);
    return () => removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => { // a match sets its own title
    if (path !== "/predict") document.title = `${[...PAGES, ...LEGAL, ...OTHERS].find((p) => p.path === path)?.label ?? "Page not found"}${EVERY_LEAGUE.includes(path) ? "" : `, ${LEAGUES[league]}`} | Coupon`;
  }, [path, league]);

  const go = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    history.pushState(null, "", event.currentTarget.href);
    document.documentElement.classList.add("lit"); // the floodlights come on once per visit
    transition(() => { setPath(location.pathname); setLeague(leagueInUrl()); scrollTo(0, 0); });
  };

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="masthead">
        <a className="brand" href={inLeague("/", league)} onClick={go}>
          <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 3l14 14M17 3L3 17" /></svg>
          Coupon
        </a>
        <nav aria-label="Main">
          {PAGES.map((p) => (
            <a key={p.path} href={inLeague(p.path, league)} onClick={go} aria-current={path === p.path ? "page" : undefined}>{p.label}</a>
          ))}
        </nav>
        <a className="who" href={inLeague("/account", league)} onClick={go} aria-current={path === "/account" ? "page" : undefined}>{name ?? (guest ? "Guest" : "Sign in")}</a>
        {!EVERY_LEAGUE.includes(path) && <nav className="leagues" aria-label="League">
          {(Object.keys(LEAGUES) as LeagueCode[]).map((code) => (
            <a key={code} href={inLeague(path, code)} onClick={go} aria-current={league === code ? "true" : undefined}>{LEAGUES[code]}</a>
          ))}
        </nav>}
      </header>
      {/* Starts again when someone signs in, except on the account page, which still has a recovery code to show. */}
      {ready ? <Site key={`${league} ${path === "/account" ? "" : name}`} path={path} league={league} go={go} /> : <Loading />}
    </>
  );
}

/** Everything that belongs to one league. Starts afresh when the league changes. */
function Site({ path, league, go }: { path: string; league: LeagueCode; go: (event: MouseEvent<HTMLAnchorElement>) => void }) {
  const { data: meta, error } = useApi<Meta>(inLeague("/meta", league));
  const fixtures = useApi<Fixture[]>(inLeague("/fixtures", league), 600);
  const scores = useApi<Match[]>(inLeague("/live", league), 60);
  return (
    <>
      <main id="main" tabIndex={-1}>
        {error && <p className="notice" role="alert">{error}</p>}
        {path === "/" ? <Home go={go} />
          : path === "/account" ? <Account go={go} />
          : path === "/play" ? <Play league={league} fixtures={fixtures.data} go={go} />
          : path === "/my-team" ? meta ? <MyTeam teams={meta.teams} league={league} go={go} /> : !error && <Loading />
          : path === "/players" ? meta ? <Players meta={meta} league={league} /> : !error && <Loading />
          : path === "/challenge" ? <Challenge league={league} />
          : path === "/table" ? <Table meta={meta} league={league} />
          : path === "/accuracy" ? <Accuracy league={league} />
          : path === "/record" ? <Record />
          : path === "/privacy" ? <Privacy />
          : path === "/terms" ? <Terms />
          : path === "/predict" ? meta && (fixtures.data || fixtures.error) && (scores.data || scores.error) ? <Predict meta={meta} league={league} fixtures={fixtures.data ?? []} matches={scores.data ?? []} /> : !error && <Loading />
          : <section className="page"><h1>There's no page here</h1><p><a href={inLeague("/", league)} onClick={go}>Go to the home page</a></p></section>}
      </main>

      <footer>
        <div>
          {meta && <p>Results up to {day(meta.through)}. {meta.players_updated && <>Players updated {new Date(meta.players_updated).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}.</>}</p>}
          <p>Data from football-data.co.uk, Fantasy Premier League and ESPN. Headlines from the BBC and the Guardian. Not affiliated with any of them.</p>
          <p>These are estimates, not betting advice. If gambling stops being fun, <a href="https://www.begambleaware.org">GambleAware</a> can help.</p>
        </div>
        <nav className="footer-links" aria-label="About this site">
          {LEGAL.map((p) => <a key={p.path} href={inLeague(p.path, league)} onClick={go} aria-current={path === p.path ? "page" : undefined}>{p.label}</a>)}
          <a href={CONTACT}>Contact</a>
        </nav>
      </footer>
    </>
  );
}
