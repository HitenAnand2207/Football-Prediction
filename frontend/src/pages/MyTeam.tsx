import { useEffect, useState, type MouseEvent } from "react";
import { day, kickoff, matchPath, percent, useApi, type Headline, type LeagueCode, type TeamMatches } from "../api";
import { HeadlineList } from "../Headlines";
import { transition } from "../motion";
import { Loading, Scoreboard } from "../shared";
import { Shirt } from "../Shirt";

const keyFor = (league: LeagueCode) => (league === "pl" ? "my-team" : `my-team-${league}`);

function savedTeam(key: string) {
  try { return localStorage.getItem(key) ?? ""; } catch { return ""; }
}

function Club({ team, league, go }: { team: string; league: LeagueCode; go: (event: MouseEvent<HTMLAnchorElement>) => void }) {
  const query = `?team=${encodeURIComponent(team)}`;
  const { data: matches, error } = useApi<TeamMatches>(`/team${query}`, 60);
  const news = useApi<Headline[]>(`/news${query}`);
  if (!matches) return error ? <p className="notice" role="alert">{error}</p> : <Loading />;
  const [latest, ...earlier] = matches.played;
  const isNew = (n: Headline) => !!latest && Date.parse(n.published) > Date.parse(latest.kickoff);
  const since = news.data?.filter(isNew).slice(0, 8) ?? [], before = news.data?.filter((n) => !isNew(n)).slice(0, 8 - since.length) ?? [];
  return (
    <div className="my-team">
      <div>
        {latest && <Scoreboard m={latest} />}
        <h2>Next matches</h2>
        {matches.next.length ? (
          <ul className="ranking">
            {matches.next.map((f) => {
              const home = f.home === team, other = home ? f.away : f.home;
              return (
                <li key={f.id}>
                  <a href={matchPath(f.home, f.away, league)} onClick={go}>
                    <Shirt team={other} />
                    <span><strong>{other}</strong> {home ? "at home" : "away"}<small>{kickoff(f.kickoff)}</small></span>
                    <b>{percent(f.probabilities[home ? 0 : 2])}<small>to win</small></b>
                  </a>
                </li>
              );
            })}
          </ul>
        ) : <p>No dates set yet.</p>}
        {earlier.length > 0 && <>
          <h2>Earlier results</h2>
          <dl className="facts">
            {earlier.map((m) => <div key={m.id}><dt>{day(m.kickoff.slice(0, 10))}</dt><dd>{m.home} {m.score[0]}–{m.score[1]} {m.away}</dd></div>)}
          </dl>
        </>}
      </div>
      <div>
        {since.length > 0 && <><h2>News since kick-off</h2><HeadlineList items={since} /></>}
        {before.length > 0 && <><h2>{since.length ? "Earlier news" : "Latest news"}</h2><HeadlineList items={before} /></>}
        {news.error && <p>{news.error}</p>}
        {news.data?.length === 0 && <p>No headlines right now. Try again later.</p>}
      </div>
    </div>
  );
}

export function MyTeam({ teams, league, go }: { teams: string[]; league: LeagueCode; go: (event: MouseEvent<HTMLAnchorElement>) => void }) {
  const key = keyFor(league);
  const [saved, setSaved] = useState(() => savedTeam(key));
  const team = teams.includes(saved) ? saved : ""; // a relegated club is no longer in the list

  useEffect(() => {
    try { localStorage.setItem(key, saved); } catch { /* private browsing: the choice lasts until you leave */ }
  }, [key, saved]);

  const choose = (name: string) => transition(() => { setSaved(name); scrollTo(0, 0); });

  if (!team) return (
    <section className="page">
      <h1>Choose your team</h1>
      <p className="lede">See its live score, latest news and next matches here. Your choice is saved in this browser, so there's no need to sign in.</p>
      <div className="clubs">
        {teams.map((t) => <button key={t} onClick={() => choose(t)}><Shirt team={t} glides />{t}</button>)}
      </div>
    </section>
  );
  return (
    <section className="page">
      <header className="club"><Shirt team={team} glides /><h1>{team}</h1><button className="link" onClick={() => choose("")}>Change team</button></header>
      <Club key={team} team={team} league={league} go={go} />
    </section>
  );
}
