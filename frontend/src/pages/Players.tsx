import { useEffect, useState } from "react";
import { fairOdds, inLeague, kickoff, percent, useApi, type Headline, type LeagueCode, type Meta, type PlayerMatch, type PlayerRow } from "../api";
import { ago, headlinesAbout, HeadlineList } from "../Headlines";
import { Loading } from "../shared";
import { Shirt } from "../Shirt";

type Sort = "chance" | "goals" | "assists" | "yellows";
const SHOWN = 40;
const plain = (text: string) => text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();

function savedIds(key: string): number[] {
  try {
    const ids = JSON.parse(localStorage.getItem(key) ?? "[]");
    return Array.isArray(ids) ? ids : [];
  } catch { return []; }
}

function PlayerCard({ p, meta, followed, onFollow, onClose }: { p: PlayerRow; meta: Meta; followed: boolean; onFollow: () => void; onClose: () => void }) {
  const history = useApi<PlayerMatch[]>(meta.has_chances ? `/player/${p.id}` : null);
  const { data: news } = useApi<Headline[]>(`/news?team=${encodeURIComponent(p.team)}`);
  const named = headlinesAbout(p.name, news);
  return (
    <section className="slip player-card" aria-label={p.name}>
      <header className="club"><Shirt team={p.team} /><h2>{p.name}</h2>
        <button className="link" aria-pressed={followed} onClick={onFollow}>{followed ? "Stop following" : "Follow"}</button>
        <button className="link" onClick={onClose}>Close</button></header>
      <p className="muted">{p.position}, {p.team}</p>
      {p.fitness && <p className="fitness">{p.fitness}{p.fitness_updated && ` (${ago(p.fitness_updated)})`}</p>}
      <div className="columns">
        <div>
          <h3>This season</h3>
          <dl className="facts">
            <div><dt>Goals</dt><dd>{p.goals}</dd></div>
            <div><dt>Assists</dt><dd>{p.assists}</dd></div>
            {p.appearances !== null && <div><dt>Appearances</dt><dd>{p.appearances}</dd></div>}
            {p.minutes !== null && <div><dt>Minutes</dt><dd>{p.minutes}</dd></div>}
            <div><dt>Yellow and red cards</dt><dd>{p.yellows} and {p.reds}</dd></div>
          </dl>
        </div>
        <div>
          <h3>Next match</h3>
          {p.next ? <p>{p.next.home} v {p.next.away}, {kickoff(p.next.kickoff)}</p> : <p>No date set yet.</p>}
          {p.chances ? (
            <dl className="facts">
              <div><dt>Chance to score</dt><dd>{percent(p.chances.score)}, fair odds {fairOdds(p.chances.score)}</dd></div>
              <div><dt>Chance to assist</dt><dd>{percent(p.chances.assist)}</dd></div>
              <div><dt>Chance to be booked</dt><dd>{percent(p.chances.booked)}</dd></div>
            </dl>
          ) : <p className="muted">{meta.has_chances ? "No chances, because this player isn't available." : "We don't give La Liga players a chance of scoring, because the data it needs isn't free."}</p>}
        </div>
      </div>
      {history.error && <p className="muted">{history.error}</p>}
      {!!history.data?.length && <>
        <h3>Latest matches</h3>
        <div className="scroll" tabIndex={0} role="region" aria-label={`${p.name}'s latest matches`}>
          <table className="data">
            <thead><tr><th scope="col">Match</th><th scope="col">Score</th><th scope="col">Minutes</th><th scope="col">Goals</th><th scope="col">Expected goals</th><th scope="col">Assists</th><th scope="col">Cards</th></tr></thead>
            <tbody>{history.data.map((m) => (
              <tr key={m.kickoff}><th scope="row">{m.opponent} {m.at_home ? "at home" : "away"}</th><td>{m.score[0]}–{m.score[1]}</td><td>{m.minutes}</td>
                <td>{m.goals}</td><td>{m.xg.toFixed(1)}</td><td>{m.assists}</td><td>{m.reds ? "Red" : m.yellows ? "Yellow" : ""}</td></tr>
            ))}</tbody>
          </table>
        </div>
      </>}
      {named.length > 0 && <><h3>In the news</h3><HeadlineList items={named} /></>}
    </section>
  );
}

function PlayerTable({ rows, label, chances, onPick }: { rows: PlayerRow[]; label: string; chances: boolean; onPick: (id: number) => void }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={label}>
      <table className="data league">
        <thead><tr><th scope="col"><span className="sr">Club colours</span></th><th scope="col">Player</th><th scope="col" className="left">Team</th><th scope="col">Goals</th><th scope="col">Assists</th><th scope="col">Yellow cards</th>
          {chances && <th scope="col">Scores next match</th>}</tr></thead>
        <tbody>{rows.map((p) => (
          <tr key={p.id}><td><Shirt team={p.team} /></td><th scope="row"><button className="link" onClick={() => onPick(p.id)}>{p.name}</button></th><td className="left">{p.team}</td>
            <td>{p.goals}</td><td>{p.assists}</td><td>{p.yellows}</td>{chances && <td>{p.chances ? percent(p.chances.score) : "Out"}</td>}</tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function Players({ meta, league }: { meta: Meta; league: LeagueCode }) {
  const { data, error } = useApi<PlayerRow[]>(inLeague("/players", league), 600);
  const key = `followed-${league}-${meta.season}`; // the source gives players new ids every season
  const [followed, setFollowed] = useState(() => savedIds(key));
  const [chosen, setChosen] = useState(() => Number(new URLSearchParams(location.search).get("player")) || 0);
  const [search, setSearch] = useState("");
  const [team, setTeam] = useState("");
  const [sort, setSort] = useState<Sort>("goals");
  const [all, setAll] = useState(false);

  useEffect(() => {
    try { localStorage.setItem(key, JSON.stringify(followed)); } catch { /* private browsing: kept until you leave */ }
  }, [key, followed]);
  useEffect(() => { history.replaceState(null, "", inLeague(chosen ? `/players?player=${chosen}` : "/players", league)); }, [chosen, league]);

  if (!data) return <section className="page">{error ? <p className="notice" role="alert">{error}</p> : <Loading />}</section>;
  const value = (p: PlayerRow) => (sort === "chance" ? p.chances?.score ?? -1 : p[sort]);
  const found = data.filter((p) => (!team || p.team === team) && plain(p.name).includes(plain(search.trim()))).sort((a, b) => value(b) - value(a));
  const news = data.filter((p) => p.fitness && p.fitness_updated).sort((a, b) => Date.parse(b.fitness_updated!) - Date.parse(a.fitness_updated!)).slice(0, 8);
  const mine = data.filter((p) => followed.includes(p.id));
  const player = data.find((p) => p.id === chosen);
  const pick = (id: number) => { setChosen(id); scrollTo(0, 0); };
  const follow = (id: number) => setFollowed((ids) => (ids.includes(id) ? ids.filter((i) => i !== id) : [...ids, id]));

  return (
    <section className="page">
      <h1>{meta.name} player updates</h1>
      <p className="lede">Choose a player for their season, next match and news. Follow the ones you care about and they stay at the top, saved in this browser.</p>
      {player && <PlayerCard key={player.id} p={player} meta={meta} followed={followed.includes(player.id)} onFollow={() => follow(player.id)} onClose={() => setChosen(0)} />}
      {mine.length > 0 && <><h2 className="section-heading">Players you follow</h2><PlayerTable rows={mine} label="Players you follow" chances={meta.has_chances} onPick={pick} /></>}
      {news.length > 0 && <>
        <h2 className="section-heading">Latest fitness news</h2>
        <ul className="updates">{news.map((p) => (
          <li key={p.id}><Shirt team={p.team} /><span><button className="link" onClick={() => pick(p.id)}>{p.name}</button> {p.fitness} <small className="muted">{p.team}, {ago(p.fitness_updated!)}</small></span></li>
        ))}</ul>
      </>}
      <h2 className="section-heading">All players</h2>
      <div className="filters">
        <label>Name<input type="search" value={search} onChange={(e) => setSearch(e.target.value)} /></label>
        <label>Team<select value={team} onChange={(e) => setTeam(e.target.value)}><option value="">All teams</option>{meta.teams.map((t) => <option key={t}>{t}</option>)}</select></label>
        <label>Most<select value={sort} onChange={(e) => setSort(e.target.value as Sort)}>
          <option value="goals">Goals</option><option value="assists">Assists</option><option value="yellows">Yellow cards</option>
          {meta.has_chances && <option value="chance">Likely to score next</option>}</select></label>
      </div>
      {found.length ? <PlayerTable rows={all ? found : found.slice(0, SHOWN)} label="All players" chances={meta.has_chances} onPick={pick} /> : <p>No players match. Try a shorter name or another team.</p>}
      {!all && found.length > SHOWN && <button className="link" onClick={() => setAll(true)}>Show all {found.length} players</button>}
    </section>
  );
}
