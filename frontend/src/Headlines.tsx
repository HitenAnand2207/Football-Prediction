import { useApi, type Headline } from "./api";
import { Shirt } from "./Shirt";

export function ago(iso: string) {
  const hours = Math.max(0, (Date.now() - Date.parse(iso)) / 3.6e6);
  if (hours < 1) return "under an hour ago";
  if (hours < 24) return `${Math.floor(hours)}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

/** Up to three headlines that mention the player's surname. */
export function headlinesAbout(name: string, news: Headline[] = []) {
  const surname = name.split(/[. ]/).pop()!.replace(/[^\p{L}'-]/gu, "");
  if (surname.length <= 3) return [];
  const mention = new RegExp(`(^|[^\\p{L}])${surname}([^\\p{L}]|$)`, "u");
  return news.filter((n) => mention.test(n.title)).slice(0, 3);
}

export function HeadlineList({ items }: { items: Headline[] }) {
  return (
    <ul className="headlines">
      {items.map((n) => (
        <li key={n.link}><a href={n.link} target="_blank" rel="noreferrer">{n.title}</a><small>{n.source}, {ago(n.published)}</small></li>
      ))}
    </ul>
  );
}

function Club({ team }: { team: string }) {
  const { data, error } = useApi<Headline[]>(`/news?team=${encodeURIComponent(team)}`);
  return (
    <div>
      <h3><Shirt team={team} />{team}</h3>
      {error && <p>{error}</p>}
      {data && (data.length ? <HeadlineList items={data.slice(0, 5)} /> : <p>No headlines right now. Try again later.</p>)}
    </div>
  );
}

export function Headlines({ home, away }: { home: string; away: string }) {
  return (
    <section className="page news">
      <h2>In the news</h2>
      <p className="lede">Read these before you trust the numbers. Headlines are shown for you to judge and don't change any chance above.</p>
      <div className="columns"><Club key={home} team={home} /><Club key={away} team={away} /></div>
    </section>
  );
}
