import { useEffect, useState, type MouseEvent } from "react";
import { api, day, useApi, type Meta } from "./api";
import { AccountDialog, AuthDialog } from "./Auth";
import { Accuracy } from "./pages/Accuracy";
import { Challenge } from "./pages/Challenge";
import { Predict } from "./pages/Predict";
import { Table } from "./pages/Table";

const PAGES = [
  { path: "/", label: "Predict" },
  { path: "/challenge", label: "Beat the model" },
  { path: "/table", label: "Table" },
  { path: "/accuracy", label: "Accuracy" },
];

export function App() {
  const [path, setPath] = useState(location.pathname);
  const [user, setUser] = useState<string | null>(null);
  const [dialog, setDialog] = useState<"auth" | "account" | null>(null);
  const { data: meta, error } = useApi<Meta>("/meta");

  useEffect(() => {
    const onPop = () => setPath(location.pathname);
    addEventListener("popstate", onPop);
    api<{ username: string | null }>("/auth/me").then((r) => setUser(r.username), () => {});
    return () => removeEventListener("popstate", onPop);
  }, []);

  const go = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    history.pushState(null, "", event.currentTarget.href);
    setPath(location.pathname);
    scrollTo(0, 0);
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
        <button className="account" onClick={() => setDialog(user ? "account" : "auth")}>{user ?? "Sign in"}</button>
      </header>

      <main>
        {error && <p className="notice" role="alert">{error}</p>}
        {path === "/challenge" ? <Challenge key={user ?? "guest"} user={user} onSignIn={() => setDialog("auth")} />
          : path === "/table" ? <Table meta={meta} />
          : path === "/accuracy" ? <Accuracy />
          : path === "/" ? meta && <Predict meta={meta} />
          : <section className="page"><h1>There's no page here</h1><p><a href="/" onClick={go}>Go to match predictions</a></p></section>}
      </main>

      <footer>
        {meta && <p>Premier League results up to {day(meta.through)}, from football-data.co.uk. For fun and learning, not betting advice.</p>}
        <p><a href="https://github.com/HitenAnand2207/Football-Prediction">Source code</a> <a href="/docs">API reference</a></p>
      </footer>

      {dialog === "auth" && <AuthDialog onClose={() => setDialog(null)} onUser={setUser} />}
      {dialog === "account" && user && <AccountDialog username={user} onClose={() => setDialog(null)} onUser={setUser} />}
    </>
  );
}
