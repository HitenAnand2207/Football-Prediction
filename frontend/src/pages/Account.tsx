import { useState, type FormEvent, type MouseEvent } from "react";
import { send } from "../api";
import { transition } from "../motion";
import { arrive, gone, leave, playAsGuest, useAccount } from "../store";
import { CONTACT } from "./Legal";

type Go = (event: MouseEvent<HTMLAnchorElement>) => void;
type Mode = "in" | "join" | "reset";
const TITLES: Record<Mode, string> = { in: "Sign in", join: "Make an account", reset: "Reset your password" };
const DOING: Record<Mode, string> = { in: "Signing in", join: "Making it", reset: "Resetting" };

function Recovery({ code, onDone }: { code: string; onDone: () => void }) {
  const [said, setSaid] = useState("");
  const copy = () => navigator.clipboard.writeText(code).then(() => setSaid("Copied."), () => setSaid("Couldn't copy it. Write it down instead."));
  return (
    <section className="page">
      <h1>Keep this code safe</h1>
      <p className="lede">It's the only way back in if you forget your password, because we don't have your email. We can't show it again.</p>
      <p className="recovery"><code>{code}</code></p>
      <p><button className="link" onClick={copy}>Copy the code</button> <span role="status">{said}</span></p>
      <button className="primary" onClick={onDone}>I've saved it</button>
    </section>
  );
}

function Forms({ onCode }: { onCode: (code: string) => void }) {
  const [mode, setMode] = useState<Mode>("in");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const change = (next: Mode) => transition(() => { setMode(next); setError(""); });

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { name, password, recovery } = Object.fromEntries(new FormData(event.currentTarget)) as Record<string, string>;
    setBusy(true);
    setError("");
    try {
      const body = { name: name.trim(), password };
      if (mode === "in") await send("POST", "/session", body);
      else onCode((await send<{ recovery: string }>("POST", mode === "join" ? "/account" : "/account/reset", mode === "join" ? body : { ...body, recovery }))!.recovery);
      await arrive();
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  return (
    <div className="slip">
      <h2>{TITLES[mode]}</h2>
      <form key={mode} className="form" onSubmit={submit}>
        <label>Name<input name="name" required maxLength={20} autoComplete="username" autoCapitalize="none" spellCheck={false} /></label>
        {mode === "join" && <p className="muted">3 to 20 letters, numbers or underscores. Everyone can see it on the leaderboard, so don't use your real name.</p>}
        {mode === "reset" && <label>Recovery code<input name="recovery" required maxLength={40} autoComplete="off" autoCapitalize="none" spellCheck={false} /></label>}
        <label>{mode === "reset" ? "New password" : "Password"}<input name="password" type="password" required minLength={mode === "in" ? undefined : 10} maxLength={128} autoComplete={mode === "in" ? "current-password" : "new-password"} /></label>
        {mode !== "in" && <p className="muted">At least 10 characters.</p>}
        {mode === "join" && <label className="tick"><input type="checkbox" required />I'm 18 or over, and I accept the <a href="/terms">terms</a> and <a href="/privacy">privacy page</a>.</label>}
        {error && <p className="notice" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>{busy ? DOING[mode] : TITLES[mode]}</button>
      </form>
      <p className="choices">
        {mode !== "in" && <button className="link" onClick={() => change("in")}>Sign in instead</button>}
        {mode !== "join" && <button className="link" onClick={() => change("join")}>Make an account</button>}
        {mode === "in" && <button className="link" onClick={() => change("reset")}>I forgot my password</button>}
      </p>
    </div>
  );
}

function Delete() {
  const [error, setError] = useState("");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try { await send("POST", "/account/delete", { password: new FormData(event.currentTarget).get("password") }); gone(); }
    catch (e) { setError((e as Error).message); }
  }
  return (
    <details>
      <summary>Delete my account</summary>
      <form className="form" onSubmit={submit}>
        <p>This deletes your name, picks, points and saved choices for good. It can't be undone.</p>
        <label>Your password<input name="password" type="password" required maxLength={128} autoComplete="current-password" /></label>
        {error && <p className="notice" role="alert">{error}</p>}
        <button className="primary">Delete it for good</button>
      </form>
    </details>
  );
}

export function Account({ go }: { go: Go }) {
  const { accounts, name, guest } = useAccount();
  const [code, setCode] = useState("");
  const [error, setError] = useState("");
  if (code) return <Recovery code={code} onDone={() => transition(() => setCode(""))} />;
  if (name) return (
    <section className="page">
      <h1>Hello, {name}</h1>
      <p className="lede">Your team, players, challenge score and picks are saved to your account. Sign in on another device and they'll be there.</p>
      <p><a href="/play" onClick={go}>Pick some scores</a></p>
      <p><button className="primary" onClick={() => leave().catch((e: Error) => setError(e.message))}>Sign out</button></p>
      {error && <p className="notice" role="alert">{error}</p>}
      <p className="muted">Signing out also clears these choices from this browser.</p>
      <h2 className="section-heading">Your data</h2>
      <Delete />
      <p className="muted">Anything else? Use the <a href={CONTACT}>owner's GitHub profile</a>.</p>
    </section>
  );
  return (
    <section className="page">
      <h1>Come on in</h1>
      <p className="lede">You don't need an account to use this site. Make one to join the leaderboard and keep your choices on every device.</p>
      <div className="columns">
        {accounts ? <Forms onCode={setCode} /> : <div className="slip"><h2>Accounts are coming soon</h2><p>They aren't switched on yet. Play as a guest for now. Your upcoming picks will move to your account when you make one.</p></div>}
        <div>
          <h2>{guest ? "You're a guest" : "Carry on as a guest"}</h2>
          <ul className="points">
            <li>Pick scores and play against the model.</li>
            <li>Everything stays in this browser. Nothing is sent to us.</li>
            <li>You won't be on the leaderboard.</li>
            <li>If you make an account later, your picks for matches still to come move with you.</li>
          </ul>
          <p><a className="primary as-button" href="/play" onClick={(e) => { playAsGuest(); go(e); }}>{guest ? "Keep playing" : "Play as a guest"}</a></p>
        </div>
      </div>
    </section>
  );
}
