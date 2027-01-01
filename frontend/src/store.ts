import { useSyncExternalStore } from "react";
import { api, send, type Fixture, type LeagueCode, type Picked, type Result } from "./api";

/** What this browser remembers, and a copy in the account when someone is signed in. */
const SYNCED = /^(my-team|challenge-score|followed-)/;

export function read(key: string) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function write(key: string, value: string | null) {
  try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch { /* private browsing: kept until you leave */ }
}
function synced() {
  const values: Record<string, string> = {};
  try { for (const key of Object.keys(localStorage)) if (SYNCED.test(key)) values[key] = localStorage.getItem(key)!; } catch { /* nothing is saved */ }
  return values;
}
/** Saves a choice here, and in the account when there is one. */
export function keep(key: string, value: string) {
  if (read(key) === value) return;
  write(key, value);
  if (account.name) send("PUT", "/me/saved", { values: synced() }).catch(() => {}); // the next change sends everything again
}

// Who is here

type Account = { ready: boolean; accounts: boolean; name: string | null; guest: boolean };
let account: Account = { ready: !read("signed-in"), accounts: true, name: null, guest: read("guest") === "1" };
const listeners = new Set<() => void>();
function set(change: Partial<Account>) { account = { ...account, ...change }; listeners.forEach((tell) => tell()); }
export const useAccount = () => useSyncExternalStore((tell) => { listeners.add(tell); return () => listeners.delete(tell); }, () => account);

type Me = { accounts: boolean; name: string | null; saved: Record<string, string> };
export async function loadAccount() {
  try {
    const me = await api<Me>("/me");
    if (me.name) {
      const here = synced();
      Object.entries(me.saved).forEach(([key, value]) => write(key, value)); // the account wins over this browser
      if (Object.keys(here).some((key) => !(key in me.saved))) send("PUT", "/me/saved", { values: synced() }).catch(() => {});
    } else if (read("signed-in")) forget(); // the sign-in ran out
    write("signed-in", me.name ? "1" : null);
    set({ ready: true, accounts: me.accounts, name: me.name });
  } catch { set({ ready: true }); }
}

function forget() {
  Object.keys(synced()).forEach((key) => write(key, null));
  ["signed-in", "guest", "picks"].forEach((key) => write(key, null));
}

/** After signing in: moves a guest's picks across, except for matches that have started, which can't be checked. */
export async function arrive() {
  const picks = guestPicks().filter((p) => Date.parse(p.kickoff) > Date.now());
  for (const p of picks) await send("PUT", "/pick", { home: p.home, away: p.away, score: p.pick }).catch(() => {});
  write("picks", null);
  write("guest", null);
  set({ guest: false });
  await loadAccount();
}
export async function leave() {
  await send("DELETE", "/session");
  forget();
  set({ name: null, guest: false });
}
/** The account is gone, so nothing of it should stay here either. */
export function gone() { forget(); set({ name: null, guest: false }); }
export function playAsGuest() { write("guest", "1"); set({ guest: true }); }

// A guest's score picks

function guestPicks(): Picked[] {
  try { const picks = JSON.parse(read("picks") ?? "[]"); return Array.isArray(picks) ? picks : []; } catch { return []; }
}
const side = ([h, a]: [number, number]) => Math.sign(h - a);
const points = (pick: [number, number], score: [number, number]) => (pick.join() === score.join() ? 3 : side(pick) === side(score) ? 1 : 0);

export async function loadPicks(): Promise<Picked[]> {
  if (account.name) return api<Picked[]>("/picks");
  let picks = guestPicks();
  const waiting = new Set(picks.filter((p) => p.points === null && Date.parse(p.kickoff) < Date.now()).map((p) => p.league));
  for (const league of waiting) {
    const results = await api<Result[]>(`/results?league=${league}`);
    picks = picks.map((p) => {
      const r = p.points === null && p.league === league && results.find((r) => r.season === p.season && r.home === p.home && r.away === p.away);
      return r ? { ...p, score: r.score, points: points(p.pick, r.score), model_points: points(p.model, r.score) } : p;
    });
  }
  write("picks", JSON.stringify(picks));
  return picks.sort((a, b) => b.kickoff.localeCompare(a.kickoff));
}

export async function savePick(f: Fixture, league: LeagueCode, pick: [number, number]) {
  if (account.name) return send("PUT", "/pick", { home: f.home, away: f.away, score: pick });
  const start = new Date(f.kickoff);
  if (start.getTime() <= Date.now()) throw new Error("It's too late to pick a score for that match.");
  const season = start.getUTCMonth() >= 6 ? start.getUTCFullYear() : start.getUTCFullYear() - 1;
  const mine: Picked = { league, season, home: f.home, away: f.away, kickoff: f.kickoff, pick, model: f.top_score, score: null, points: null, model_points: null };
  write("picks", JSON.stringify([...guestPicks().filter((p) => !(p.season === season && p.home === f.home && p.away === f.away)), mine]));
}
