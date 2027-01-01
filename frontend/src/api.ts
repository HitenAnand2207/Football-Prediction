import { useEffect, useState } from "react";

export const LEAGUES = { pl: "Premier League", laliga: "La Liga", seriea: "Serie A", bundesliga: "Bundesliga", ligue1: "Ligue 1" };
export type LeagueCode = keyof typeof LEAGUES;
export function leagueInUrl(): LeagueCode {
  const code = new URLSearchParams(location.search).get("league") ?? "";
  return Object.hasOwn(LEAGUES, code) ? code as LeagueCode : "pl";
}
export const inLeague = (path: string, league: LeagueCode = "pl") => (league === "pl" ? path : `${path}${path.includes("?") ? "&" : "?"}league=${league}`);
export type Triple = [number, number, number];
export type FormItem = { result: "W" | "D" | "L"; opponent: string; venue: "home" | "away"; score: string; date: string };
export type Meta = { teams: string[]; season: string; through: string; matches: number; players_updated: string; name: string; has_chances: boolean };
export type Fixture = { id: number; kickoff: string; home: string; away: string; probabilities: Triple; top_score: [number, number] };
export type LeagueFixture = Fixture & { league: LeagueCode };
export type HomeData = {
  leagues: { code: LeagueCode; name: string; leader: string; accuracy: number; market: number | null; tested: number; favourites: { team: string; title: number }[] }[];
  next: LeagueFixture[]; surest: LeagueFixture[];
};
export type Season = {
  relegated: number;
  rows: { team: string; position: number; points: number; title: number; top_four: number; relegated: number; finishes: number[] }[];
  check: { tables: number; forecasts: number; log_loss: number; stays_log_loss: number; calibration: Bin[] };
};
export type Result = { season: number; home: string; away: string; score: [number, number] };
export type Picked = {
  league: LeagueCode; season: number; home: string; away: string; kickoff: string; pick: [number, number]; model: [number, number];
  score: [number, number] | null; points: number | null; model_points: number | null;
};
export type Ranked = { name: string; points: number; played: number; exact: number; model_points: number };
export type Scorer = { name: string; goals: number; own: boolean };
export type Match = {
  id: number; kickoff: string; home: string; away: string; state: "live" | "finished";
  minute: number; score: [number, number]; scorers: [Scorer[], Scorer[]];
};
export type LineupPlayer = {
  id: number; name: string; line: 1 | 2 | 3 | 4; started: boolean; off: boolean; minutes: number;
  goals: number; assists: number; own_goals: number; yellows: number; reds: number;
};
export type TeamMatches = { played: Match[]; next: Fixture[] };
export type Metric = "score" | "assist" | "booked";
export type Player = {
  id: number; name: string; position: string; line: 1 | 2 | 3 | 4; likely_starter: boolean; expected_minutes: number;
  available: number; fitness: string; form: "rising" | "falling" | "steady" | "unknown"; recent_goals: number; recent_assists: number;
  chances: Record<Metric, number>; reasons: Record<Metric, string>;
};
export type PlayerRow = {
  id: number; name: string; team: string; position: string; goals: number; assists: number; yellows: number; reds: number;
  appearances: number | null; minutes: number | null; available: number; fitness: string; fitness_updated: string | null;
  next: { kickoff: string; home: string; away: string } | null; chances: Record<Metric, number> | null;
};
export type PlayerMatch = {
  kickoff: string; opponent: string; at_home: boolean; score: [number, number]; minutes: number;
  goals: number; assists: number; yellows: number; reds: number; xg: number;
};
export type Squad = { players: Player[]; missing: { name: string; fitness: string }[] };
export type Headline = { title: string; link: string; source: string; published: string };
export type Prediction = {
  home: string;
  away: string;
  probabilities: Triple;
  expected_goals: [number, number];
  grid: number[][];
  top_scores: { home: number; away: number; probability: number }[];
  both_score: number;
  goals_over: number[];
  clean_sheet: [number, number];
  win_by_two: [number, number];
  first_goal: [number, number];
  form: { home: FormItem[]; away: FormItem[] };
  meetings: { date: string; home: string; away: string; hg: number; ag: number }[];
  squads: { home: Squad; away: Squad };
};
export type TableRow = {
  position: number; team: string; played: number; won: number; drawn: number; lost: number;
  gf: number; ga: number; points: number; attack: number; defence: number; form: ("W" | "D" | "L")[];
};
export type Bin = { predicted: number; observed: number; count: number };
export type Evaluation = {
  matches: number; from: string; to: string; tuned_on: number;
  rows: { name: string; kind: "model" | "market" | "legacy" | "baseline"; accuracy: number; log_loss: number; rps: number }[];
  calibration: Bin[];
  players?: {
    from_week: number; to_week: number;
    kinds: Record<Metric, { forecasts: number; log_loss: number; baseline_log_loss: number; calibration: Bin[] }>;
  };
};
export type LockedMatch = {
  id: number; league?: LeagueCode; kickoff: string; home: string; away: string; probabilities: Triple; lock: string;
  proof: "proven" | "pending" | "late"; score: [number, number] | null; correct: boolean | null;
};
export type PublicRecord = {
  intact: boolean;
  summary: { played: number; correct: number; expected: number; log_loss: number | null };
  missed: { id: number; kickoff: string; home: string; away: string }[];
  matches: LockedMatch[];
  locks: { name: string; locked_at: string; sha256: string; block: { height: number; hash: string; time: string } | null }[];
};
export type Tally = { played: number; correct: number; model_correct: number };
export type ChallengeMatch = { id: string; date: string; home: string; away: string; form: { home: FormItem[]; away: FormItem[] } };
export type Reveal = {
  score: [number, number]; result: number; pick: number; correct: boolean;
  model_pick: number; model_correct: boolean; model_probabilities: Triple;
};

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail : "The server couldn't answer. Try again in a minute.");
  return data as T;
}

export const send = <T = null>(method: "POST" | "PUT" | "DELETE", path: string, body?: unknown) =>
  api<T>(path, { method, ...(body !== undefined && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });

/** Loads once per path and keeps showing the previous data while the next loads. `every` reloads it, in seconds, while the page is visible. */
export function useApi<T>(path: string | null, every?: number) {
  const [state, setState] = useState<{ data?: T; error?: string }>({});
  useEffect(() => {
    if (!path) return;
    let current = true;
    api<T>(path).then(
      (data) => current && setState({ data }),
      (error: Error) => current && setState({ error: error.message }),
    );
    const again = () => { // a failed reload keeps what is already showing
      if (!document.hidden) api<T>(path).then((data) => current && setState({ data }), () => {});
    };
    const timer = every && setInterval(again, every * 1000);
    if (every) document.addEventListener("visibilitychange", again);
    return () => { current = false; clearInterval(timer); document.removeEventListener("visibilitychange", again); };
  }, [path, every]);
  return state;
}

export const percent = (p: number, digits = 0) => `${(p * 100).toFixed(digits)}%`;
export const day = (iso: string) =>
  new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
export const kickoff = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
export const matchPath = (home: string, away: string, league?: LeagueCode) => inLeague(`/predict?home=${encodeURIComponent(home)}&away=${encodeURIComponent(away)}`, league);
/** Decimal odds at which a bet would break even if the chance is right. */
export const fairOdds = (p: number) => { const o = 1 / p; return o >= 20 ? Math.round(o).toString() : o.toFixed(2); };
