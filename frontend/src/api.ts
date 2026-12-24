import { useEffect, useState } from "react";

export type Triple = [number, number, number];
export type FormItem = { result: "W" | "D" | "L"; opponent: string; venue: "home" | "away"; score: string; date: string };
export type Meta = { teams: string[]; season: string; through: string; matches: number };
export type Prediction = {
  home: string;
  away: string;
  probabilities: Triple;
  expected_goals: [number, number];
  grid: number[][];
  top_scores: { home: number; away: number; probability: number }[];
  over_2_5: number;
  both_score: number;
  form: { home: FormItem[]; away: FormItem[] };
  meetings: { date: string; home: string; away: string; hg: number; ag: number }[];
};
export type TableRow = {
  position: number; team: string; played: number; won: number; drawn: number; lost: number;
  gf: number; ga: number; points: number; attack: number; defence: number; form: ("W" | "D" | "L")[];
};
export type Evaluation = {
  matches: number; from: string; to: string; tuned_on: number;
  rows: { name: string; kind: "model" | "market" | "legacy" | "baseline"; accuracy: number; log_loss: number; rps: number }[];
  calibration: { predicted: number; observed: number; count: number }[];
};
export type Tally = { played: number; correct: number; model_correct: number };
export type ChallengeMatch = { id: string; date: string; home: string; away: string; form: { home: FormItem[]; away: FormItem[] } };
export type Reveal = {
  score: [number, number]; result: number; pick: number; correct: boolean;
  model_pick: number; model_correct: boolean; model_probabilities: Triple; record: Tally | null;
};
export type Leaderboard = { min_picks: number; rows: (Tally & { username: string })[] };

export async function api<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, body === undefined ? undefined : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  if (response.status === 204) return undefined as T;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "That didn't work. Check what you entered and try again.");
  }
  return data as T;
}

/** Loads once per path and keeps showing the previous data while the next loads. */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ data?: T; error?: string }>({});
  useEffect(() => {
    if (!path) return;
    let current = true;
    api<T>(path).then(
      (data) => current && setState({ data }),
      (error: Error) => current && setState({ error: error.message }),
    );
    return () => { current = false; };
  }, [path]);
  return state;
}

export const percent = (p: number, digits = 0) => `${(p * 100).toFixed(digits)}%`;
export const day = (iso: string) =>
  new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
