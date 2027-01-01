import { useId } from "react";

type Kit = { body: string; trim: string; stripes?: boolean; sleeves?: boolean };
const RED = "#d8142c", WHITE = "#f4f6f4", BLACK = "#16181a", BLUE = "#1450c8", SKY = "#7fc4ee";

// Simplified home colours, drawn here so no club artwork is used.
const KITS: Record<string, Kit> = {
  Arsenal: { body: RED, trim: WHITE, sleeves: true },
  "Aston Villa": { body: "#7d1238", trim: "#9cc7ea", sleeves: true },
  Bournemouth: { body: RED, trim: BLACK, stripes: true },
  Brentford: { body: RED, trim: WHITE, stripes: true },
  Brighton: { body: "#1261c9", trim: WHITE, stripes: true },
  Chelsea: { body: "#123fae", trim: WHITE },
  Coventry: { body: SKY, trim: "#17375e" },
  "Crystal Palace": { body: "#1b458f", trim: "#c4122e", stripes: true },
  Everton: { body: "#1440a0", trim: WHITE },
  Fulham: { body: WHITE, trim: BLACK },
  Hull: { body: "#f5971d", trim: BLACK, stripes: true },
  Ipswich: { body: BLUE, trim: WHITE, sleeves: true },
  Leeds: { body: WHITE, trim: "#1d428a" },
  Liverpool: { body: "#b80f24", trim: WHITE },
  "Man City": { body: SKY, trim: WHITE },
  "Man United": { body: RED, trim: BLACK },
  Newcastle: { body: BLACK, trim: WHITE, stripes: true },
  "Nott'm Forest": { body: "#c8102e", trim: WHITE },
  Sunderland: { body: WHITE, trim: RED, stripes: true },
  Tottenham: { body: WHITE, trim: "#132257" },
  Alaves: { body: "#1457b5", trim: WHITE, stripes: true },
  "Athletic Bilbao": { body: RED, trim: WHITE, stripes: true },
  "Atletico Madrid": { body: "#cb2a35", trim: WHITE, stripes: true },
  Barcelona: { body: "#1b3f91", trim: "#a5183f", stripes: true },
  "Celta Vigo": { body: "#8fc3e8", trim: WHITE },
  Deportivo: { body: "#1a5fc0", trim: WHITE, stripes: true },
  Elche: { body: WHITE, trim: "#0b7a3c" },
  Espanyol: { body: "#1a78c8", trim: WHITE, stripes: true },
  Getafe: { body: "#1550a8", trim: WHITE },
  Levante: { body: "#1f4b9c", trim: "#b01f3c", stripes: true },
  Malaga: { body: "#5fb0e5", trim: WHITE, stripes: true },
  Osasuna: { body: "#c4162c", trim: "#14213d" },
  "Racing Santander": { body: WHITE, trim: "#0c7a45" },
  "Rayo Vallecano": { body: WHITE, trim: RED },
  "Real Betis": { body: "#0f9150", trim: WHITE, stripes: true },
  "Real Madrid": { body: WHITE, trim: "#c9a54a" },
  "Real Sociedad": { body: "#1559b7", trim: WHITE, stripes: true },
  Sevilla: { body: WHITE, trim: "#d01c2e" },
  Valencia: { body: WHITE, trim: BLACK },
  Villarreal: { body: "#f7dc3a", trim: "#1b4f9c" },
  Atalanta: { body: "#1c5fb0", trim: BLACK, stripes: true },
  Bologna: { body: "#1f2f5c", trim: "#b3202f", stripes: true },
  Cagliari: { body: "#a8152b", trim: "#16305c", sleeves: true },
  Como: { body: "#1b4fa3", trim: WHITE },
  Fiorentina: { body: "#56308c", trim: WHITE },
  Frosinone: { body: "#f5d327", trim: "#1b4fa0" },
  Genoa: { body: "#b0182d", trim: "#14264a", sleeves: true },
  Inter: { body: "#1457b5", trim: BLACK, stripes: true },
  Juventus: { body: WHITE, trim: BLACK, stripes: true },
  Lazio: { body: "#8ecbf0", trim: WHITE },
  Lecce: { body: "#f4d21f", trim: "#c81a2c", stripes: true },
  "AC Milan": { body: "#d3122a", trim: BLACK, stripes: true },
  Monza: { body: "#d5122c", trim: WHITE },
  Napoli: { body: "#1ea0dc", trim: WHITE },
  Parma: { body: WHITE, trim: BLACK },
  Roma: { body: "#8f1630", trim: "#f2b229" },
  Sassuolo: { body: "#12a04c", trim: BLACK, stripes: true },
  Torino: { body: "#7a1e2c", trim: WHITE },
  Udinese: { body: WHITE, trim: BLACK, sleeves: true },
  Venezia: { body: BLACK, trim: "#ef7d22" },
  Augsburg: { body: WHITE, trim: "#b9202f" },
  "Bayern Munich": { body: "#dc0b2e", trim: WHITE },
  Cologne: { body: WHITE, trim: "#e01526" },
  Dortmund: { body: "#fde100", trim: BLACK },
  "Eintracht Frankfurt": { body: BLACK, trim: "#e0152a" },
  Elversberg: { body: WHITE, trim: BLACK, sleeves: true },
  Freiburg: { body: "#d8142c", trim: BLACK },
  Gladbach: { body: WHITE, trim: "#12804a" },
  Hamburg: { body: WHITE, trim: "#0d4fa0" },
  Hoffenheim: { body: "#1660b5", trim: WHITE },
  Leverkusen: { body: "#e01a22", trim: BLACK, sleeves: true },
  Mainz: { body: "#d01530", trim: WHITE },
  Paderborn: { body: "#1454a8", trim: BLACK },
  "RB Leipzig": { body: WHITE, trim: "#dd0b40" },
  "Schalke 04": { body: "#1450a5", trim: WHITE },
  Stuttgart: { body: WHITE, trim: "#e01527" },
  "Union Berlin": { body: "#dc1420", trim: WHITE },
  "Werder Bremen": { body: "#12905a", trim: WHITE },
  Angers: { body: WHITE, trim: BLACK, stripes: true },
  Auxerre: { body: WHITE, trim: "#1a5cae" },
  Brest: { body: "#dd1a2b", trim: WHITE },
  "Le Havre": { body: "#8dc4ea", trim: "#16305c", sleeves: true },
  "Le Mans": { body: "#cf1c2a", trim: "#f0c322" },
  Lens: { body: "#f2c81e", trim: "#d9202c", stripes: true },
  Lille: { body: "#d51a30", trim: "#1b2b55" },
  Lorient: { body: "#f07a1e", trim: BLACK },
  Lyon: { body: WHITE, trim: "#1a3f95" },
  Marseille: { body: WHITE, trim: "#2fa9e0" },
  Monaco: { body: "#dd1a2c", trim: WHITE, sleeves: true },
  Nice: { body: "#d2142a", trim: BLACK, stripes: true },
  PSG: { body: "#122a5c", trim: "#d9152c" },
  "Paris FC": { body: "#14285a", trim: "#58a8e0" },
  Rennes: { body: "#d5142a", trim: BLACK, sleeves: true },
  Strasbourg: { body: "#1e7fd0", trim: WHITE },
  Toulouse: { body: "#5a3593", trim: WHITE },
  Troyes: { body: "#1b57b0", trim: WHITE },
};

const OUTLINE = "M13 3 4 8 1 17l7 2 1-4v19h22V15l1 4 7-2-3-9-9-5c-2 4-12 4-14 0Z";

/** `glides` lets the shirt travel across the page when its team changes side. Use it once per team on a page. */
export function Shirt({ team, glides }: { team: string; glides?: boolean }) {
  const clip = useId();
  const kit = KITS[team] ?? { body: "#6d7f75", trim: WHITE };
  return (
    <svg className="shirt" viewBox="0 0 40 37" aria-hidden="true"
      style={glides ? { viewTransitionName: `shirt-${team.replace(/\W/g, "")}` } : undefined}>
      <clipPath id={clip}><path d={OUTLINE} /></clipPath>
      <g clipPath={`url(#${clip})`}>
        <path fill={kit.body} d="M0 0h40v37H0z" />
        {kit.stripes && [11.5, 18, 24.5].map((x) => <path key={x} fill={kit.trim} d={`M${x} 0h3.5v37h-3.5z`} />)}
        {kit.sleeves && <path fill={kit.trim} d="M0 0h9v37H0zM31 0h9v37h-9z" />}
        <path fill="none" stroke={kit.stripes ? kit.body : kit.trim} strokeWidth="3" d="M13 3c2 4 12 4 14 0" />
        <path fill="#0000001c" d="M27 15c1 8 0 16-2 22h6V15z" />
      </g>
      <path d={OUTLINE} fill="none" stroke="#ffffff80" strokeLinejoin="round" />
    </svg>
  );
}
