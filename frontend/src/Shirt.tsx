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
