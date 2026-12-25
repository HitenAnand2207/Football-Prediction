import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";

export const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Applies a state change as a view transition, so named elements glide to their new place. */
export function transition(update: () => void) {
  if (still() || !document.startViewTransition) return update();
  // A quick second click skips the first transition, which rejects `ready`. The update still lands.
  document.startViewTransition(() => flushSync(update)).ready.catch(() => {});
}

/** Moves a number to its new value instead of jumping. */
export function useTween(target: number) {
  const [value, setValue] = useState(target);
  const now = useRef(target);
  useEffect(() => {
    const from = now.current, start = performance.now(), length = still() ? 0 : 450;
    if (from === target) return;
    let frame = requestAnimationFrame(function step(time) {
      const t = length ? Math.min(1, Math.max(0, time - start) / length) : 1;
      now.current = t === 1 ? target : from + (target - from) * (1 - (1 - t) ** 3);
      setValue(now.current);
      if (t < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [target]);
  return value;
}
