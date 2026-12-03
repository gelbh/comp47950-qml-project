import { useState } from "react";
import type { NimMove, NimState } from "../lib/nim";

export const HEAP_COLORS = ["#264653", "#2a9d8f", "#e9c46a"];

/**
 * Heaps as rows of stones. Interactive boards take a stone plus everything to its
 * right (same rule as the Streamlit board); `lastTaken` outlines stones just removed.
 */
export function Board({
  state,
  maxHeap = 7,
  onMove,
  lastTaken,
}: {
  state: NimState;
  maxHeap?: number;
  onMove?: (move: NimMove) => void;
  lastTaken?: { heap: number; from: number; to: number } | null;
}) {
  const [hover, setHover] = useState<{ heap: number; idx: number } | null>(null);
  const width = Math.max(maxHeap, ...state);
  return (
    <div className={`board ${onMove ? "interactive" : ""}`} onMouseLeave={() => setHover(null)}>
      {onMove && <p className="board-hint">Click a stone to take it plus everything to its right in the same heap.</p>}
      {state.map((h, i) => (
        <div className="heap-row" key={i} style={{ ["--heap" as string]: HEAP_COLORS[i % HEAP_COLORS.length] }}>
          <span className="heap-name">heap {i + 1}</span>
          <div className="stones" style={{ gridTemplateColumns: `repeat(${width}, 1fr)` }}>
            {Array.from({ length: width }, (_, j) => {
              const filled = j < h;
              const taken = !filled && lastTaken?.heap === i && j >= lastTaken.from && j < lastTaken.to;
              const marked = filled && hover?.heap === i && j >= hover.idx;
              const cls = `stone ${filled ? "filled" : "empty"} ${marked ? "marked" : ""} ${taken ? "taken" : ""}`;
              if (filled && onMove) {
                const amount = h - j;
                return (
                  <button
                    key={j}
                    type="button"
                    className={cls}
                    aria-label={`Take ${amount} from heap ${i + 1}`}
                    title={`Take ${amount} from heap ${i + 1}`}
                    onMouseEnter={() => setHover({ heap: i, idx: j })}
                    onFocus={() => setHover({ heap: i, idx: j })}
                    onBlur={() => setHover(null)}
                    onClick={() => {
                      setHover(null);
                      onMove([i, amount]);
                    }}
                  />
                );
              }
              return <span key={j} className={cls} aria-hidden="true" />;
            })}
          </div>
          <span className="heap-count">{h} left</span>
        </div>
      ))}
    </div>
  );
}

/** Board editor for Learn pages: + adds a stone, − removes the top stone. */
export function BoardEditor({ state, max = 7, onChange }: { state: NimState; max?: number; onChange: (s: number[]) => void }) {
  const set = (i: number, delta: number) => {
    const next = [...state];
    next[i] = Math.max(0, Math.min(max, next[i] + delta));
    onChange(next);
  };
  return (
    <div className="board editor">
      {state.map((h, i) => (
        <div className="heap-row" key={i} style={{ ["--heap" as string]: HEAP_COLORS[i % HEAP_COLORS.length] }}>
          <span className="heap-name">heap {i + 1}</span>
          <div className="stones" style={{ gridTemplateColumns: `repeat(${max}, 1fr)` }}>
            {Array.from({ length: max }, (_, j) => (
              <span key={j} className={`stone ${j < h ? "filled" : "empty"}`} aria-hidden="true" />
            ))}
          </div>
          <span className="heap-edit">
            <button type="button" aria-label={`Remove a stone from heap ${i + 1}`} disabled={h <= 0} onClick={() => set(i, -1)}>
              −
            </button>
            <output aria-live="polite">{h}</output>
            <button type="button" aria-label={`Add a stone to heap ${i + 1}`} disabled={h >= max} onClick={() => set(i, 1)}>
              +
            </button>
          </span>
        </div>
      ))}
    </div>
  );
}
