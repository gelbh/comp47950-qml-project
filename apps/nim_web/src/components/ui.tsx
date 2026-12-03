import { type KeyboardEvent, type ReactNode, useId, useRef, useState } from "react";
import { Markdown } from "./Markdown";

export function Metric({ label, value, tone }: { label: string; value: ReactNode; tone?: "good" | "bad" | "muted" }) {
  return (
    <div className={`metric ${tone ?? ""}`}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
    </div>
  );
}

export function Metrics({ children }: { children: ReactNode }) {
  return <div className="metrics">{children}</div>;
}

export function Card({ title, children, className }: { title?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className ?? ""}`}>
      {title && <h3 className="card-title">{title}</h3>}
      {children}
    </section>
  );
}

export function Caption({ children }: { children: string }) {
  return <Markdown className="caption">{children}</Markdown>;
}

export function Callout({ tone = "info", children }: { tone?: "info" | "success" | "warning"; children: ReactNode }) {
  return <div className={`callout ${tone}`}>{children}</div>;
}

export function PageHeader({ title, blurb }: { title: string; blurb?: string }) {
  return (
    <header className="page-header">
      <h1>{title}</h1>
      {blurb ? <Markdown className="lede">{blurb}</Markdown> : null}
    </header>
  );
}

type Cell = string | number | boolean | null | undefined;

const fmt = (v: unknown): string => {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "True" : "False";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Math.round(v * 1000) / 1000);
  return String(v);
};

export function DataTable({
  columns,
  rows,
  maxHeight,
  highlightLast,
}: {
  columns: string[];
  rows: (Cell[] | Record<string, unknown>)[];
  maxHeight?: number;
  highlightLast?: boolean;
}) {
  return (
    <div className="table-wrap" style={maxHeight ? { maxHeight } : undefined}>
      <table className={`data-table ${highlightLast ? "highlight-last" : ""}`}>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {columns.map((c, j) => {
                const v = Array.isArray(r) ? r[j] : (r as Record<string, unknown>)[c];
                return (
                  <td key={c} className={typeof v === "number" ? "num" : undefined}>
                    {fmt(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Next index for arrow/Home/End keys in a roving-tabindex group (wraps), or undefined for other keys. */
function rovingIndex(key: string, current: number, count: number): number | undefined {
  if (key === "ArrowRight" || key === "ArrowDown") return (current + 1) % count;
  if (key === "ArrowLeft" || key === "ArrowUp") return (current - 1 + count) % count;
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return undefined;
}

export function Tabs({ tabs, initial }: { tabs: { label: string; render: () => ReactNode }[]; initial?: string }) {
  const id = useId();
  const [active, setActive] = useState(initial ?? tabs[0]?.label);
  const current = tabs.find((t) => t.label === active) ?? tabs[0];
  const currentIndex = tabs.indexOf(current);
  const listRef = useRef<HTMLDivElement>(null);
  const tabId = (i: number) => `${id}-tab-${i}`;
  const panelId = `${id}-panel`;
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const next = rovingIndex(e.key, currentIndex, tabs.length);
    if (next === undefined) return;
    e.preventDefault();
    setActive(tabs[next].label);
    listRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
  };
  return (
    <div className="tabs">
      <div className="tab-list" role="tablist" ref={listRef} onKeyDown={onKeyDown}>
        {tabs.map((t, i) => (
          <button
            key={t.label}
            role="tab"
            type="button"
            id={tabId(i)}
            aria-selected={t === current}
            aria-controls={panelId}
            tabIndex={t === current ? 0 : -1}
            className={t === current ? "active" : ""}
            onClick={() => setActive(t.label)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="tab-panel" role="tabpanel" id={panelId} aria-labelledby={tabId(currentIndex)}>
        {current.render()}
      </div>
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
  format,
}: {
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  label: string;
  format?: (v: T) => string;
}) {
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      <div
        className="segmented"
        role="radiogroup"
        aria-label={label}
        onKeyDown={(e) => {
          const next = rovingIndex(e.key, Math.max(0, options.indexOf(value)), options.length);
          if (next === undefined) return;
          e.preventDefault();
          onChange(options[next]);
          e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="radio"]')[next]?.focus();
        }}
      >
        {options.map((o) => (
          <button
            key={o}
            type="button"
            role="radio"
            aria-checked={o === value}
            tabIndex={o === value ? 0 : -1}
            className={o === value ? "active" : ""}
            onClick={() => onChange(o)}
          >
            {format ? format(o) : o}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Select<T extends string | number>({
  value,
  options,
  onChange,
  label,
  format,
  help,
}: {
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  label: string;
  format?: (v: T) => string;
  help?: string;
}) {
  return (
    <label className="field" title={help}>
      <span className="field-label">{label}</span>
      <select
        value={String(value)}
        onChange={(e) => {
          const raw = e.target.value;
          onChange((typeof options[0] === "number" ? Number(raw) : raw) as T);
        }}
      >
        {options.map((o) => (
          <option key={String(o)} value={String(o)}>
            {format ? format(o) : String(o)}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Slider({
  value,
  min,
  max,
  step = 1,
  onChange,
  label,
  format,
  help,
}: {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  label: string;
  format?: (v: number) => string;
  help?: string;
}) {
  return (
    <label className="field slider" title={help}>
      <span className="field-label">
        {label} <output>{format ? format(value) : value}</output>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Stepper({
  value,
  min,
  max,
  onChange,
  label,
  help,
}: {
  value: number;
  min: number;
  max: number;
  onChange: (v: number) => void;
  label: string;
  help?: string;
}) {
  const clamp = (v: number) => Math.max(min, Math.min(max, v));
  return (
    <div className="field stepper" title={help}>
      <span className="field-label">{label}</span>
      <div className="stepper-box">
        <button type="button" aria-label={`Decrease ${label}`} onClick={() => onChange(clamp(value - 1))} disabled={value <= min}>
          −
        </button>
        <input
          type="number"
          inputMode="numeric"
          aria-label={label}
          value={value}
          min={min}
          max={max}
          onChange={(e) => {
            const n = Number(e.target.value);
            if (Number.isFinite(n)) onChange(clamp(Math.round(n)));
          }}
        />
        <button type="button" aria-label={`Increase ${label}`} onClick={() => onChange(clamp(value + 1))} disabled={value >= max}>
          +
        </button>
      </div>
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  help,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  help?: string;
}) {
  return (
    <label className="toggle" title={help}>
      <input type="checkbox" role="switch" aria-checked={checked} checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-track" aria-hidden="true" />
      <span>{label}</span>
    </label>
  );
}

export function Expander({ title, children, defaultOpen }: { title: ReactNode; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className="expander" open={defaultOpen}>
      <summary>{title}</summary>
      <div className="expander-body">{children}</div>
    </details>
  );
}

export const Loading = () => (
  <div className="loading" aria-busy="true">
    Loading…
  </div>
);
