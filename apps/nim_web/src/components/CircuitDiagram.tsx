import { useEffect, useMemo, useRef, useState } from "react";
import type { Angle, Circuit, Gate } from "../lib/circuit";

/** SVG circuit drawing (replaces Qiskit's matplotlib drawer). Columns follow ASAP layering; long circuits fold. */

const WIRE_GAP = 46;
const COL_W = 54;
const BARRIER_W = 18;
const BOX = 38;
const LEFT = 52;
const TOP = 22;

const GATE_FILL: Record<string, string> = {
  rx: "#6d4fa3",
  ry: "#1f7a6f",
  rz: "#3c5a99",
  x: "#1b4f72",
  init: "#5f6b73",
  measure: "#2f3a40",
};

const ANGLE_COLOR = { feature: "#f4a261", param: "#9be3d6", const: "#ffffff" } as const;

export function angleText(a: Angle): string {
  if (a.kind === "feature") return `x[${a.index}]`;
  if (a.kind === "param") return `w[${a.index}]`;
  if (a.label) return a.label;
  const v = a.value;
  const frac = v / Math.PI;
  for (const d of [1, 2, 3, 4, 6, 7, 8]) {
    const n = Math.round(frac * d);
    if (n !== 0 && Math.abs(frac * d - n) < 1e-9) {
      const num = n === 1 ? "π" : n === -1 ? "-π" : `${n}π`;
      return d === 1 ? num : `${num}/${d}`;
    }
  }
  return v === 0 ? "0" : v.toFixed(3);
}

interface Placed {
  gate: Gate;
  col: number;
}

function layout(circuit: Circuit) {
  const n = circuit.nQubits;
  const level = new Array<number>(n).fill(0);
  const placed: Placed[] = [];
  const colKind: ("gate" | "barrier")[] = [];
  for (const g of circuit.gates) {
    let span: number[];
    if (g.op === "measure") span = Array.from({ length: n - g.qubits[0] }, (_, i) => g.qubits[0] + i);
    else if (g.qubits.length > 1) {
      const lo = Math.min(...g.qubits),
        hi = Math.max(...g.qubits);
      span = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
    } else span = g.qubits;
    if (g.op === "barrier") span = Array.from({ length: n }, (_, i) => i);
    const col = Math.max(...span.map((q) => level[q]));
    for (const q of span) level[q] = col + 1;
    placed.push({ gate: g, col });
    colKind[col] = g.op === "barrier" ? "barrier" : colKind[col] === "gate" ? "gate" : (colKind[col] ?? "gate");
    if (g.op !== "barrier") colKind[col] = "gate";
  }
  return { placed, nCols: Math.max(0, ...level), colKind };
}

export function CircuitDiagram({
  circuit,
  fold = 24,
  showMeasure = true,
  maxHeight,
  label = "Quantum circuit diagram",
}: {
  circuit: Circuit;
  fold?: number;
  showMeasure?: boolean;
  maxHeight?: number;
  label?: string;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [avail, setAvail] = useState(0);
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setAvail(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // Fold so the drawing fits the container at (close to) natural size, capped by `fold`.
  const effectiveFold = avail > 0 ? Math.max(4, Math.min(fold, Math.floor((avail - LEFT - 40) / (COL_W + 4)))) : fold;

  const svg = useMemo(() => {
    const gates = showMeasure ? circuit.gates : circuit.gates.filter((g) => g.op !== "measure");
    const trimmed = { ...circuit, gates: trimTrailingBarrier(gates, showMeasure) };
    const { placed, nCols, colKind } = layout(trimmed);
    const hasMeasure = trimmed.gates.some((g) => g.op === "measure");
    const n = circuit.nQubits;

    // Column x offsets within a fold band.
    const initW = new Map<number, number>();
    for (const { gate, col } of placed) {
      if (gate.op === "init") initW.set(col, initBoxWidth(gate.amplitudes) + 16);
    }
    const width = (c: number) => initW.get(c) ?? (colKind[c] === "barrier" ? BARRIER_W : COL_W);
    const bands: number[][] = [];
    let cur: number[] = [];
    for (let c = 0; c < nCols; c++) {
      cur.push(c);
      if (cur.filter((k) => colKind[k] !== "barrier").length >= effectiveFold) {
        bands.push(cur);
        cur = [];
      }
    }
    if (cur.length || !bands.length) bands.push(cur);
    // Merge a tiny trailing band (e.g. one measurement) into the previous one.
    if (bands.length > 1 && bands[bands.length - 1].filter((k) => colKind[k] !== "barrier").length <= 2) {
      const tail = bands.pop() as number[];
      bands[bands.length - 1].push(...tail);
    }

    const bandHeight = TOP + (n - 1) * WIRE_GAP + (hasMeasure ? WIRE_GAP : 0) + 30;
    const colX = new Map<number, { band: number; x: number }>();
    let maxW = 0;
    bands.forEach((cols, b) => {
      let x = LEFT + 10;
      for (const c of cols) {
        colX.set(c, { band: b, x: initW.has(c) ? x + BOX / 2 + 8 : x + width(c) / 2 });
        x += width(c);
      }
      maxW = Math.max(maxW, x + 16);
    });
    const totalH = bands.length * bandHeight;
    const wireY = (band: number, q: number) => band * bandHeight + TOP + q * WIRE_GAP;
    const busY = (band: number) => wireY(band, n - 1) + WIRE_GAP;

    const parts: string[] = [];
    bands.forEach((cols, b) => {
      const right = maxW - 8;
      for (let q = 0; q < n; q++) {
        const y = wireY(b, q);
        parts.push(
          `<text x="${LEFT - 8}" y="${y + 4}" class="wire-label" text-anchor="end">q<tspan baseline-shift="sub" font-size="9">${q}</tspan></text>`,
        );
        parts.push(`<line x1="${LEFT}" y1="${y}" x2="${right}" y2="${y}" class="wire"/>`);
      }
      if (hasMeasure) {
        const y = busY(b);
        parts.push(`<text x="${LEFT - 8}" y="${y + 4}" class="wire-label" text-anchor="end">meas</text>`);
        parts.push(
          `<line x1="${LEFT}" y1="${y - 1.5}" x2="${right}" y2="${y - 1.5}" class="bus"/><line x1="${LEFT}" y1="${y + 1.5}" x2="${right}" y2="${y + 1.5}" class="bus"/>`,
        );
        parts.push(
          `<line x1="${LEFT + 6}" y1="${y + 6}" x2="${LEFT + 14}" y2="${y - 6}" class="bus"/><text x="${LEFT + 16}" y="${y - 6}" class="bus-n">${n}</text>`,
        );
      }
      if (b < bands.length - 1 && cols.length)
        parts.push(`<text x="${right - 2}" y="${wireY(b, 0) - 10}" class="fold-mark" text-anchor="end">»</text>`);
    });

    for (const { gate: g, col } of placed) {
      const pos = colX.get(col);
      if (!pos) continue;
      const { band, x } = pos;
      if (g.op === "barrier") {
        const qs = g.qubits;
        parts.push(
          `<rect x="${x - 6}" y="${wireY(band, Math.min(...qs)) - 18}" width="12" height="${(Math.max(...qs) - Math.min(...qs)) * WIRE_GAP + 36}" class="barrier-bg"/>`,
        );
        parts.push(
          `<line x1="${x}" y1="${wireY(band, Math.min(...qs)) - 18}" x2="${x}" y2="${wireY(band, Math.max(...qs)) + 18}" class="barrier"/>`,
        );
        continue;
      }
      if (g.op === "cz") {
        const [a, c] = g.qubits;
        parts.push(`<line x1="${x}" y1="${wireY(band, a)}" x2="${x}" y2="${wireY(band, c)}" class="ctrl-line"/>`);
        for (const q of g.qubits) parts.push(`<circle cx="${x}" cy="${wireY(band, q)}" r="5.5" class="ctrl"/>`);
        continue;
      }
      if (g.op === "measure") {
        const y = wireY(band, g.qubits[0]);
        const by = busY(band);
        parts.push(
          `<line x1="${x - 1.5}" y1="${y + BOX / 2}" x2="${x - 1.5}" y2="${by - 6}" class="meas-line"/><line x1="${x + 1.5}" y1="${y + BOX / 2}" x2="${x + 1.5}" y2="${by - 6}" class="meas-line"/>`,
        );
        parts.push(`<path d="M${x - 5},${by - 9} L${x + 5},${by - 9} L${x},${by - 2} Z" class="meas-arrow"/>`);
        parts.push(`<text x="${x + 6}" y="${by + 13}" class="bus-n">${g.qubits[0]}</text>`);
        parts.push(`<rect x="${x - BOX / 2}" y="${y - BOX / 2}" width="${BOX}" height="${BOX}" rx="3" fill="${GATE_FILL.measure}"/>`);
        parts.push(
          `<path d="M${x - 11},${y + 7} A12,12 0 0 1 ${x + 11},${y + 7}" class="meter"/><line x1="${x}" y1="${y + 7}" x2="${x + 9}" y2="${y - 8}" class="meter"/>`,
        );
        continue;
      }
      if (g.op === "init") {
        const lo = Math.min(...g.qubits),
          hi = Math.max(...g.qubits);
        const y0 = wireY(band, lo) - BOX / 2,
          h = (hi - lo) * WIRE_GAP + BOX;
        const amps = g.amplitudes.map((a) => trimNum(a)).join(", ");
        const w = initBoxWidth(g.amplitudes);
        parts.push(`<rect x="${x - BOX / 2}" y="${y0}" width="${w}" height="${h}" rx="3" fill="${GATE_FILL.init}"/>`);
        parts.push(`<text x="${x - BOX / 2 + w / 2}" y="${y0 + h / 2 - 3}" class="gate-name" text-anchor="middle">Initialize</text>`);
        parts.push(`<text x="${x - BOX / 2 + w / 2}" y="${y0 + h / 2 + 11}" class="gate-angle" text-anchor="middle">(${amps})</text>`);
        continue;
      }
      const q = g.qubits[0];
      const y = wireY(band, q);
      parts.push(`<rect x="${x - BOX / 2}" y="${y - BOX / 2}" width="${BOX}" height="${BOX}" rx="3" fill="${GATE_FILL[g.op]}"/>`);
      if (g.op === "x") {
        parts.push(`<text x="${x}" y="${y + 5}" class="gate-name big" text-anchor="middle">X</text>`);
      } else {
        const name =
          g.op === "rx"
            ? 'R<tspan baseline-shift="sub" font-size="8">X</tspan>'
            : g.op === "ry"
              ? 'R<tspan baseline-shift="sub" font-size="8">Y</tspan>'
              : 'R<tspan baseline-shift="sub" font-size="8">Z</tspan>';
        parts.push(`<text x="${x}" y="${y - 2}" class="gate-name" text-anchor="middle">${name}</text>`);
        parts.push(
          `<text x="${x}" y="${y + 12}" class="gate-angle" text-anchor="middle" fill="${ANGLE_COLOR[g.angle.kind]}">${angleText(g.angle)}</text>`,
        );
      }
    }
    return { body: parts.join(""), w: maxW, h: totalH };
  }, [circuit, effectiveFold, showMeasure]);

  return (
    <div ref={wrapRef} className="circuit" style={maxHeight ? { maxHeight, overflow: "auto" } : undefined}>
      <svg
        viewBox={`0 0 ${svg.w} ${svg.h}`}
        width={svg.w}
        style={{ maxWidth: "100%", height: "auto" }}
        role="img"
        aria-label={label}
        // biome-ignore lint/security/noDangerouslySetInnerHtml: markup is generated locally from numeric gate data
        dangerouslySetInnerHTML={{ __html: svg.body }}
      />
    </div>
  );
}

const initBoxWidth = (amps: number[]) => Math.max(COL_W - 6, 16 + `(${amps.map(trimNum).join(", ")})`.length * 5.8);

const trimNum = (v: number) => {
  const r = Math.round(v * 1000) / 1000;
  return r === 0 ? "0" : String(r);
};

function trimTrailingBarrier(gates: Gate[], showMeasure: boolean): Gate[] {
  if (showMeasure) return gates;
  const out = [...gates];
  while (out.length && out[out.length - 1].op === "barrier") out.pop();
  return out;
}
