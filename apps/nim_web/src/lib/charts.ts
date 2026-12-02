/** Plotly figure builders for the interactive charts. One-to-one ports of `apps/nim_demo/viz`. */

import type { FigureSpec } from "../data";
import { moveLabel, type NimMove, sameMove } from "./nim";

export const COLOR_CHOSEN = "#2a9d8f";
export const COLOR_NEUTRAL = "#8a949a";
export const COLOR_OPTIMAL = "#e76f51";
export const PIPELINE_COLORS: Record<string, string> = { VQC: "#264653", QSVM: "#2a9d8f", Classical: "#e9c46a" };

const isOptimal = (m: NimMove, zeroing: NimMove[]) => zeroing.some((z) => sameMove(z, m));

export function candidateScoreBar(
  moves: NimMove[],
  score: number[],
  bestIndex: number,
  zeroing: NimMove[],
  scoreLabel: string,
): FigureSpec {
  const labels = moves.map(moveLabel);
  const colors = moves.map((m, i) => (i === bestIndex ? COLOR_CHOSEN : isOptimal(m, zeroing) ? COLOR_OPTIMAL : COLOR_NEUTRAL));
  return {
    data: [
      {
        type: "bar",
        x: labels,
        y: score,
        marker: { color: colors },
        text: score.map((v) => v.toFixed(3)),
        textposition: "outside",
        cliponaxis: false,
        hovertemplate: "%{x}<br>score %{y:.4f}<extra></extra>",
      },
    ],
    layout: {
      yaxis: { title: { text: scoreLabel } },
      xaxis: { title: { text: "candidate move" }, tickangle: -30 },
      margin: { l: 20, r: 20, t: 46, b: 40 },
      height: 330,
      annotations: [
        {
          xref: "paper",
          yref: "paper",
          x: 0,
          y: 1.14,
          xanchor: "left",
          text: `<span style='color:${COLOR_CHOSEN}'>■ chosen</span>   <span style='color:${COLOR_OPTIMAL}'>■ Nim-sum optimum</span>`,
          showarrow: false,
          font: { size: 11 },
        },
      ],
    },
  };
}

export function stackedClassProbs(moves: NimMove[], probs: number[][], bestIndex: number, zeroing: NimMove[]): FigureSpec {
  const labels = moves.map(moveLabel);
  const names = ["losing (good for me)", "winning (bad for me)"];
  const palette = ["#2a9d8f", "#e76f51"];
  const data: Plotly.Data[] = names.map((name, cls) => ({
    type: "bar",
    x: labels,
    y: probs.map((p) => p[cls]),
    name,
    marker: { color: palette[cls] },
    hovertemplate: `%{x}<br>${name}: %{y:.3f}<extra></extra>`,
  }));
  data.push({
    type: "scatter",
    x: [labels[bestIndex]],
    y: [1.02],
    mode: "text+markers",
    marker: { symbol: "triangle-down", size: 14, color: COLOR_CHOSEN },
    text: ["chosen"],
    textposition: "top center",
    showlegend: false,
    hoverinfo: "skip",
  });
  const optIdx = moves.map((m, i) => (isOptimal(m, zeroing) ? i : -1)).filter((i) => i >= 0);
  if (optIdx.length) {
    data.push({
      type: "scatter",
      x: optIdx.map((i) => labels[i]),
      y: optIdx.map(() => 1.1),
      mode: "text+markers",
      marker: { symbol: "star", size: 14, color: COLOR_OPTIMAL },
      text: optIdx.map(() => "optimum"),
      textposition: "top center",
      showlegend: false,
      hoverinfo: "skip",
    });
  }
  return {
    data,
    layout: {
      barmode: "stack",
      yaxis: { title: { text: "probability" }, range: [0, 1.25] },
      xaxis: { title: { text: "candidate move" }, tickangle: -30 },
      legend: { orientation: "h", yanchor: "top", y: -0.32, x: 0 },
      margin: { l: 20, r: 20, t: 20, b: 40 },
      height: 390,
    },
  };
}

export function classicalFeatureBar(values: number[], names: string[], move: NimMove): FigureSpec {
  return {
    data: [
      {
        type: "bar",
        x: names,
        y: values,
        marker: { color: "#457b9d" },
        text: values.map((v) => v.toFixed(2)),
        textposition: "outside",
        cliponaxis: false,
      },
    ],
    layout: {
      title: { text: `Features used for chosen move ${moveLabel(move)}` },
      xaxis: { title: { text: "feature" }, tickangle: -35 },
      yaxis: { title: { text: "value" } },
      margin: { l: 20, r: 20, t: 50, b: 40 },
      height: 300,
    },
  };
}

export function encodingHeatmap(features: number[][], rowLabels: string[], title?: string): FigureSpec {
  return {
    data: [
      {
        type: "heatmap",
        z: features,
        x: features[0]?.map((_, i) => `f${i}`) ?? [],
        y: rowLabels,
        colorscale: "Viridis",
        colorbar: { title: { text: "value" } },
        hovertemplate: "%{y}<br>%{x} = %{z:.4f}<extra></extra>",
      },
    ],
    layout: {
      ...(title ? { title: { text: title } } : {}),
      xaxis: { title: { text: "feature index" } },
      yaxis: { title: { text: "candidate move" }, autorange: "reversed" },
      margin: { l: 20, r: 20, t: title ? 40 : 10, b: 30 },
      height: Math.max(180, 60 + 22 * rowLabels.length),
    },
  };
}

export function kernelRowHeatmap(kernelRows: number[][], svIndices: number[], moves: NimMove[], trainStates: number[][]): FigureSpec {
  const moveLabels = moves.map(moveLabel);
  const trainLabels = kernelRows[0].map((_, i) => String(i));
  const hover = kernelRows.map((row, i) =>
    row.map((k, j) => `${moveLabels[i]}<br>train #${j} (${trainStates[j].join(", ")})<br>k = ${k.toFixed(4)}`),
  );
  return {
    data: [
      {
        type: "heatmap",
        z: kernelRows,
        x: trainLabels,
        y: moveLabels,
        colorscale: "Viridis",
        zmin: 0,
        zmax: 1,
        colorbar: { title: { text: "k(cand, train)" } },
        hovertext: hover as unknown as string[],
        hovertemplate: "%{hovertext}<extra></extra>",
      },
      {
        type: "scatter",
        x: svIndices.map(String),
        y: svIndices.map(() => 0),
        yaxis: "y2",
        mode: "markers",
        marker: { symbol: "triangle-down", size: 9, color: COLOR_OPTIMAL },
        name: "support vector",
        text: svIndices.map((i) => `SV #${i} (${trainStates[i].join(", ")})`),
        hoverinfo: "text",
      },
    ],
    layout: {
      title: { text: "Kernel row |⟨ψ(cand)|ψ(train)⟩|²" },
      xaxis: { title: { text: "training state index" }, type: "category" },
      yaxis: { title: { text: "candidate move" }, autorange: "reversed" },
      yaxis2: { overlaying: "y", side: "right", showgrid: false, showticklabels: false, range: [-0.5, 0.5], fixedrange: true },
      legend: { orientation: "h", yanchor: "bottom", y: 1.0, x: 1, xanchor: "right" },
      margin: { l: 20, r: 40, t: 56, b: 30 },
      height: Math.max(240, 70 + 26 * moves.length),
    },
  };
}

export function svContributionsBar(
  kernelRow: number[],
  svIndices: number[],
  dualCoef: number[],
  intercept: number,
  svRaw: number[][],
): FigureSpec {
  const contributions = svIndices.map((idx, k) => dualCoef[k] * kernelRow[idx]);
  const labels = svIndices.map((idx, k) => `sv #${idx} (${svRaw[k].join(", ")})`);
  const total = contributions.reduce((a, b) => a + b, 0) + intercept;
  const sign = (v: number) => (v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3));
  return {
    data: [
      {
        type: "bar",
        x: labels,
        y: contributions,
        marker: { color: contributions.map((c) => (c < 0 ? "#2a9d8f" : "#e76f51")) },
        text: contributions.map(sign),
        textposition: "outside",
        cliponaxis: false,
      },
    ],
    layout: {
      title: { text: `Per-SV contribution to decision function (sum + b = ${sign(total)}; b = ${sign(intercept)})` },
      xaxis: { title: { text: "support vector" }, tickangle: -35 },
      yaxis: { title: { text: "dual_coef × k(cand, sv)" } },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#adb5bd", width: 1 } }],
      margin: { l: 20, r: 20, t: 50, b: 40 },
      height: 340,
    },
  };
}

const RICH_HOVER_MAX_N = 48;
const AXIS_TICKS_MAX_N = 56;

export function kernelMatrixHeatmap(K: number[][], heapRows: number[][], title: string): FigureSpec {
  const n = K.length;
  const idx = K.map((_, i) => i);
  const ns = (h: number[]) => h[0] ^ h[1] ^ h[2];
  const wl = (h: number[]) => (ns(h) ? "W to move" : "L to move");
  const rich = n <= RICH_HOVER_MAX_N;
  const hover = rich
    ? K.map((row, i) =>
        row.map((k, j) => {
          const hi = heapRows[i],
            hj = heapRows[j];
          return `<b>Row #${i}</b> heaps (${hi.join(",")}) nim=${ns(hi)} (${wl(hi)})<br><b>Col #${j}</b> heaps (${hj.join(",")}) nim=${ns(hj)} (${wl(hj)})<br><b>k(x,x')</b> = ${k.toFixed(4)}`;
        }),
      )
    : undefined;
  const ticks = n <= AXIS_TICKS_MAX_N;
  const axis = (extra: Partial<Plotly.LayoutAxis>): Partial<Plotly.LayoutAxis> => ({
    title: { text: "sample index (#row / #col)" },
    showticklabels: ticks,
    ...(ticks ? { tickmode: "array", tickvals: idx, ticktext: idx.map((i) => `#${i}`) } : {}),
    ...extra,
  });
  return {
    data: [
      {
        type: "heatmap",
        z: K,
        x: idx,
        y: idx,
        colorscale: "Viridis",
        zmin: 0,
        zmax: 1,
        colorbar: { title: { text: "k(x, x')" } },
        ...(hover
          ? { hovertext: hover as unknown as string[], hovertemplate: "%{hovertext}<extra></extra>" }
          : { hovertemplate: "row %{y}, col %{x}<br>k = %{z:.4f}<extra></extra>" }),
      },
    ],
    layout: {
      title: { text: title },
      xaxis: axis({ tickangle: 0 }),
      yaxis: axis({ autorange: "reversed" }),
      margin: { l: 60, r: 20, t: 40, b: 50 },
      height: Math.round(Math.min(760, Math.max(420, 28 * Math.sqrt(n) + 240))),
    },
  };
}

export interface AgreementRow {
  turn: number;
  pipeline: string;
  agree: boolean;
  wasWinning: boolean;
}

export function agreementHistoryFigure(rows: AgreementRow[]): FigureSpec {
  const relevant = rows.filter((r) => r.wasWinning);
  const fallback = ["#1f77b4", "#d62728", "#9467bd", "#8c564b", "#17becf", "#bcbd22"];
  const groups = new Map<string, AgreementRow[]>();
  for (const r of relevant) groups.set(r.pipeline, [...(groups.get(r.pipeline) ?? []), r]);
  let fi = 0;
  const data: Plotly.Data[] = [...groups.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([pipeline, g]) => {
      const sorted = [...g].sort((a, b) => a.turn - b.turn);
      let hits = 0;
      const running = sorted.map((r, i) => {
        if (r.agree) hits++;
        return hits / (i + 1);
      });
      const color = PIPELINE_COLORS[pipeline] ?? fallback[fi++ % fallback.length];
      return {
        type: "scatter",
        mode: "lines+markers",
        x: sorted.map((r) => r.turn),
        y: running,
        name: pipeline,
        line: { color, width: 2 },
      } as Plotly.Data;
    });
  return {
    data,
    layout: {
      title: { text: data.length ? "Agreement with Nim-sum optimum (running)" : "Agreement with Nim-sum optimum (history)" },
      xaxis: { title: { text: "turn number" }, dtick: 1 },
      yaxis: { title: { text: "running agreement rate" }, range: [0, 1.05] },
      legend: { orientation: "h", yanchor: "top", y: -0.25, x: 0 },
      margin: { l: 20, r: 20, t: 50, b: 40 },
      height: 340,
    },
  };
}

export function classBalanceBar(rows: { M: number; winning: number; losing: number }[], total: number): FigureSpec {
  return {
    data: [
      { type: "bar", name: "losing", x: rows.map((r) => r.M), y: rows.map((r) => r.losing), marker: { color: "#e76f51" } },
      { type: "bar", name: "winning", x: rows.map((r) => r.M), y: rows.map((r) => r.winning), marker: { color: "#2a9d8f" } },
    ],
    layout: {
      barmode: "stack",
      title: { text: `State counts by M (k=3, total = ${total})` },
      xaxis: { title: { text: "M (max heap size)" }, dtick: 1 },
      yaxis: { title: { text: "number of states" } },
      legend: { orientation: "h", yanchor: "top", y: -0.25, x: 0 },
      height: 360,
      margin: { l: 40, r: 20, t: 50, b: 40 },
    },
  };
}

/** Exported PCA grid plus a red star per panel for the preview board. */
export function withPcaHighlight(base: FigureSpec, points: [number, number][]): FigureSpec {
  const stars: Plotly.Data[] = points.map((p, i) => ({
    type: "scatter",
    x: [p[0]],
    y: [p[1]],
    mode: "markers",
    marker: { symbol: "star", size: 16, color: "#e63946", line: { width: 1, color: "white" } },
    name: "Preview board",
    legendgroup: "board",
    showlegend: i === 0,
    xaxis: i === 0 ? "x" : `x${i + 1}`,
    yaxis: i === 0 ? "y" : `y${i + 1}`,
    hovertemplate: "Preview board<extra></extra>",
  }));
  return { data: [...base.data, ...stars], layout: base.layout };
}
