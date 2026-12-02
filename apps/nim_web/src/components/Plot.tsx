import { useEffect, useRef, useState } from "react";
import type { FigureSpec } from "../data";

type PlotlyModule = typeof import("plotly.js");

let plotlyPromise: Promise<PlotlyModule> | undefined;
const loadPlotly = () => {
  plotlyPromise ??= import("plotly.js-cartesian-dist-min").then((m) => (m.default ?? m) as PlotlyModule);
  return plotlyPromise;
};

const FONT = '"IBM Plex Sans", system-ui, sans-serif';

/** Shared look applied on top of every figure (exported Python figures and TS-built ones). */
function withTheme(layout: Partial<Plotly.Layout>): Partial<Plotly.Layout> {
  const axis = (a: Partial<Plotly.LayoutAxis> | undefined) => ({
    gridcolor: "#e7e5df",
    zerolinecolor: "#d6d3cc",
    linecolor: "#cfccc4",
    automargin: true,
    ...a,
  });
  const out: Record<string, unknown> = {
    ...layout,
    font: { family: FONT, size: 12, color: "#1f2a30", ...(layout.font ?? {}) },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: layout.plot_bgcolor ?? "#ffffff",
    hoverlabel: { font: { family: FONT } },
    autosize: true,
  };
  for (const key of Object.keys(layout)) {
    if (/^[xy]axis\d*$/.test(key)) out[key] = axis(layout[key as keyof Plotly.Layout] as Partial<Plotly.LayoutAxis>);
  }
  out.xaxis = axis(layout.xaxis);
  out.yaxis = axis(layout.yaxis);
  if (layout.title && typeof layout.title === "object") {
    out.title = { ...layout.title, font: { size: 14, ...(layout.title.font ?? {}) } };
  } else if (typeof layout.title === "string") {
    out.title = { text: layout.title, font: { size: 14 } };
  }
  return out as Partial<Plotly.Layout>;
}

export function Plot({ figure, className, label }: { figure: FigureSpec; className?: string; label?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let live = true;
    const el = ref.current;
    if (!el) return;
    loadPlotly().then((Plotly) => {
      if (!live) return;
      Plotly.react(el, unclipBarText(figure.data), withTheme(figure.layout), {
        displayModeBar: false,
        responsive: true,
        scrollZoom: false,
      });
      setReady(true);
    });
    return () => {
      live = false;
    };
  }, [figure]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      loadPlotly().then((Plotly) => {
        if (el.isConnected && (el as unknown as { data?: unknown }).data) Plotly.Plots.resize(el);
      });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      loadPlotly().then((Plotly) => Plotly.purge(el));
    };
  }, []);

  const height = (figure.layout.height as number | undefined) ?? 360;
  return (
    <div className={`plot ${className ?? ""}`} aria-label={label} role="img" style={{ minHeight: height }}>
      {!ready && <div className="plot-loading" style={{ height }} />}
      <div ref={ref} />
    </div>
  );
}

/** Let outside bar labels (e.g. "1.00" on a full-height bar) draw past the plot area instead of being cut off. */
function unclipBarText(data: FigureSpec["data"]): FigureSpec["data"] {
  return data.map((t) => {
    const trace = t as { type?: string; text?: unknown; cliponaxis?: boolean };
    return trace.type === "bar" && trace.text != null && trace.cliponaxis === undefined ? { ...t, cliponaxis: false } : t;
  });
}
