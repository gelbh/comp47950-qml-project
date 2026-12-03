/** Loads the JSON exported by `scripts/export_data.py` (fetched once, shared by all pages). */

import { useEffect, useState } from "react";
import type { RandomPairTable } from "./lib/circuit";
import type { ModelBundle } from "./lib/models";

export interface FigureSpec {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
}

export interface TableSpec {
  columns: string[];
  rows: Record<string, unknown>[];
}

export interface Content {
  encodingExplanations: Record<string, string>;
  ansatzExplanations: Record<string, string>;
  czStrategyExplanations: Record<string, string>;
  vqcReadoutMarkdown: string;
  resultsPageChartCaption: string;
  noisePagePlotFootnote: string;
  parityFeaturesMarkdown: string;
  pageTitles: Record<string, string>;
  pageBlurbs: Record<string, string>;
  faq: { q: string; a: string }[];
  demoEncodings: string[];
  featureSetDescriptions: Record<string, string>;
  parityAblationFeatureSets: string[];
}

export interface Tables {
  nOodTrain: number;
  winners?: TableSpec;
  sampleEfficiency: Record<string, TableSpec>;
  device?: Record<string, unknown>[];
  classicalProbe: Record<string, unknown>[];
}

export interface PcaParams {
  featureSet: string;
  mean: number[];
  components: number[][];
}

export interface RngData {
  randomCzPairs: RandomPairTable;
  qsvmPreviewStates: number[][];
  pca: Record<"raw" | "parity" | "bit", PcaParams>;
}

export interface DataFiles {
  models: ModelBundle;
  figures: Record<string, FigureSpec>;
  tables: Tables;
  content: Content;
  rng: RngData;
}

type Key = keyof DataFiles;
const cache = new Map<Key, Promise<unknown>>();

export function loadData<K extends Key>(key: K): Promise<DataFiles[K]> {
  let p = cache.get(key);
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}data/${key}.json`).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${key}.json (${r.status})`);
      return r.json();
    });
    // Drop failed loads so a later call can retry instead of reusing the rejection.
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return p as Promise<DataFiles[K]>;
}

/** React hook: returns the data file once loaded, `undefined` while loading. Throws on load errors. */
export function useData<K extends Key>(key: K): DataFiles[K] | undefined {
  const [value, setValue] = useState<DataFiles[K]>();
  const [error, setError] = useState<Error>();
  useEffect(() => {
    let live = true;
    loadData(key).then(
      (v) => live && setValue(v),
      (e: Error) => live && setError(e),
    );
    return () => {
      live = false;
    };
  }, [key]);
  if (error) throw error;
  return value;
}
