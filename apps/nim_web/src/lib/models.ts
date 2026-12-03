/** Exported model parameters (see `scripts/export_data.py`) and in-browser inference. */

import { type AnsatzName, buildCircuit, type CzStrategy, type VariationalClassifier } from "./circuit";
import { amplitudeVector, angleParameters, binaryFeatureBits, type EncodingName, kernelMatrix, type SymmetryMode } from "./encoding";
import type { NimState } from "./nim";
import { simulate } from "./statevector";

export interface VqcModel {
  trainSize: number;
  configId: string;
  encoding: EncodingName;
  ansatz: AnsatzName;
  nQubits: number;
  nFeatures: number;
  nClasses: number;
  nLayers: number;
  czStrategy: CzStrategy;
  czSeed: number;
  decisionRule: string;
  observable: string;
  lossName: string;
  symmetry: SymmetryMode;
  featureKwargs: { M?: number; include_nim_sum?: boolean; bits_per_heap?: number; symmetry?: SymmetryMode };
  theta: number[];
  trainSizeUsed: number | null;
  refitBalancedAccuracy: number | null;
}

export interface QsvmModel {
  trainSize: number;
  variantId: string;
  encoding: EncodingName;
  symmetry: SymmetryMode;
  includeNimSum: boolean;
  M: number;
  bitsPerHeap: number;
  cSvc: number;
  xTrainRaw: number[][];
  yTrain: number[];
  svIndices: number[];
  supportVectorsRaw: number[][];
  dualCoef: number[];
  intercept: number;
  trainSizeUsed: number;
  refitBalancedAccuracy: number | null;
}

interface ClassicalBase {
  name: string;
  featureSet: FeatureSet;
  featureNames: string[];
  M: number;
  trainBalancedAccuracy: number;
  testBalancedAccuracy: number;
}

export interface Tree {
  left: number[];
  right: number[];
  feature: number[];
  threshold: number[];
  p0: number[];
}

export type ClassicalModel = ClassicalBase &
  (
    | { kind: "lr"; coef: number[]; intercept: number }
    | { kind: "svm_rbf"; supportVectors: number[][]; dualCoef: number[]; intercept: number; gamma: number }
    | { kind: "rf"; trees: Tree[] }
  );

export interface ModelBundle {
  vqc: VqcModel[];
  qsvm: QsvmModel[];
  classical: Record<string, ClassicalModel>;
}

// ---------------------------------------------------------------------------
// Classical features (mirrors qml_project.baselines.features.prepare_features)
// ---------------------------------------------------------------------------

export type FeatureSet = "raw" | "parity" | "heap_parity" | "pairwise_xor" | "bit_parity";

export function prepareFeatures(state: NimState, featureSet: FeatureSet, M = 7): number[] {
  const raw = state.map((h) => h / M);
  const heapParity = state.map((h) => h % 2);
  const pairs: number[] = [];
  for (let i = 0; i < state.length; i++) for (let j = i + 1; j < state.length; j++) pairs.push((state[i] ^ state[j]) / M);
  const nBits = Math.ceil(Math.log2(M + 1));
  const bitParity = Array.from({ length: nBits }, (_, b) => state.reduce((acc, h) => acc ^ ((h >> b) & 1), 0));
  switch (featureSet) {
    case "raw":
      return raw;
    case "heap_parity":
      return [...raw, ...heapParity];
    case "pairwise_xor":
      return [...raw, ...pairs];
    case "bit_parity":
      return [...raw, ...bitParity];
    case "parity":
      return [...raw, ...heapParity, ...pairs, ...bitParity];
  }
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** Class probabilities [p(losing), p(winning)] (RBF-SVM: logistic of the margin, as the demo does). */
export function classicalPredict(model: ClassicalModel, features: number[]): { probs: [number, number]; margin?: number } {
  if (model.kind === "lr") {
    const z = model.coef.reduce((acc, w, i) => acc + w * features[i], model.intercept);
    const p1 = sigmoid(z);
    return { probs: [1 - p1, p1] };
  }
  if (model.kind === "svm_rbf") {
    let margin = model.intercept;
    model.supportVectors.forEach((sv, k) => {
      let d2 = 0;
      for (let i = 0; i < sv.length; i++) d2 += (sv[i] - features[i]) ** 2;
      margin += model.dualCoef[k] * Math.exp(-model.gamma * d2);
    });
    return { probs: [1 / (1 + Math.exp(margin)), 1 / (1 + Math.exp(-margin))], margin };
  }
  // sklearn trees compare float32 inputs against float32-rounded thresholds stored as float64.
  const x = features.map((v) => Math.fround(v));
  let p0 = 0;
  for (const t of model.trees) {
    let node = 0;
    while (t.left[node] !== -1) node = x[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node];
    p0 += t.p0[node];
  }
  p0 /= model.trees.length;
  return { probs: [p0, 1 - p0] };
}

// ---------------------------------------------------------------------------
// VQC
// ---------------------------------------------------------------------------

export function vqcFeatures(model: VqcModel, state: NimState): number[] {
  const fk = model.featureKwargs;
  const M = fk.M ?? 7;
  const ns = fk.include_nim_sum ?? true;
  if (model.encoding === "angle") return angleParameters(state, M, ns, "none");
  if (model.encoding === "amplitude") return amplitudeVector(state, M, ns, fk.symmetry ?? "none").map((v) => v * Math.PI);
  return binaryFeatureBits(state, fk.bits_per_heap ?? 3, ns, "none").map((b) => b * Math.PI);
}

const vqcCache = new WeakMap<VqcModel, VariationalClassifier>();

export function vqcClassifier(model: VqcModel): VariationalClassifier {
  let vc = vqcCache.get(model);
  if (!vc) {
    if (model.czStrategy === "random") throw new Error("random CZ checkpoints are not exported");
    vc = buildCircuit({
      nQubits: model.nQubits,
      nFeatures: model.nFeatures,
      nClasses: model.nClasses,
      nLayers: model.nLayers,
      czStrategy: model.czStrategy,
      ansatz: model.ansatz,
    });
    vqcCache.set(model, vc);
  }
  return vc;
}

/** Exact bitstring probabilities of the trained circuit for one input state. */
export function vqcBitstringProbs(model: VqcModel, state: NimState): Float64Array {
  const vc = vqcClassifier(model);
  return simulate(vc.circuit, { features: vqcFeatures(model, state), params: model.theta }).probabilities();
}

/** Contiguous-bin bitstring → class map (`bitstring_to_class_map`); -1 for leftovers. */
export const classOfBitstring = (bs: number, nQubits: number, nClasses: number): number => {
  const bin = Math.floor(2 ** nQubits / nClasses);
  const cls = Math.floor(bs / bin);
  return cls < nClasses ? cls : -1;
};

export function classProbsFromBitstrings(probs: ArrayLike<number>, nQubits: number, nClasses: number): number[] {
  const out = new Array<number>(nClasses).fill(0);
  let total = 0;
  for (let i = 0; i < probs.length; i++) {
    const cls = classOfBitstring(i, nQubits, nClasses);
    if (cls >= 0) {
      out[cls] += probs[i];
      total += probs[i];
    }
  }
  if (total <= 1e-15) return out.map(() => 1 / nClasses);
  return out.map((v) => v / total);
}

/** ⟨Z⟩ on one qubit from bitstring probabilities. */
export function zExpectation(probs: ArrayLike<number>, qubit = 0): number {
  let z = 0;
  for (let i = 0; i < probs.length; i++) z += probs[i] * (((i >> qubit) & 1) === 0 ? 1 : -1);
  return z;
}

/** Seeded PRNG (mulberry32) so finite-shot estimates are reproducible per board. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Draw `shots` samples from a discrete distribution and return empirical frequencies. */
export function sampleFrequencies(probs: ArrayLike<number>, shots: number, rand: () => number): Float64Array {
  const cdf = new Float64Array(probs.length);
  let acc = 0;
  for (let i = 0; i < probs.length; i++) cdf[i] = acc += probs[i];
  const counts = new Float64Array(probs.length);
  for (let s = 0; s < shots; s++) {
    const r = rand() * acc;
    let lo = 0,
      hi = cdf.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < r) lo = mid + 1;
      else hi = mid;
    }
    counts[lo]++;
  }
  for (let i = 0; i < counts.length; i++) counts[i] /= shots;
  return counts;
}

// ---------------------------------------------------------------------------
// QSVM
// ---------------------------------------------------------------------------

export function qsvmKernelRows(model: QsvmModel, states: NimState[]): number[][] {
  return kernelMatrix(states, model.xTrainRaw, {
    encoding: model.encoding,
    symmetry: model.symmetry,
    includeNimSum: model.includeNimSum,
    M: model.M,
  });
}

/** SVC decision function on a precomputed kernel row (positive = class 1, winning). */
export const qsvmDecision = (model: QsvmModel, kernelRow: number[]): number =>
  model.svIndices.reduce((acc, idx, k) => acc + model.dualCoef[k] * kernelRow[idx], model.intercept);
