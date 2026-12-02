/** Angle / amplitude / binary encodings and the exact quantum kernel. Mirrors `qml_project.nim.encoding`. */

import { type Circuit, type Gate, range } from "./circuit";
import { type NimState, nimSum } from "./nim";
import { fidelity, type Statevector, simulate } from "./statevector";

export type EncodingName = "angle" | "amplitude" | "binary";
export type SymmetryMode = "none" | "canonical" | "equivariant";

export const ENCODINGS: EncodingName[] = ["angle", "amplitude", "binary"];
export const SYMMETRIES: SymmetryMode[] = ["none", "canonical", "equivariant"];

export const canonicalise = (state: NimState, symmetry: SymmetryMode): number[] =>
  symmetry === "canonical" ? [...state].sort((a, b) => a - b) : [...state];

export function angleParameters(state: NimState, M = 7, includeNimSum = true, symmetry: SymmetryMode = "none"): number[] {
  const s = canonicalise(state, symmetry);
  const angles = s.map((h) => (h * Math.PI) / M);
  if (includeNimSum) angles.push((nimSum(s) * Math.PI) / M);
  return angles;
}

export function amplitudeVector(state: NimState, M = 7, includeNimSum = true, symmetry: SymmetryMode = "none"): number[] {
  const s = canonicalise(state, symmetry);
  const vals = s.map((h) => h / M);
  if (includeNimSum) vals.push(nimSum(s) / M);
  const target = 1 << Math.ceil(Math.log2(vals.length));
  const norm = Math.hypot(...vals);
  let vec: number[];
  if (norm === 0) {
    vec = vals.map((_, i) => (i === 0 ? 1 : 0));
  } else {
    vec = vals.map((v) => v / norm);
  }
  while (vec.length < target) vec.push(0);
  return vec;
}

export function binaryBits(state: NimState, bitsPerHeap = 3, symmetry: SymmetryMode = "none"): number[] {
  const bits: number[] = [];
  for (const h of canonicalise(state, symmetry)) {
    if (h >= 2 ** bitsPerHeap) throw new Error(`heap value ${h} exceeds ${bitsPerHeap} bits`);
    for (let b = 0; b < bitsPerHeap; b++) bits.push((h >> b) & 1);
  }
  return bits;
}

/** Heap bits then Nim-sum register bits, in {0, 1} (the VQC binary features divided by π). */
export function binaryFeatureBits(state: NimState, bitsPerHeap = 3, includeNimSum = true, symmetry: SymmetryMode = "none"): number[] {
  const heap = binaryBits(state, bitsPerHeap, symmetry);
  const ns = nimSum(canonicalise(state, symmetry));
  const tail = range(bitsPerHeap).map((b) => (includeNimSum ? (ns >> b) & 1 : 0));
  return [...heap, ...tail];
}

/** Feature vector shown on the Encoding page (radians, amplitudes, or bits). */
export function encodingFeatures(enc: EncodingName, state: NimState, symmetry: SymmetryMode, includeNimSum: boolean): number[] {
  if (enc === "angle") return angleParameters(state, 7, includeNimSum, symmetry);
  if (enc === "amplitude") return amplitudeVector(state, 7, includeNimSum, symmetry);
  return binaryFeatureBits(state, 3, includeNimSum, symmetry);
}

export function encodingCircuit(enc: EncodingName, state: NimState, symmetry: SymmetryMode, includeNimSum: boolean, M = 7, B = 3): Circuit {
  if (enc === "angle") {
    const theta = angleParameters(state, M, includeNimSum, symmetry);
    return {
      nQubits: theta.length,
      gates: theta.map((t, q) => ({ op: "ry", qubits: [q], angle: { kind: "const", value: t } }) as Gate),
    };
  }
  if (enc === "amplitude") {
    const vec = amplitudeVector(state, M, includeNimSum, symmetry);
    const n = Math.log2(vec.length);
    return { nQubits: n, gates: [{ op: "init", qubits: range(n), amplitudes: vec }] };
  }
  if (state.length !== 3) throw new Error("binary encoding expects exactly 3 heaps");
  const gates: Gate[] = [];
  binaryBits(state, B, symmetry).forEach((bit, q) => {
    if (bit) gates.push({ op: "x", qubits: [q] });
  });
  const ns = nimSum(canonicalise(state, symmetry));
  if (includeNimSum) {
    for (let b = 0; b < B; b++) if ((ns >> b) & 1) gates.push({ op: "x", qubits: [3 * B + b] });
  }
  for (let p = 0; p < B; p++) {
    const [q0, q1, q2] = [p, B + p, 2 * B + p];
    gates.push({ op: "cz", qubits: [q0, q1] }, { op: "cz", qubits: [q1, q2] });
    if (symmetry === "equivariant") gates.push({ op: "cz", qubits: [q0, q2] });
  }
  return { nQubits: 4 * B, gates };
}

export interface KernelSpec {
  encoding: EncodingName;
  symmetry: SymmetryMode;
  includeNimSum: boolean;
  M?: number;
}

/** Exact kernel k(x, x') = |⟨ψ(x)|ψ(x')⟩|² between two state lists (statevectors cached per state). */
export function kernelMatrix(X: NimState[], Y: NimState[], spec: KernelSpec): number[][] {
  const cache = new Map<string, Statevector>();
  const sv = (s: NimState) => {
    const key = s.join(",");
    let v = cache.get(key);
    if (!v) {
      v = simulate(encodingCircuit(spec.encoding, s, spec.symmetry, spec.includeNimSum, spec.M ?? 7));
      cache.set(key, v);
    }
    return v;
  };
  const ys = Y.map(sv);
  return X.map((x) => {
    const a = sv(x);
    return ys.map((b) => fidelity(a, b));
  });
}
