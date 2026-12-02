/**
 * Gate-list circuits plus the variational classifier builder.
 * Mirrors `qml_project.circuit.build_circuit` gate for gate so depth, drawings and
 * statevector results match Qiskit.
 */

export type Angle =
  | { kind: "const"; value: number; label?: string }
  | { kind: "feature"; index: number }
  | { kind: "param"; index: number };

export type Gate =
  | { op: "rx" | "ry" | "rz"; qubits: [number]; angle: Angle }
  | { op: "x"; qubits: [number] }
  | { op: "cz"; qubits: [number, number] }
  | { op: "init"; qubits: number[]; amplitudes: number[] }
  | { op: "barrier"; qubits: number[] }
  | { op: "measure"; qubits: [number] };

export interface Circuit {
  nQubits: number;
  gates: Gate[];
}

export type CzStrategy = "linear" | "all" | "random";
export type AnsatzName = "basic_block" | "ry_rz";

export interface VariationalClassifier {
  circuit: Circuit;
  nQubits: number;
  nFeatures: number;
  nClasses: number;
  nTrainable: number;
  layerTypes: ("feature" | "param")[];
  czPairsPerLayer: [number, number][][];
}

/** Random-strategy CZ pairs, exported from NumPy (`default_rng(cz_seed)`) per qubit count. */
export type RandomPairTable = Record<string, [number, number][][]>;

const allPairs = (n: number): [number, number][] => {
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) out.push([i, j]);
  return out;
};

export function czPairsForLayer(nQubits: number, strategy: CzStrategy, layer: number, randomPairs?: RandomPairTable): [number, number][] {
  if (nQubits < 2) return [];
  if (strategy === "linear") return Array.from({ length: nQubits - 1 }, (_, i) => [i, i + 1]);
  if (strategy === "all") return allPairs(nQubits);
  const table = randomPairs?.[String(nQubits)];
  if (!table?.[layer]) throw new Error(`No exported random CZ pairs for ${nQubits} qubits, layer ${layer}`);
  return table[layer];
}

export const minLayers = (nQubits: number, nFeatures: number): number => 2 * Math.ceil(nFeatures / nQubits) - 1;

export function buildCircuit(opts: {
  nQubits: number;
  nFeatures: number;
  nClasses?: number;
  nLayers?: number;
  czStrategy?: CzStrategy;
  ansatz?: AnsatzName;
  randomPairs?: RandomPairTable;
}): VariationalClassifier {
  const { nQubits, nFeatures, nClasses = 2, czStrategy = "linear", ansatz = "basic_block" } = opts;
  const nFeatLayersMin = Math.ceil(nFeatures / nQubits);
  const min = 2 * nFeatLayersMin - 1;
  if (opts.nLayers !== undefined && opts.nLayers < min) {
    throw new Error(`n_layers=${opts.nLayers} is too small for ${nFeatures} features on ${nQubits} qubits (need ≥ ${min})`);
  }
  const nLayers = opts.nLayers ?? Math.max(4, 2 * nFeatLayersMin + 2);
  const layerTypes: ("feature" | "param")[] = Array.from({ length: nLayers }, (_, i) => (i % 2 === 0 ? "feature" : "param"));

  let featIdx = 0;
  let nTrainable = 0;
  const slots: Angle[][] = layerTypes.map((type) =>
    Array.from({ length: nQubits }, () => {
      if (type === "feature" && featIdx < nFeatures) return { kind: "feature", index: featIdx++ } as Angle;
      return { kind: "param", index: nTrainable++ } as Angle;
    }),
  );

  const gates: Gate[] = [];
  const czPairsPerLayer: [number, number][][] = [];
  const halfPi: Angle = { kind: "const", value: Math.PI / 2, label: "π/2" };
  for (let layer = 0; layer < nLayers; layer++) {
    for (let q = 0; q < nQubits; q++) {
      const angle = slots[layer][q];
      if (ansatz === "basic_block") {
        gates.push({ op: "rx", qubits: [q], angle: halfPi });
        gates.push({ op: "rz", qubits: [q], angle });
        gates.push({ op: "rx", qubits: [q], angle: halfPi });
      } else {
        gates.push({ op: "ry", qubits: [q], angle });
        gates.push({ op: "rz", qubits: [q], angle });
      }
    }
    const pairs = nQubits >= 2 ? czPairsForLayer(nQubits, czStrategy, layer, opts.randomPairs) : [];
    for (const [a, b] of pairs) gates.push({ op: "cz", qubits: [a, b] });
    czPairsPerLayer.push(pairs);
    if (layer < nLayers - 1) gates.push({ op: "barrier", qubits: range(nQubits) });
  }
  gates.push({ op: "barrier", qubits: range(nQubits) });
  for (let q = 0; q < nQubits; q++) gates.push({ op: "measure", qubits: [q] });

  return {
    circuit: { nQubits, gates },
    nQubits,
    nFeatures,
    nClasses,
    nTrainable,
    layerTypes: [...layerTypes],
    czPairsPerLayer,
  };
}

export const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

/** Qiskit `QuantumCircuit.depth()`: ASAP layering where barriers align qubits but add no layer. */
export function circuitDepth(circuit: Circuit): number {
  const level = new Array<number>(circuit.nQubits).fill(0);
  for (const g of circuit.gates) {
    const top = Math.max(...g.qubits.map((q) => level[q]));
    if (g.op === "barrier") {
      for (const q of g.qubits) level[q] = top;
      continue;
    }
    const next = top + 1;
    for (const q of g.qubits) level[q] = next;
  }
  return Math.max(0, ...level);
}

/** Number of gates excluding barriers and measurements (for captions). */
export const gateCount = (circuit: Circuit): number => circuit.gates.filter((g) => g.op !== "barrier" && g.op !== "measure").length;
