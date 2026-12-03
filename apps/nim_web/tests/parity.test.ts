/**
 * Checks the TypeScript port against ground truth exported from the Python package
 * (`scripts/export_data.py`) for every 3-heap state with heaps 0..7.
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildCircuit, circuitDepth, type RandomPairTable } from "../src/lib/circuit";
import { type EncodingName, encodingCircuit, encodingFeatures, kernelMatrix, type SymmetryMode } from "../src/lib/encoding";
import {
  classicalPredict,
  classProbsFromBitstrings,
  type ModelBundle,
  prepareFeatures,
  qsvmDecision,
  qsvmKernelRows,
  vqcBitstringProbs,
  vqcFeatures,
} from "../src/lib/models";

const load = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const fx = load("./fixtures/parity.json");
const models: ModelBundle = load("../public/data/models.json");
const rng = load("../public/data/rng.json");
const states: number[][] = fx.states;

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol);

describe("VQC", () => {
  for (const m of models.vqc) {
    it(`n=${m.trainSize}: features and exact class probabilities match Qiskit on all states`, () => {
      const f = fx.vqc[String(m.trainSize)];
      states.forEach((s, i) => {
        vqcFeatures(m, s).forEach((v, k) => {
          close(v, f.features[i][k]);
        });
        const cp = classProbsFromBitstrings(vqcBitstringProbs(m, s), m.nQubits, m.nClasses);
        close(cp[0], f.classProbs[i][0], 1e-9);
        close(cp[1], f.classProbs[i][1], 1e-9);
      });
    });
  }
});

describe("QSVM", () => {
  for (const m of models.qsvm) {
    it(`n=${m.trainSize}: kernel rows and decision function match sklearn on all states`, () => {
      const f = fx.qsvm[String(m.trainSize)];
      const rows = qsvmKernelRows(m, states);
      rows.slice(0, 8).forEach((row, i) => {
        row.forEach((v, j) => {
          close(v, f.kernelRowFirst8[i][j], 1e-12);
        });
      });
      rows.forEach((row, i) => {
        close(qsvmDecision(m, row), f.decision[i], 1e-9);
      });
    });
  }
});

describe("Classical", () => {
  it("parity features match prepare_features", () => {
    states.forEach((s, i) => {
      prepareFeatures(s, "parity").forEach((v, k) => {
        close(v, fx.classical.features[i][k], 1e-12);
      });
    });
  });
  for (const name of ["Logistic Regression", "SVM (RBF)", "Random Forest"]) {
    it(`${name} matches sklearn on all states`, () => {
      const model = models.classical[name];
      const f = fx.classical[name];
      states.forEach((s, i) => {
        const out = classicalPredict(model, prepareFeatures(s, "parity"));
        if (f.proba) {
          close(out.probs[0], f.proba[i][0], 1e-9);
          close(out.probs[1], f.proba[i][1], 1e-9);
        } else {
          close(out.margin as number, f.decision[i], 1e-9);
        }
      });
    });
  }
});

describe("Circuit builder", () => {
  it("depth, trainable count and gate count match Qiskit over the explorer grid", () => {
    for (const c of fx.circuits) {
      const vc = buildCircuit({
        nQubits: c.nQubits,
        nFeatures: c.nFeatures,
        nLayers: c.nLayers,
        czStrategy: c.czStrategy,
        ansatz: c.ansatz,
        randomPairs: rng.randomCzPairs as RandomPairTable,
      });
      expect([
        c.nQubits,
        c.nFeatures,
        c.nLayers,
        c.czStrategy,
        c.ansatz,
        circuitDepth(vc.circuit),
        vc.nTrainable,
        vc.circuit.gates.length,
      ]).toEqual([c.nQubits, c.nFeatures, c.nLayers, c.czStrategy, c.ansatz, c.depth, c.nTrainable, c.nGates]);
    }
  });
});

describe("Encodings", () => {
  it("feature vectors, width and depth match build_encoding_circuit", () => {
    for (const e of fx.encodings) {
      const fv = encodingFeatures(e.encoding as EncodingName, e.state, e.symmetry as SymmetryMode, e.includeNimSum);
      expect(fv.length).toBe(e.features.length);
      fv.forEach((v, k) => {
        close(v, e.features[k], 1e-12);
      });
      const qc = encodingCircuit(e.encoding, e.state, e.symmetry, e.includeNimSum);
      expect([qc.nQubits, circuitDepth(qc)]).toEqual([e.nQubits, e.depth]);
    }
  });

  it("kernel matrices match quantum_kernel_matrix for every encoding × symmetry × Nim-sum", () => {
    const X = rng.qsvmPreviewStates.slice(0, 24);
    for (const k of fx.kernels) {
      const K = kernelMatrix(X, X, { encoding: k.encoding, symmetry: k.symmetry, includeNimSum: k.includeNimSum });
      K.forEach((row, i) => {
        row.forEach((v, j) => {
          close(v, k.K[i][j], 1e-12);
        });
      });
    }
  });
});
