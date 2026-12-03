/**
 * Per-turn explanations: score every legal move with each pipeline and keep the
 * intermediate artefacts for the panel. Mirrors `apps/nim_demo/engine.py`.
 */

import type { VariationalClassifier } from "./circuit";
import {
  type ClassicalModel,
  classicalPredict,
  classProbsFromBitstrings,
  mulberry32,
  prepareFeatures,
  type QsvmModel,
  qsvmDecision,
  qsvmKernelRows,
  sampleFrequencies,
  type VqcModel,
  vqcBitstringProbs,
  vqcClassifier,
  vqcFeatures,
  zExpectation,
} from "./models";
import { applyMove, isTerminal, legalMoves, type NimMove, type NimState, nimSum, zeroingMoves } from "./nim";

export type Pipeline = "VQC" | "QSVM" | "Classical";
export const PIPELINES: Pipeline[] = ["VQC", "QSVM", "Classical"];

export interface CandidateScores {
  moves: NimMove[];
  resultingStates: number[][];
  score: number[];
  bestIndex: number;
  bestMove: NimMove;
}

export interface VqcExplanation {
  kind: "VQC";
  scores: CandidateScores;
  classProbs: number[][];
  exactClassProbs: number[][];
  features: number[][];
  zExpectations: number[];
  model: VqcModel;
  classifier: VariationalClassifier;
  shots: number;
}

export interface QsvmExplanation {
  kind: "QSVM";
  scores: CandidateScores;
  kernelRows: number[][];
  decisionValues: number[];
  model: QsvmModel;
}

export interface ClassicalExplanation {
  kind: "Classical";
  scores: CandidateScores;
  probabilities: number[][];
  features: number[][];
  model: ClassicalModel;
}

export type Explanation = VqcExplanation | QsvmExplanation | ClassicalExplanation;

export interface OptimalInfo {
  nimSum: number;
  winning: boolean;
  /** Every move that zeroes the Nim-sum (any of them is optimal). */
  zeroing: NimMove[];
}

export interface TurnExplanation {
  state: number[];
  optimal: OptimalInfo;
  vqc?: VqcExplanation;
  qsvm?: QsvmExplanation;
  classical?: ClassicalExplanation;
  timingsMs: Partial<Record<Pipeline, number>>;
}

/** First index of the maximum, like `np.argmax`. */
export const argmax = (xs: number[]): number => xs.reduce((best, v, i) => (v > xs[best] ? i : best), 0);

function candidates(state: NimState) {
  const moves = legalMoves(state);
  return { moves, resulting: moves.map((m) => applyMove(state, m)) };
}

function scoresFrom(moves: NimMove[], resultingStates: number[][], score: number[]): CandidateScores {
  const bestIndex = argmax(score);
  return { moves, resultingStates, score, bestIndex, bestMove: moves[bestIndex] };
}

/** Stable 32-bit seed for a board, so shot noise is reproducible per position. */
const stateSeed = (state: NimState, extra: number) => state.reduce((acc, h) => Math.imul(acc ^ h, 0x01000193) >>> 0, 0x811c9dc5 ^ extra);

export function explainVqc(state: NimState, model: VqcModel, shots: number): VqcExplanation {
  const { moves, resulting } = candidates(state);
  const rand = mulberry32(stateSeed(state, model.trainSize * 7919 + shots));
  const features = resulting.map((s) => vqcFeatures(model, s));
  const exactClassProbs: number[][] = [];
  const classProbs: number[][] = [];
  const zExpectations: number[] = [];
  for (const s of resulting) {
    const exact = vqcBitstringProbs(model, s);
    const sampled = sampleFrequencies(exact, shots, rand);
    exactClassProbs.push(classProbsFromBitstrings(exact, model.nQubits, model.nClasses));
    classProbs.push(classProbsFromBitstrings(sampled, model.nQubits, model.nClasses));
    zExpectations.push(zExpectation(sampled, 0));
  }
  // Resulting state is what the opponent faces: score = p(class 0 = losing).
  const score = classProbs.map((p) => p[0]);
  return {
    kind: "VQC",
    scores: scoresFrom(moves, resulting, score),
    classProbs,
    exactClassProbs,
    features,
    zExpectations,
    model,
    classifier: vqcClassifier(model),
    shots,
  };
}

export function explainQsvm(state: NimState, model: QsvmModel): QsvmExplanation {
  const { moves, resulting } = candidates(state);
  const kernelRows = qsvmKernelRows(model, resulting);
  const decisionValues = kernelRows.map((row) => qsvmDecision(model, row));
  // Negative margin = predicted losing for the opponent, so flip the sign.
  return {
    kind: "QSVM",
    scores: scoresFrom(
      moves,
      resulting,
      decisionValues.map((d) => -d),
    ),
    kernelRows,
    decisionValues,
    model,
  };
}

export function explainClassical(state: NimState, model: ClassicalModel): ClassicalExplanation {
  const { moves, resulting } = candidates(state);
  const features = resulting.map((s) => prepareFeatures(s, model.featureSet, model.M));
  const outs = features.map((f) => classicalPredict(model, f));
  const score = outs.map((o) => (o.margin !== undefined ? -o.margin : o.probs[0]));
  return {
    kind: "Classical",
    scores: scoresFrom(moves, resulting, score),
    probabilities: outs.map((o) => [...o.probs]),
    features,
    model,
  };
}

export function optimalInfo(state: NimState): OptimalInfo {
  const ns = nimSum(state);
  return { nimSum: ns, winning: ns !== 0 && !isTerminal(state), zeroing: zeroingMoves(state) };
}

export interface VariantModels {
  vqc?: VqcModel;
  qsvm?: QsvmModel;
  classical?: ClassicalModel;
  shots: number;
}

const timed = <T>(fn: () => T): [T, number] => {
  const t0 = performance.now();
  const out = fn();
  return [out, performance.now() - t0];
};

export function buildTurn(state: NimState, v: VariantModels): TurnExplanation {
  const turn: TurnExplanation = { state: [...state], optimal: optimalInfo(state), timingsMs: {} };
  if (isTerminal(state)) return turn;
  if (v.vqc) [turn.vqc, turn.timingsMs.VQC] = timed(() => explainVqc(state, v.vqc as VqcModel, v.shots));
  if (v.qsvm) [turn.qsvm, turn.timingsMs.QSVM] = timed(() => explainQsvm(state, v.qsvm as QsvmModel));
  if (v.classical) [turn.classical, turn.timingsMs.Classical] = timed(() => explainClassical(state, v.classical as ClassicalModel));
  return turn;
}

export const explanationFor = (turn: TurnExplanation, p: Pipeline): Explanation | undefined =>
  p === "VQC" ? turn.vqc : p === "QSVM" ? turn.qsvm : turn.classical;
