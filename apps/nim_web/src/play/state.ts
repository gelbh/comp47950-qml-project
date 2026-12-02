/** Play page state: settings, game record, slot labels. Mirrors `play_session.py` / `play_turns.py`. */

import { buildTurn, explanationFor, type Pipeline, type TurnExplanation } from "../lib/engine";
import type { ModelBundle } from "../lib/models";
import { applyMove, isOptimalMove, isTerminal, legalMoves, type NimMove } from "../lib/nim";

export const STARTING_PRESETS: { label: string; state: number[] | null }[] = [
  { label: "(1, 3, 5) — classic", state: [1, 3, 5] },
  { label: "(2, 3, 4) — balanced", state: [2, 3, 4] },
  { label: "(1, 2, 3) — short demo", state: [1, 2, 3] },
  { label: "(3, 4, 5) — edge of training", state: [3, 4, 5] },
  { label: "(3, 5, 7) — OOD", state: [3, 5, 7] },
  { label: "Random (heaps 1..5)", state: null },
];

export const CLASSICAL_CHOICES = ["Logistic Regression", "SVM (RBF)", "Random Forest"] as const;
export type ClassicalName = (typeof CLASSICAL_CHOICES)[number];
export const CLASSICAL_SHORT: Record<ClassicalName, string> = { "Logistic Regression": "LR", "SVM (RBF)": "SVM", "Random Forest": "RF" };

export const MODES = ["You vs Model", "Model vs Model"] as const;
export type Mode = (typeof MODES)[number];
export type Slot = "human" | "opp" | "a" | "b";

export interface Variant {
  vqcSize: number;
  qsvmSize: number;
  classicalName: ClassicalName;
  shots: number;
}

export interface Settings {
  mode: Mode;
  opponent: Pipeline;
  modelA: Pipeline;
  modelB: Pipeline;
  variants: Record<"opp" | "a" | "b", Variant>;
  startingPreset: string;
  humanFirst: boolean;
  aFirst: boolean;
  autoPlay: boolean;
  moveDelay: number;
}

export interface MoveLogEntry {
  turn: number;
  slot: Slot;
  label: string;
  stateBefore: number[];
  move: NimMove;
  stateAfter: number[];
}

export interface AgreementEntry {
  turn: number;
  pipeline: string;
  picked: NimMove;
  agree: boolean;
  state: number[];
  wasWinning: boolean;
}

export interface Game {
  state: number[];
  initialState: number[];
  turnNumber: number;
  turnIndex: number;
  players: [Slot, Slot];
  winner: Slot | null;
  moveLog: MoveLogEntry[];
  agreement: AgreementEntry[];
}

export function defaultVariant(models: ModelBundle): Variant {
  return {
    vqcSize: models.vqc[0]?.trainSize ?? 0,
    qsvmSize: models.qsvm[0]?.trainSize ?? 0,
    classicalName: "Logistic Regression",
    shots: 512,
  };
}

export function defaultSettings(models: ModelBundle): Settings {
  return {
    mode: "You vs Model",
    opponent: "VQC",
    modelA: "VQC",
    modelB: "QSVM",
    variants: { opp: defaultVariant(models), a: defaultVariant(models), b: defaultVariant(models) },
    startingPreset: STARTING_PRESETS[0].label,
    humanFirst: true,
    aFirst: true,
    autoPlay: true,
    moveDelay: 3,
  };
}

export function newGame(settings: Settings): Game {
  const preset = STARTING_PRESETS.find((p) => p.label === settings.startingPreset);
  const start = preset?.state ?? Array.from({ length: 3 }, () => 1 + Math.floor(Math.random() * 5));
  const players: [Slot, Slot] =
    settings.mode === "You vs Model"
      ? settings.humanFirst
        ? ["human", "opp"]
        : ["opp", "human"]
      : settings.aFirst
        ? ["a", "b"]
        : ["b", "a"];
  return { state: [...start], initialState: [...start], turnNumber: 0, turnIndex: 0, players, winner: null, moveLog: [], agreement: [] };
}

export function slotPipeline(settings: Settings, slot: Slot): Pipeline | null {
  if (slot === "human") return null;
  if (slot === "opp") return settings.opponent;
  return slot === "a" ? settings.modelA : settings.modelB;
}

export const slotVariant = (settings: Settings, slot: Slot): Variant => settings.variants[slot === "human" ? "opp" : slot];

export function slotLabel(settings: Settings, slot: Slot): string {
  if (slot === "human") return "You";
  const pipeline = slotPipeline(settings, slot);
  const v = slotVariant(settings, slot);
  const tag = settings.mode === "Model vs Model" ? `${slot.toUpperCase()}: ` : "";
  if (pipeline === "VQC") return `${tag}VQC (n = ${v.vqcSize})`;
  if (pipeline === "QSVM") return `${tag}QSVM (n = ${v.qsvmSize})`;
  return `${tag}${CLASSICAL_SHORT[v.classicalName]}`;
}

export const currentSlot = (game: Game): Slot => game.players[game.turnIndex % 2];

/** Slot whose reasoning the right-hand panel shows. */
export function panelSlot(settings: Settings, game: Game): Slot {
  if (settings.mode === "You vs Model") return "opp";
  const cur = currentSlot(game);
  if (cur !== "human") return cur;
  return game.moveLog.at(-1)?.slot ?? game.players[0];
}

// ---------------------------------------------------------------------------
// Turn cache (all three pipelines for one board + variant)
// ---------------------------------------------------------------------------

const turnCache = new Map<string, TurnExplanation>();

export function turnFor(models: ModelBundle, state: number[], v: Variant): TurnExplanation {
  const key = `${state.join(",")}|${v.vqcSize}|${v.qsvmSize}|${v.classicalName}|${v.shots}`;
  let turn = turnCache.get(key);
  if (!turn) {
    turn = buildTurn(state, {
      vqc: models.vqc.find((m) => m.trainSize === v.vqcSize),
      qsvm: models.qsvm.find((m) => m.trainSize === v.qsvmSize),
      classical: models.classical[v.classicalName],
      shots: v.shots,
    });
    turnCache.set(key, turn);
  }
  return turn;
}

export function pickSlotMove(models: ModelBundle, settings: Settings, slot: Slot, state: number[]): NimMove {
  const pipeline = slotPipeline(settings, slot);
  const exp = pipeline ? explanationFor(turnFor(models, state, slotVariant(settings, slot)), pipeline) : undefined;
  return exp?.scores.bestMove ?? legalMoves(state)[0];
}

function agreementFor(models: ModelBundle, settings: Settings, state: number[], turn: number): AgreementEntry[] {
  if (isTerminal(state)) return [];
  const rows: AgreementEntry[] = [];
  const add = (label: string, t: TurnExplanation, p: Pipeline) => {
    const exp = explanationFor(t, p);
    if (!exp) return;
    const picked = exp.scores.bestMove;
    rows.push({ turn, pipeline: label, picked, agree: isOptimalMove(state, picked), state, wasWinning: t.optimal.winning });
  };
  if (settings.mode === "You vs Model") {
    const t = turnFor(models, state, settings.variants.opp);
    for (const p of ["VQC", "QSVM", "Classical"] as Pipeline[]) add(p, t, p);
  } else {
    for (const slot of ["a", "b"] as const) {
      const p = slotPipeline(settings, slot);
      if (p) add(slotLabel(settings, slot), turnFor(models, state, settings.variants[slot]), p);
    }
  }
  return rows;
}

export function playMove(models: ModelBundle, settings: Settings, game: Game, move: NimMove, slot: Slot): Game {
  const before = game.state;
  const turn = game.turnNumber + 1;
  const after = applyMove(before, move);
  const done = isTerminal(after);
  return {
    ...game,
    state: after,
    turnNumber: turn,
    turnIndex: done ? game.turnIndex : (game.turnIndex + 1) % 2,
    winner: done ? slot : null,
    agreement: [...game.agreement, ...agreementFor(models, settings, before, turn)],
    moveLog: [...game.moveLog, { turn, slot, label: slotLabel(settings, slot), stateBefore: before, move, stateAfter: after }],
  };
}
