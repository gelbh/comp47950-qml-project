/** Normal-play Nim: state = heap sizes, move = [heapIndex, amount]. Mirrors `qml_project.nim.game`. */

export type NimState = readonly number[];
export type NimMove = readonly [number, number];

export const nimSum = (state: NimState): number => state.reduce((acc, h) => acc ^ h, 0);

export const isTerminal = (state: NimState): boolean => state.every((h) => h === 0);

export const isWinning = (state: NimState): boolean => nimSum(state) !== 0;

/** Every legal move, sorted by (heap, amount) like the Python version. */
export function legalMoves(state: NimState): NimMove[] {
  const moves: NimMove[] = [];
  state.forEach((h, i) => {
    for (let amount = 1; amount <= h; amount++) moves.push([i, amount]);
  });
  return moves;
}

export function applyMove(state: NimState, [heap, amount]: NimMove): number[] {
  if (heap < 0 || heap >= state.length) throw new Error(`Invalid heap index ${heap}`);
  if (amount < 1 || amount > state[heap]) throw new Error(`Cannot remove ${amount} from heap ${heap}`);
  const next = [...state];
  next[heap] -= amount;
  return next;
}

/** Moves that leave Nim-sum 0. Empty for losing (or terminal) positions. */
export function zeroingMoves(state: NimState): NimMove[] {
  const ns = nimSum(state);
  if (ns === 0) return [];
  const out: NimMove[] = [];
  state.forEach((h, i) => {
    const target = h ^ ns;
    if (target < h) out.push([i, h - target]);
  });
  return out;
}

export const sameMove = (a: NimMove, b: NimMove): boolean => a[0] === b[0] && a[1] === b[1];

export const isOptimalMove = (state: NimState, move: NimMove): boolean => zeroingMoves(state).some((m) => sameMove(m, move));

export const moveLabel = ([heap, amount]: NimMove): string => `heap ${heap + 1}: −${amount}`;

export const stateLabel = (state: NimState): string => `(${state.join(", ")})`;

/** All non-terminal states with `k` heaps of size 0..M (511 for k=3, M=7). */
export function enumerateStates(k = 3, M = 7): number[][] {
  const out: number[][] = [];
  const total = (M + 1) ** k;
  for (let code = 0; code < total; code++) {
    const s: number[] = [];
    let c = code;
    for (let i = 0; i < k; i++) {
      s.unshift(c % (M + 1));
      c = Math.floor(c / (M + 1));
    }
    if (!s.every((h) => h === 0)) out.push(s);
  }
  return out;
}

/** Bits of each heap plus the XOR row, most-significant bit first. */
export function nimSumTable(state: NimState, nBits?: number) {
  const max = Math.max(0, ...state);
  const bits = nBits ?? Math.max(1, max > 0 ? Math.ceil(Math.log2(max + 1)) : 1);
  const cols = Array.from({ length: bits }, (_, i) => bits - 1 - i);
  const row = (h: number) => cols.map((b) => (h >> b) & 1);
  const ns = nimSum(state);
  return {
    columns: ["heap", ...cols.map((b) => `bit ${b}`)],
    rows: [...state.map((h, i) => [`h${i + 1} = ${h}`, ...row(h)]), [`XOR = ${ns}`, ...row(ns)]],
  };
}

export const defaultBitWidth = (state: NimState): number =>
  Math.max(3, state.some((h) => h > 0) ? Math.ceil(Math.log2(Math.max(...state) + 1)) : 1);
