/**
 * Small complex statevector simulator for the gate set in `circuit.ts`.
 * Qubit q is bit q of the basis index (Qiskit little-endian order).
 */

import type { Angle, Circuit } from "./circuit";

export interface Bindings {
  features: ArrayLike<number>;
  params: ArrayLike<number>;
}

export function resolveAngle(angle: Angle, b?: Bindings): number {
  if (angle.kind === "const") return angle.value;
  if (!b) throw new Error("Unbound circuit parameter");
  return angle.kind === "feature" ? b.features[angle.index] : b.params[angle.index];
}

export class Statevector {
  readonly nQubits: number;
  re: Float64Array;
  im: Float64Array;

  constructor(nQubits: number) {
    this.nQubits = nQubits;
    this.re = new Float64Array(1 << nQubits);
    this.im = new Float64Array(1 << nQubits);
    this.re[0] = 1;
  }

  /** Apply a 2×2 unitary [[a, b], [c, d]] (complex entries as [re, im]) to qubit q. */
  private apply1(q: number, a: [number, number], b: [number, number], c: [number, number], d: [number, number]) {
    const { re, im } = this;
    const bit = 1 << q;
    for (let i = 0; i < re.length; i++) {
      if (i & bit) continue;
      const j = i | bit;
      const r0 = re[i],
        i0 = im[i],
        r1 = re[j],
        i1 = im[j];
      re[i] = a[0] * r0 - a[1] * i0 + b[0] * r1 - b[1] * i1;
      im[i] = a[0] * i0 + a[1] * r0 + b[0] * i1 + b[1] * r1;
      re[j] = c[0] * r0 - c[1] * i0 + d[0] * r1 - d[1] * i1;
      im[j] = c[0] * i0 + c[1] * r0 + d[0] * i1 + d[1] * r1;
    }
  }

  rx(q: number, t: number) {
    const c = Math.cos(t / 2),
      s = Math.sin(t / 2);
    this.apply1(q, [c, 0], [0, -s], [0, -s], [c, 0]);
  }

  ry(q: number, t: number) {
    const c = Math.cos(t / 2),
      s = Math.sin(t / 2);
    this.apply1(q, [c, 0], [-s, 0], [s, 0], [c, 0]);
  }

  rz(q: number, t: number) {
    const c = Math.cos(t / 2),
      s = Math.sin(t / 2);
    this.apply1(q, [c, -s], [0, 0], [0, 0], [c, s]);
  }

  x(q: number) {
    this.apply1(q, [0, 0], [1, 0], [1, 0], [0, 0]);
  }

  cz(a: number, b: number) {
    const mask = (1 << a) | (1 << b);
    for (let i = 0; i < this.re.length; i++) {
      if ((i & mask) === mask) {
        this.re[i] = -this.re[i];
        this.im[i] = -this.im[i];
      }
    }
  }

  /** Load real amplitudes on the given qubits (only used from |0…0⟩, like Qiskit `initialize`). */
  init(qubits: number[], amplitudes: number[]) {
    if (qubits.length !== this.nQubits || qubits.some((q, i) => q !== i)) {
      throw new Error("init is only supported on the full register in order");
    }
    this.re.fill(0);
    this.im.fill(0);
    amplitudes.forEach((a, i) => {
      this.re[i] = a;
    });
  }

  probabilities(): Float64Array {
    const p = new Float64Array(this.re.length);
    for (let i = 0; i < p.length; i++) p[i] = this.re[i] ** 2 + this.im[i] ** 2;
    return p;
  }
}

export function simulate(circuit: Circuit, bindings?: Bindings): Statevector {
  const sv = new Statevector(circuit.nQubits);
  for (const g of circuit.gates) {
    switch (g.op) {
      case "rx":
        sv.rx(g.qubits[0], resolveAngle(g.angle, bindings));
        break;
      case "ry":
        sv.ry(g.qubits[0], resolveAngle(g.angle, bindings));
        break;
      case "rz":
        sv.rz(g.qubits[0], resolveAngle(g.angle, bindings));
        break;
      case "x":
        sv.x(g.qubits[0]);
        break;
      case "cz":
        sv.cz(g.qubits[0], g.qubits[1]);
        break;
      case "init":
        sv.init(g.qubits, g.amplitudes);
        break;
      case "barrier":
      case "measure":
        break;
    }
  }
  return sv;
}

/** |⟨a|b⟩|² for two statevectors of equal width. */
export function fidelity(a: Statevector, b: Statevector): number {
  let re = 0,
    im = 0;
  for (let i = 0; i < a.re.length; i++) {
    re += a.re[i] * b.re[i] + a.im[i] * b.im[i];
    im += a.re[i] * b.im[i] - a.im[i] * b.re[i];
  }
  return re * re + im * im;
}
