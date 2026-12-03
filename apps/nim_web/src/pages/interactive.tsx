import { useMemo, useState } from "react";
import { BoardEditor } from "../components/Board";
import { CircuitDiagram } from "../components/CircuitDiagram";
import { Markdown } from "../components/Markdown";
import { Plot } from "../components/Plot";
import { Callout, Card, Loading, Metric, Metrics, PageHeader, Segmented, Select, Slider, Stepper, Toggle } from "../components/ui";
import { type PcaParams, useData } from "../data";
import { encodingHeatmap, kernelMatrixHeatmap, withPcaHighlight } from "../lib/charts";
import { type AnsatzName, buildCircuit, type Circuit, type CzStrategy, circuitDepth, minLayers } from "../lib/circuit";
import { type EncodingName, encodingCircuit, encodingFeatures, kernelMatrix, SYMMETRIES, type SymmetryMode } from "../lib/encoding";
import { type FeatureSet, prepareFeatures } from "../lib/models";
import { useSession } from "../store";

// ---------------------------------------------------------------------------
// Classical features
// ---------------------------------------------------------------------------

const project = (p: PcaParams, state: number[]): [number, number] => {
  const x = prepareFeatures(state, p.featureSet as FeatureSet, 7).map((v, i) => v - p.mean[i]);
  const dot = (c: number[]) => c.reduce((acc, w, i) => acc + w * x[i], 0);
  return [dot(p.components[0]), dot(p.components[1])];
};

export function ParityFeaturesPage() {
  const content = useData("content");
  const figures = useData("figures");
  const tables = useData("tables");
  const rng = useData("rng");
  const { encodingState: state, setEncodingState } = useSession();
  const pcaFig = useMemo(() => {
    if (!figures || !rng) return undefined;
    const fig = withPcaHighlight(figures.pcaGrid, [
      project(rng.pca.raw, state),
      project(rng.pca.parity, state),
      project(rng.pca.bit, state),
    ]);
    return { ...fig, layout: { ...fig.layout, height: 480, legend: { ...(fig.layout.legend ?? {}), y: -0.24 } } };
  }, [figures, rng, state]);
  // Drop the h₂ axis titles on the top row so they don't collide with the second row's subplot titles.
  const winloss = useMemo(() => {
    if (!figures) return undefined;
    const layout: Record<string, unknown> = { ...figures.winlossHeatmaps.layout, height: 600 };
    for (const k of ["xaxis", "xaxis2", "xaxis3", "xaxis4"]) layout[k] = { ...(layout[k] as object), title: { text: "" } };
    return { ...figures.winlossHeatmaps, layout };
  }, [figures]);
  if (!content || !figures || !tables || !pcaFig || !winloss) return <Loading />;
  const [h1, h2, h3] = state;
  return (
    <>
      <PageHeader title={content.pageTitles.parity_features} blurb={content.pageBlurbs.parity_features} />
      <Markdown>{content.parityFeaturesMarkdown}</Markdown>
      <h4 className="sub">
        <Markdown inline>{"Win / loss in the $(h_1, h_2)$ planes"}</Markdown>
      </h4>
      <Markdown className="caption">
        {"Same layout as Section 02: losing (Nim-sum $= 0$) in orange, winning in teal, terminal $(0,0,0)$ in grey on the $h_3=0$ panel."}
      </Markdown>
      <Plot figure={winloss} />
      <h4 className="sub">OOD train set: 2D PCA in three feature spaces</h4>
      <p className="caption">
        Matches Section 03: PCA is fit <strong>inside</strong> each feature space on the same <strong>{tables.nOodTrain}</strong> OOD
        training states; points are coloured by win/loss. The <strong>red star</strong> is the board you set below (same heaps as the
        Encoding page).
      </p>
      <Plot figure={pcaFig} />
      <Card title="Preview board">
        <p className="caption">Same heap layout as Play: stacks grow to the right. Use − and + to change each heap.</p>
        <BoardEditor state={state} onChange={setEncodingState} />
        <Markdown className="caption">{`Heaps \`(${h1}, ${h2}, ${h3})\`: Nim-sum $h_1 \\oplus h_2 \\oplus h_3 = ${h1 ^ h2 ^ h3}$.`}</Markdown>
      </Card>
      <p className="caption">
        Sweep numbers for these feature sets live on <strong>Classical baselines</strong>; quantum <strong>Encoding</strong> is separate
        from this sklearn-side engineering.
      </p>
    </>
  );
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

const ENCODING_ORDER: EncodingName[] = ["amplitude", "angle", "binary"];
const SYMMETRY_HELP =
  "none: heap order matches h₁, h₂, h₃. canonical: sort heaps ascending before encoding (all three encodings). equivariant: same heap order as none for angle/amplitude; for binary, adds extra CZ gates between heap wires.";
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

export function EncodingPage() {
  const content = useData("content");
  const { encodingState: state, setEncodingState } = useSession();
  const [encoding, setEncoding] = useState<EncodingName>("amplitude");
  const [symmetry, setSymmetry] = useState<SymmetryMode>("canonical");
  const [includeNimSum, setIncludeNimSum] = useState(true);
  const features = useMemo(() => encodingFeatures(encoding, state, symmetry, includeNimSum), [encoding, state, symmetry, includeNimSum]);
  const circuit = useMemo(() => encodingCircuit(encoding, state, symmetry, includeNimSum), [encoding, state, symmetry, includeNimSum]);
  if (!content) return <Loading />;
  const fvNote =
    encoding === "binary"
      ? "Values are **heap bits then Nim-sum register bits** in {0,1} (same order as VQC binary features)."
      : "Values are **radians** (angle) or **normalised amplitudes** (amplitude).";
  const heat = encodingHeatmap([features], [`(${state.join(", ")})`]);
  heat.layout = { ...heat.layout, height: 170, yaxis: { showticklabels: false, title: { text: "" } } };
  return (
    <>
      <PageHeader title={content.pageTitles.encoding} blurb={content.pageBlurbs.encoding} />
      <Segmented label="Encoding" value={encoding} options={ENCODING_ORDER} onChange={setEncoding} format={cap} />
      <h2 className="section-title">
        How <strong>{encoding}</strong> encoding works
      </h2>
      <Markdown>{content.encodingExplanations[encoding]}</Markdown>
      <Card>
        <p className="caption">
          Heaps, symmetry, and <strong>Include Nim-sum</strong> change the <strong>feature vector</strong> and <strong>circuit</strong>{" "}
          below (same toggle as the VQC/QSVM sweeps).
        </p>
        <div className="controls-row">
          {state.map((h, i) => (
            <Stepper
              key={i}
              label={`h${"₁₂₃"[i]}`}
              value={h}
              min={0}
              max={7}
              onChange={(v) => setEncodingState(state.map((x, j) => (j === i ? v : x)))}
            />
          ))}
          <Select label="Symmetry" value={symmetry} options={SYMMETRIES} onChange={setSymmetry} help={SYMMETRY_HELP} />
        </div>
        <Toggle
          label="Include Nim-sum in encoding"
          checked={includeNimSum}
          onChange={setIncludeNimSum}
          help="Same ablation as Parts 05/06: with Nim-sum off, angle and amplitude use three heap channels only; binary leaves the Nim-sum register in |0⟩."
        />
      </Card>
      <div className="split">
        <div className="stack">
          <Markdown>
            {`**Feature vector**: ${features.length} value(s) for state \`(${state.join(", ")})\` · encoding \`${encoding}\` · symmetry \`${symmetry}\` · Nim-sum **${includeNimSum ? "on" : "off"}**. ${fvNote}`}
          </Markdown>
          <Plot figure={heat} />
          <p className="caption">
            Circuit uses <strong>{circuit.nQubits} qubits</strong> with depth <strong>{circuitDepth(circuit)}</strong>.
          </p>
        </div>
        <div className="stack">
          <h4 className="sub">Encoding circuit</h4>
          <CircuitDiagram circuit={circuit} fold={22} label={`${cap(encoding)} encoding circuit`} />
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// VQC architecture
// ---------------------------------------------------------------------------

const ANSATZ_LABELS: Record<AnsatzName, string> = { basic_block: "Basic block", ry_rz: "RY–RZ" };
const CZ_LABELS: Record<CzStrategy, string> = { linear: "Linear chain", all: "All pairs", random: "Random pairs" };
const BITS_PER_HEAP = 3;

function part05Dims(encoding: EncodingName, includeNimSum: boolean): [number, number, number] {
  if (encoding === "angle") {
    const n = includeNimSum ? 4 : 3;
    return [n, n, Math.max(2, 2 * Math.ceil(n / n) - 1)];
  }
  if (encoding === "amplitude") return [2, 4, Math.max(4, Math.max(2, 2 * Math.ceil(4 / 2) - 1))];
  const n = 4 * BITS_PER_HEAP;
  return [n, n, Math.max(2, 2 * Math.ceil(n / n) - 1)];
}

const ansatzSlot = (ansatz: AnsatzName): Circuit => ({
  nQubits: 1,
  gates:
    ansatz === "basic_block"
      ? [
          { op: "rx", qubits: [0], angle: { kind: "const", value: Math.PI / 2, label: "π/2" } },
          { op: "rz", qubits: [0], angle: { kind: "const", value: 0, label: "θ" } },
          { op: "rx", qubits: [0], angle: { kind: "const", value: Math.PI / 2, label: "π/2" } },
        ]
      : [
          { op: "ry", qubits: [0], angle: { kind: "const", value: 0, label: "θ" } },
          { op: "rz", qubits: [0], angle: { kind: "const", value: 0, label: "θ" } },
        ],
});

export function VqcPage() {
  const content = useData("content");
  const rng = useData("rng");
  const [presetEnc, setPresetEnc] = useState<EncodingName>("angle");
  const [presetNs, setPresetNs] = useState(true);
  const [nFeatures, setNFeatures] = useState(4);
  const [ansatz, setAnsatz] = useState<AnsatzName>("basic_block");
  const [cz, setCz] = useState<CzStrategy>("linear");
  const [nQubits, setNQubits] = useState(3);
  const [layersRaw, setLayers] = useState(4);
  const min = Math.max(2, minLayers(nQubits, nFeatures));
  const nLayers = Math.max(layersRaw, min);
  const maxLayers = Math.max(10, min);

  const vqc = useMemo(
    () => (rng ? buildCircuit({ nQubits, nFeatures, nLayers, czStrategy: cz, ansatz, randomPairs: rng.randomCzPairs }) : undefined),
    [rng, nQubits, nFeatures, nLayers, cz, ansatz],
  );
  if (!content || !vqc) return <Loading />;
  const pairs0 = vqc.czPairsPerLayer[0] ?? [];
  const czLayer: Circuit = { nQubits, gates: pairs0.map(([a, b]) => ({ op: "cz", qubits: [a, b] })) };

  return (
    <>
      <PageHeader title={content.pageTitles.vqc} blurb={content.pageBlurbs.vqc} />
      <Card title="Live circuit build">
        <p className="caption">
          Everything here goes straight into the circuit builder and the diagram below. <strong>Play</strong> loads trained checkpoints (
          <code>config_id</code>, <code>n_features</code>, encoding, <code>include_nim_sum</code>); they need not match the exploratory
          settings here.
        </p>
        <h4 className="sub">Section 05 preset (encoding × Nim-sum)</h4>
        <div className="controls-row align-end">
          <Select label="Encoding" value={presetEnc} options={["angle", "amplitude", "binary"] as EncodingName[]} onChange={setPresetEnc} />
          <Toggle label="Include Nim-sum" checked={presetNs} onChange={setPresetNs} />
          <button
            type="button"
            className="btn primary"
            onClick={() => {
              const [nq, nf, ml] = part05Dims(presetEnc, presetNs);
              setNQubits(nq);
              setNFeatures(nf);
              setLayers((l) => Math.max(ml, l));
            }}
          >
            Apply preset to qubits / features / min layers
          </button>
        </div>
        <p className="caption">
          Angle: <strong>3</strong> qubits / features when Nim-sum is off, <strong>4</strong> when on. Amplitude: <strong>2</strong> qubits,{" "}
          <strong>4</strong> features. Binary: <strong>12</strong> qubits / features (<code>4×{BITS_PER_HEAP}</code> bits including the
          Nim-sum register).
        </p>
        <Slider label="Number of features" value={nFeatures} min={2} max={16} onChange={setNFeatures} />
        <p>
          <strong>Ansatz</strong> and <strong>CZ strategy</strong> set the parameter-layer rotations and which wires get CZ entanglement
          after each block.
        </p>
        <div className="two-col">
          <Select
            label="Ansatz"
            value={ansatz}
            options={["basic_block", "ry_rz"] as AnsatzName[]}
            onChange={setAnsatz}
            format={(a) => ANSATZ_LABELS[a]}
          />
          <Select
            label="CZ strategy"
            value={cz}
            options={["linear", "all", "random"] as CzStrategy[]}
            onChange={setCz}
            format={(c) => CZ_LABELS[c]}
          />
        </div>
      </Card>

      <h4 className="sub">Live circuit</h4>
      <div className="split wide-left">
        <CircuitDiagram circuit={vqc.circuit} fold={22} label="Variational classifier circuit" />
        <div className="stack">
          <Stepper
            label="Qubits"
            value={nQubits}
            min={2}
            max={12}
            onChange={setNQubits}
            help="Circuit width (Section 05 uses up to 12 for binary encoding)."
          />
          <Stepper
            label="Layers"
            value={nLayers}
            min={min}
            max={maxLayers}
            onChange={setLayers}
            help="Alternating feature / parameter blocks. Minimum rises with feature count so every feature angle appears in the circuit."
          />
          <Metrics>
            <Metric label="Circuit depth" value={circuitDepth(vqc.circuit)} />
            <Metric label="Trainable θ" value={vqc.nTrainable} />
          </Metrics>
          <Markdown className="caption">
            {
              "Even-indexed layers are **feature** layers (data angles, shown as `x[k]`); odd-indexed layers are **parameter** layers (trainable $\\boldsymbol{\\theta}$, shown as `w[k]`). Ansatz and CZ strategy are explained below."
            }
          </Markdown>
        </div>
      </div>

      <h2 className="section-title">
        <code>{ansatz}</code> ansatz
      </h2>
      <div className="split explain">
        <Markdown>{content.ansatzExplanations[ansatz]}</Markdown>
        <div>
          <p className="caption">Single-qubit slot (feature or trainable angle)</p>
          <CircuitDiagram circuit={ansatzSlot(ansatz)} label="Ansatz slot" />
        </div>
      </div>
      <h2 className="section-title">
        <code>{cz}</code> CZ strategy
      </h2>
      <div className="split explain">
        <Markdown>{content.czStrategyExplanations[cz]}</Markdown>
        <div>
          <p className="caption">
            CZ layer on <strong>{nQubits}</strong> qubits (first entangling block in the live circuit)
          </p>
          <CircuitDiagram circuit={czLayer} label="First CZ layer" />
        </div>
      </div>
      <Card title="Measurement → class label">
        <Markdown>{content.vqcReadoutMarkdown}</Markdown>
      </Card>
    </>
  );
}

// ---------------------------------------------------------------------------
// QSVM architecture
// ---------------------------------------------------------------------------

const QSVM_ENCODING_HINT: Record<EncodingName, string> = {
  angle: "**Angle:** each heap maps to a data angle $\\theta_i = h_i\\pi/M$; the encoding is a product of single-qubit **RY** rotations.",
  amplitude:
    "**Amplitude:** normalised heap components (and optionally Nim-sum) are loaded as **computational-basis amplitudes** on $\\lceil\\log_2|\\mathbf{v}|\\rceil$ qubits.",
  binary:
    "**Binary:** each heap is written as bits; **X** flips 1-bits and **CZ** wires tie heaps together; the Nim-sum register can stay in $|0\\rangle$ or encode the XOR heap pattern.",
};
const QSVM_SYMMETRY_HINT: Record<SymmetryMode, string> = {
  none: "**Symmetry none:** heaps are encoded in the order sampled.",
  canonical: "**Symmetry canonical:** heaps are **sorted ascending** before the encoding circuit (removes trivial reorderings).",
  equivariant:
    "**Symmetry equivariant:** the circuit treats heap labels in a permutation-aware way (see Encoding page for the binary map).",
};
const KERNEL_MAX_N = 150;

export function QsvmPage() {
  const content = useData("content");
  const rng = useData("rng");
  const [encoding, setEncoding] = useState<EncodingName>("amplitude");
  const [symmetry, setSymmetry] = useState<SymmetryMode>("canonical");
  const [includeNimSum, setIncludeNimSum] = useState(true);
  const [n, setN] = useState(20);
  const result = useMemo(() => {
    if (!rng) return undefined;
    const X = rng.qsvmPreviewStates.slice(0, n);
    const t0 = performance.now();
    const K = kernelMatrix(X, X, { encoding, symmetry, includeNimSum });
    return { X, K, ms: performance.now() - t0 };
  }, [rng, encoding, symmetry, includeNimSum, n]);
  const fig = useMemo(
    () =>
      result &&
      kernelMatrixHeatmap(result.K, result.X, `K(${encoding}, sym=${symmetry}, nim_sum=${includeNimSum ? "True" : "False"}): ${n}×${n}`),
    [result, encoding, symmetry, includeNimSum, n],
  );
  if (!content || !rng || !result || !fig) return <Loading />;
  const { K } = result;
  let min = Infinity,
    sum = 0,
    count = 0;
  K.forEach((row, i) => {
    row.forEach((v, j) => {
      min = Math.min(min, v);
      if (i !== j) {
        sum += v;
        count++;
      }
    });
  });
  const nStates = rng.qsvmPreviewStates.length;
  return (
    <>
      <PageHeader title={content.pageTitles.qsvm} blurb={content.pageBlurbs.qsvm} />
      <Card title="Kernel preview">
        <p className="caption">
          Choose <strong>encoding</strong>, <strong>symmetry</strong>, <strong>Nim-sum</strong>, and <strong>N</strong> (number of Nim
          boards in the kernel). Boards come from a fixed random order of all {nStates} legal states, so growing N keeps the same prefix.
        </p>
        <div className="two-col">
          <Select label="Encoding" value={encoding} options={content.demoEncodings as EncodingName[]} onChange={setEncoding} />
          <Select label="Symmetry" value={symmetry} options={SYMMETRIES} onChange={setSymmetry} />
        </div>
        <Toggle
          label="Include Nim-sum in encoding"
          checked={includeNimSum}
          onChange={setIncludeNimSum}
          help="Same ablation as Section 06 (include_nim_sum in workflow rows)."
        />
        <Slider
          label="Sample size N"
          value={n}
          min={6}
          max={KERNEL_MAX_N}
          onChange={setN}
          help={`N×N kernel on the first N boards in a fixed permutation of all ${nStates} legal k=3, M=7 states.`}
        />
        <Markdown>{`${QSVM_ENCODING_HINT[encoding]} ${QSVM_SYMMETRY_HINT[symmetry]}`}</Markdown>
        {!includeNimSum && (
          <Markdown className="caption">
            {
              "**Nim-sum off:** angle uses **3** qubits; amplitude uses **3** normalised heaps (padded to 4 amplitudes on **2** qubits); binary leaves the Nim-sum register in $|0\\rangle$."
            }
          </Markdown>
        )}
      </Card>
      <div className="split wide-left">
        <div>
          <Plot figure={fig} />
          <p className="caption">
            {n <= 48
              ? "Axes are #0 … #N−1 along the fixed permutation. Hover a cell for both heap triples, Nim-sum (bitwise XOR of heaps), W/L for the player to move, and k."
              : n <= 56
                ? "Axes show #0 … #N−1. Hover shows k only (full heap tooltips return when N ≤ 48)."
                : `Tick labels hidden at this size; axes are still row/column index 0 … ${n - 1}. Hover shows k and indices only.`}
          </p>
        </div>
        <div className="stack">
          <h4 className="sub">How to read it</h4>
          <p>
            Each cell is <code>|⟨ψ(x)|ψ(x')⟩|²</code>: the squared state overlap between two encoded Nim positions. The diagonal is 1 by
            construction. Brighter off-diagonal blocks indicate states the encoding treats as similar.
          </p>
          <Metrics>
            <Metric label="Min k" value={min.toFixed(2)} />
            <Metric label="Mean k (off-diag)" value={(sum / count).toFixed(2)} />
            <Metric label="Computed in" value={`${result.ms.toFixed(1)} ms`} />
          </Metrics>
          <Markdown className="caption">
            {
              "A pure block-diagonal matrix is useless (every state looks unique). A fully bright matrix is also useless (every state looks the same). The useful regime is in between: structured similarity. Workflow sweeps also vary $C$, symmetry, and shot vs statevector estimators; this page uses **exact_statevector** only, computed in your browser."
            }
          </Markdown>
          {encoding === "binary" && (
            <Callout>
              Binary encoding produces basis states (CZ only adds a phase), so two boards overlap only when their encoded bits are
              identical.
            </Callout>
          )}
        </div>
      </div>
    </>
  );
}
