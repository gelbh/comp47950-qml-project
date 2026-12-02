import { useMemo, useState } from "react";
import { Board } from "../components/Board";
import { Markdown } from "../components/Markdown";
import { Plot } from "../components/Plot";
import { Callout, Card, DataTable, Expander, Loading, Metric, Metrics, PageHeader, Select, Slider } from "../components/ui";
import { useData } from "../data";
import { classBalanceBar } from "../lib/charts";
import { defaultBitWidth, enumerateStates, isTerminal, isWinning, moveLabel, nimSum, nimSumTable, zeroingMoves } from "../lib/nim";
import { useSession } from "../store";

// ---------------------------------------------------------------------------
// The problem
// ---------------------------------------------------------------------------

export function ProblemPage() {
  const content = useData("content");
  const { problemState: state, setProblemState } = useSession();
  if (!content) return <Loading />;
  const ns = nimSum(state);
  const terminal = isTerminal(state);
  const winning = isWinning(state);
  const opt = winning ? zeroingMoves(state) : [];
  const table = nimSumTable(state, defaultBitWidth(state));
  return (
    <>
      <PageHeader title={content.pageTitles.problem} blurb={content.pageBlurbs.problem} />
      <Card title="Board state">
        <p className="caption">
          Set the three heap heights (heaps go up to <strong>7</strong> here, matching the project's default <strong>M</strong>).
        </p>
        <div className="three-col">
          {state.map((h, i) => (
            <Slider
              key={i}
              label={`h${"₁₂₃"[i]}`}
              value={h}
              min={0}
              max={7}
              onChange={(v) => setProblemState(state.map((x, j) => (j === i ? v : x)))}
            />
          ))}
        </div>
      </Card>
      <div className="split">
        <Card title="Board">
          <Board state={state} maxHeap={7} />
        </Card>
        <div className="stack">
          <Metrics>
            <Metric label="Nim-sum" value={ns} />
            <Metric
              label="Optimal move"
              value={terminal ? "—" : winning ? opt.map(moveLabel).join(" or ") : "any legal move (position is lost)"}
            />
          </Metrics>
          <Markdown>
            {terminal
              ? "Terminal state (no stones left)."
              : winning
                ? "**Winning** for the player to move ($h_1 \\oplus h_2 \\oplus h_3 \\neq 0$)."
                : "**Losing** for the player to move ($h_1 \\oplus h_2 \\oplus h_3 = 0$)."}
          </Markdown>
          <h4 className="sub">Binary breakdown</h4>
          <DataTable columns={table.columns} rows={table.rows} highlightLast />
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Data and labels
// ---------------------------------------------------------------------------

function balanceRows(M: number) {
  return Array.from({ length: M }, (_, i) => {
    const m = i + 1;
    const states = enumerateStates(3, m);
    const losing = states.filter((s) => nimSum(s) === 0).length;
    return {
      M: m,
      total: states.length,
      winning: states.length - losing,
      losing,
      pct_losing: Math.round((1000 * losing) / states.length) / 10,
    };
  });
}

function splitRow(name: string, states: number[][]) {
  const n = states.length;
  const winning = states.filter((s) => nimSum(s) !== 0).length;
  const losing = n - winning;
  return {
    split: name,
    n,
    winning,
    losing,
    pct_losing: Math.round((1000 * losing) / n) / 10,
    majority_baseline: Math.round((1000 * Math.max(winning, losing)) / n) / 10,
  };
}

export function DataPage() {
  const content = useData("content");
  const [M, setM] = useState(7);
  const [mTrainRaw, setMTrain] = useState(5);
  const mTrain = M <= 3 ? 2 : Math.min(mTrainRaw, M - 1);
  const balance = useMemo(() => balanceRows(M), [M]);
  const ood = useMemo(() => {
    const all = enumerateStates(3, M);
    return [
      splitRow("Train (heaps ≤ M_train)", enumerateStates(3, mTrain)),
      splitRow(
        "OOD Test (heap > M_train)",
        all.filter((s) => Math.max(...s) > mTrain),
      ),
    ];
  }, [M, mTrain]);
  if (!content) return <Loading />;
  return (
    <>
      <PageHeader title={content.pageTitles.data} blurb={content.pageBlurbs.data} />
      <Card title="Dataset scope">
        <p className="caption">
          <strong>M</strong> is the maximum heap size in the full Nim catalogue; <strong>M_train</strong> sets the in-distribution cap
          (train on heaps ≤ M_train, OOD test when any heap exceeds it).
        </p>
        <div className="two-col">
          <Slider label="Max heap size M" value={M} min={3} max={7} onChange={setM} />
          {M <= 3 ? (
            <div>
              <Metric label="Train cutoff M_train" value="2" />
              <p className="caption">
                Fixed: only one value works with <strong>M ≤ 3</strong>.
              </p>
            </div>
          ) : (
            <Slider label="Train cutoff M_train" value={mTrain} min={2} max={M - 1} onChange={setMTrain} />
          )}
        </div>
      </Card>
      <div className="split">
        <div>
          <Plot figure={classBalanceBar(balance, enumerateStates(3, M).length)} />
          <p className="caption">
            Minority class stays around 12% of states: that is why we rely on balanced accuracy rather than raw accuracy.
          </p>
        </div>
        <div className="stack">
          <h4 className="sub">OOD split</h4>
          <p className="caption">
            Train on heaps ≤ {mTrain}; OOD test on any state with a heap &gt; {mTrain}.
          </p>
          <DataTable columns={["split", "n", "winning", "losing", "pct_losing", "majority_baseline"]} rows={ood} />
          <h4 className="sub">Class balance by M</h4>
          <DataTable columns={["M", "total", "winning", "losing", "pct_losing"]} rows={balance} />
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Classical baselines
// ---------------------------------------------------------------------------

const CLASSIFIERS = ["Logistic Regression", "SVM (RBF)", "Random Forest"] as const;

export function ClassicalPage() {
  const content = useData("content");
  const figures = useData("figures");
  const tables = useData("tables");
  const [classifier, setClassifier] = useState<(typeof CLASSIFIERS)[number]>("Logistic Regression");
  if (!content || !figures || !tables) return <Loading />;
  const probe = tables.classicalProbe.filter((r) => r.classifier === classifier);
  const grid = tables.sampleEfficiency[classifier];
  return (
    <>
      <PageHeader title={content.pageTitles.classical} blurb={content.pageBlurbs.classical} />
      <div className="split">
        <div className="stack">
          <h4 className="sub">Classical baselines (model comparison)</h4>
          <Plot figure={figures.classicalModelsBar} />
          <p className="caption">
            Mean OOD balanced accuracy for each sklearn model, averaged over feature sets, training sizes, and seeds in the cached sweep.
          </p>
          <h4 className="sub">Feature-set ablation</h4>
          <Plot figure={figures.classicalAblationBar} />
          <p className="caption">
            Same sweep broken down by engineered feature vector; grouped bars are classifiers. Parity-style features are what make the
            baselines hard to beat.
          </p>
        </div>
        <div className="stack">
          <Card title="Probe settings">
            <Select
              label="Classifier"
              value={classifier}
              options={CLASSIFIERS}
              onChange={setClassifier}
              help="Used for the fits in the table and the sample-efficiency grid."
            />
          </Card>
          <h4 className="sub">Fit on the OOD split: all feature sets</h4>
          <p className="caption">
            Scikit-learn fit on the OOD training split (heaps ≤ 5) for each engineered feature vector, scored on the OOD test set. Fitted
            once when this site was built, with the same code and seed the Streamlit demo used.
          </p>
          <DataTable columns={["feature_set", "description", "train BA", "OOD test BA", "# features"]} rows={probe} />
          {grid && (
            <>
              <h4 className="sub">Sample-efficiency (mean OOD BA)</h4>
              <p className="caption">Training-set sizes from the cached sweep; one column per feature set.</p>
              <DataTable columns={grid.columns} rows={grid.rows} />
            </>
          )}
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

export function TrainingPage() {
  const content = useData("content");
  const figures = useData("figures");
  if (!content || !figures) return <Loading />;
  return (
    <>
      <PageHeader title={content.pageTitles.training} blurb={content.pageBlurbs.training} />
      <div className="split narrow-left">
        <Card title="Training recipe">
          <Markdown>
            {[
              "- **VQC**: COBYLA on class-weighted softmax-NLL over bitstring probs.",
              "- **QSVM**: sklearn `SVC(kernel='precomputed')` on a pre-computed `N×N` kernel matrix.",
              "- **Classical**: sklearn defaults with `class_weight='balanced'`.",
              "- **Seeds**: `random_state=42` for all data splits; multi-seed sweeps report mean ± std.",
            ].join("\n")}
          </Markdown>
        </Card>
        <div className="stack">
          <h4 className="sub">Training time vs train size (cached sweep)</h4>
          <Plot figure={figures.trainingTimeBar} />
          <Markdown className="caption">
            {
              "Each bar is **mean wall-clock at that train size** after choosing a single configuration per pipeline. **VQC / QSVM** use Section 07 `quantum_winner_rows_*.parquet` when present (winner slice over seeds); otherwise the full `*_workflow_df` (mean over all configs and seeds). **Classical** uses the sweep row with highest **mean OOD balanced accuracy** (model × feature_set × symmetry), then averages `train_time_s` over seeds; if that cannot be resolved, it falls back to the OOD sweep mean."
            }
          </Markdown>
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Noise and real device
// ---------------------------------------------------------------------------

export function NoisePage() {
  const content = useData("content");
  const figures = useData("figures");
  if (!content || !figures) return <Loading />;
  return (
    <>
      <PageHeader title={content.pageTitles.noise} blurb={content.pageBlurbs.noise} />
      <div className="split">
        <div>
          {figures.deviceHistoryBar ? (
            <>
              <Plot figure={figures.deviceHistoryBar} />
              <Markdown className="caption">{content.noisePagePlotFootnote}</Markdown>
            </>
          ) : (
            <Callout tone="warning">No on-device balanced-accuracy rows were found in the workflow cache when this site was built.</Callout>
          )}
        </div>
        <Card title="Three tiers of evaluation">
          <Markdown>
            {[
              "1. **Clean simulation**: `StatevectorSampler`; gives the best-case label accuracy for a given model.",
              "2. **Noisy simulation**: Aer `SamplerV2` with a fake-Brisbane noise model (readout + depolarising). Use for ablations.",
              "3. **Real device**: `qiskit_ibm_runtime.SamplerV2` on an IBM backend. Inference only; training remains classical.",
            ].join("\n")}
          </Markdown>
          <p className="caption">
            The drop between clean sim and real device is the headline noise cost: smaller drops mean the circuit tolerates hardware noise
            better; large drops point to a circuit or encoding that does not match the device well.
          </p>
        </Card>
      </div>
    </>
  );
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

const RESULTS_CAPTION =
  "Classical configs (max train, OOD), Section 07 quantum selection rows, and **IBM device** pickles (stars). Markers split **classical raw heaps vs parity/engineered features**, and **quantum simulation** by whether **Nim-sum is in the encoding** (circles = off, squares = on). **X-axis:** seconds (log when spread is wide). Simulation uses **mean training time**; device uses the IBM Runtime **runtime_summary**.";

export function ResultsPage() {
  const content = useData("content");
  const figures = useData("figures");
  const tables = useData("tables");
  if (!content || !figures || !tables) return <Loading />;
  return (
    <>
      <PageHeader title={content.pageTitles.results} blurb={content.pageBlurbs.results} />
      <h4 className="sub">Quantum winners</h4>
      {tables.winners ? (
        <DataTable columns={tables.winners.columns} rows={tables.winners.rows} />
      ) : (
        <Callout>No quantum winners summary cached.</Callout>
      )}
      {figures.combinedScatter && (
        <>
          <hr />
          <h4 className="sub">OOD balanced accuracy vs time (simulation + IBM device)</h4>
          <Markdown className="caption">{RESULTS_CAPTION}</Markdown>
          <Plot figure={figures.combinedScatter} />
        </>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// FAQ
// ---------------------------------------------------------------------------

export function FaqPage() {
  const content = useData("content");
  const [query, setQuery] = useState("");
  if (!content) return <Loading />;
  const q = query.trim().toLowerCase();
  const visible = content.faq.filter((f) => !q || f.q.toLowerCase().includes(q) || f.a.toLowerCase().includes(q));
  return (
    <>
      <PageHeader title={content.pageTitles.faq} />
      <label className="field search">
        <span className="field-label">Search</span>
        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Filter questions…" />
      </label>
      {visible.length === 0 ? (
        <Callout>No questions match the current filter.</Callout>
      ) : (
        <div className="faq">
          {visible.map((f, i) => (
            <Expander key={f.q} title={<Markdown inline>{f.q}</Markdown>} defaultOpen={i === 0 && !q}>
              <Markdown>{f.a}</Markdown>
            </Expander>
          ))}
        </div>
      )}
    </>
  );
}
