import { useMemo } from "react";
import { CircuitDiagram } from "../components/CircuitDiagram";
import { Plot } from "../components/Plot";
import { Callout, Caption, DataTable, Metric, Metrics, Tabs } from "../components/ui";
import {
  agreementHistoryFigure,
  candidateScoreBar,
  classicalFeatureBar,
  encodingHeatmap,
  kernelRowHeatmap,
  stackedClassProbs,
  svContributionsBar,
} from "../lib/charts";
import { explanationFor, type Pipeline, type TurnExplanation } from "../lib/engine";
import type { ModelBundle } from "../lib/models";
import { applyMove, defaultBitWidth, isOptimalMove, isTerminal, moveLabel, nimSumTable, stateLabel } from "../lib/nim";
import { useSession } from "../store";
import { panelSlot, type Settings, type Slot, slotLabel, slotPipeline, slotVariant, turnFor } from "./state";

const CONFIDENCE_CAPTION: Record<Pipeline, string> = {
  VQC: "probability that the move leaves the opponent in a losing position",
  QSVM: "sign-flipped SVM margin: higher means the resulting state is classified more confidently as 'losing' for the opponent",
  Classical: "classifier probability that the move leaves the opponent in a losing position",
};

export function ExplanationPanel({ models }: { models: ModelBundle }) {
  const { settings, game } = useSession();
  const slot = panelSlot(settings, game);
  const pipeline = slotPipeline(settings, slot);
  const turn = useMemo(() => turnFor(models, game.state, slotVariant(settings, slot)), [models, game.state, settings, slot]);

  const tabs: { label: string; render: () => React.ReactNode }[] = [
    { label: "Decision", render: () => <Decision turn={turn} slot={slot} settings={settings} /> },
  ];
  if (pipeline === "VQC") {
    tabs.push(
      { label: "Circuit", render: () => <VqcCircuit turn={turn} /> },
      { label: "Encoding", render: () => <VqcEncoding turn={turn} /> },
      { label: "Class probs", render: () => <VqcClassProbs turn={turn} /> },
    );
  } else if (pipeline === "QSVM") {
    tabs.push(
      { label: "Kernel", render: () => <QsvmKernel turn={turn} /> },
      { label: "SV contributions", render: () => <QsvmContributions turn={turn} /> },
    );
  } else if (pipeline === "Classical") {
    tabs.push(
      { label: "Features", render: () => <ClassicalFeatures turn={turn} /> },
      { label: "Class probs", render: () => <ClassicalProbs turn={turn} /> },
    );
  }
  tabs.push({ label: "Compare", render: () => <Compare models={models} /> }, { label: "History", render: () => <History /> });

  return (
    <section className="card panel" aria-label="Model explanation">
      <Tabs key={pipeline ?? "none"} tabs={tabs} />
    </section>
  );
}

const gameOver = <Callout>Game is over. Start a new game from the match setup.</Callout>;

function Decision({ turn, slot, settings }: { turn: TurnExplanation; slot: Slot; settings: Settings }) {
  if (isTerminal(turn.state)) return gameOver;
  const pipeline = slotPipeline(settings, slot);
  if (!pipeline) return <Callout>No model is to move right now.</Callout>;
  const exp = explanationFor(turn, pipeline);
  if (!exp) return <Callout tone="warning">No {pipeline} checkpoint available.</Callout>;
  const { scores } = exp;
  const confidence = scores.score[scores.bestIndex];
  const agrees = turn.optimal.winning ? isOptimalMove(turn.state, scores.bestMove) : null;
  const ms = turn.timingsMs[pipeline];
  const timingRows = (Object.entries(turn.timingsMs) as [Pipeline, number][])
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([name, t]) => [name === pipeline ? `${name} (policy to move)` : name, Math.round(t * 100) / 100]);
  return (
    <div className="stack">
      <h3 className="panel-title">
        Under the hood: <strong>{slotLabel(settings, slot)}</strong>
      </h3>
      <Metrics>
        <Metric label="Pick" value={moveLabel(scores.bestMove)} />
        <Metric label="Confidence" value={confidence.toFixed(2)} />
        <Metric
          label="Vs. optimum"
          value={agrees === null ? "n/a" : agrees ? "agree" : "disagree"}
          tone={agrees === null ? "muted" : agrees ? "good" : "bad"}
        />
        {ms !== undefined && <Metric label="Inference" value={`${ms.toFixed(1)} ms`} />}
      </Metrics>
      <p className="caption">{CONFIDENCE_CAPTION[pipeline]}</p>
      <Plot figure={candidateScoreBar(scores.moves, scores.score, scores.bestIndex, turn.optimal.zeroing, "score per candidate move")} />
      <div>
        <h4 className="sub">Inference time (wall clock, in your browser, this board position)</h4>
        <DataTable columns={["Pipeline", "ms"]} rows={timingRows} />
        <p className="caption">
          VQC runs a statevector simulation and samples finite shots; QSVM computes an exact statevector kernel row against every training
          state; classical is a single forward pass. Times refresh when the board changes.
        </p>
      </div>
    </div>
  );
}

function VqcCircuit({ turn }: { turn: TurnExplanation }) {
  const exp = turn.vqc;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">No VQC payload available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Quantum circuit</strong>: {exp.model.nQubits} qubits · θ of length {exp.model.theta.length} · {exp.shots} shots · decision
        rule <code>{exp.model.decisionRule}</code>.
      </p>
      <p className="caption">
        This is the exact circuit the model runs for every candidate move. Feature layers encode the resulting state (
        <span className="feat">x[k]</span>); parameter layers carry the trained angles θ (<span className="param">w[k]</span>).
      </p>
      <CircuitDiagram circuit={exp.classifier.circuit} fold={24} label="Trained VQC circuit" />
    </div>
  );
}

function VqcEncoding({ turn }: { turn: TurnExplanation }) {
  const exp = turn.vqc;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">No VQC payload available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Encoded feature vectors</strong>: one row per candidate move.
      </p>
      <p className="caption">
        Values are rotation angles in radians (h·π/M, plus the Nim-sum angle). Each row is the input fed to the feature layer before the
        trained θ is applied.
      </p>
      <Plot figure={encodingHeatmap(exp.features, exp.scores.moves.map(moveLabel), "Encoded feature vectors")} />
    </div>
  );
}

function VqcClassProbs({ turn }: { turn: TurnExplanation }) {
  const exp = turn.vqc;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">No VQC payload available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Class probabilities per candidate move</strong> ({exp.shots} shots)
      </p>
      <Caption>
        Stacked bar: the `losing` class probability (higher is better for the model's pick) plus the `winning` class probability. The chosen
        move is the one with the largest `losing` bar.
      </Caption>
      <Plot figure={stackedClassProbs(exp.scores.moves, exp.classProbs, exp.scores.bestIndex, turn.optimal.zeroing)} />
    </div>
  );
}

function QsvmKernel({ turn }: { turn: TurnExplanation }) {
  const exp = turn.qsvm;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">No QSVM payload available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Kernel similarity row</strong>: encoding <code>{exp.model.encoding}</code>, symmetry <code>{exp.model.symmetry}</code>.
      </p>
      <p className="caption">
        Each row is a candidate resulting state; each column is a training state. Brighter = higher quantum-state overlap. Support vectors
        are marked above the columns.
      </p>
      <Plot figure={kernelRowHeatmap(exp.kernelRows, exp.model.svIndices, exp.scores.moves, exp.model.xTrainRaw)} />
    </div>
  );
}

function QsvmContributions({ turn }: { turn: TurnExplanation }) {
  const exp = turn.qsvm;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">No QSVM payload available.</Callout>;
  const m = exp.model;
  return (
    <div className="stack">
      <p>
        <strong>Per support vector contribution to the chosen move</strong>
      </p>
      <Caption>
        Decomposes `f(x) = Σᵢ αᵢ yᵢ k(x, svᵢ) + b` for the chosen move's resulting state. Negative (teal) bars push toward the 'losing'
        class, which is good for the mover; positive bars push the other way.
      </Caption>
      <Plot figure={svContributionsBar(exp.kernelRows[exp.scores.bestIndex], m.svIndices, m.dualCoef, m.intercept, m.supportVectorsRaw)} />
    </div>
  );
}

function ClassicalFeatures({ turn }: { turn: TurnExplanation }) {
  const exp = turn.classical;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">Classical baseline is not available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Feature vector for the chosen move</strong>: feature set <code>{exp.model.featureSet}</code> ({exp.features[0].length}{" "}
        features).
      </p>
      <p className="caption">
        Hand-engineered inputs to the classical baseline: heap sizes, parity, pairwise XOR, and Nim-sum bit parities.
      </p>
      <Plot figure={classicalFeatureBar(exp.features[exp.scores.bestIndex], exp.model.featureNames, exp.scores.bestMove)} />
    </div>
  );
}

function ClassicalProbs({ turn }: { turn: TurnExplanation }) {
  const exp = turn.classical;
  if (isTerminal(turn.state)) return gameOver;
  if (!exp) return <Callout tone="warning">Classical baseline is not available.</Callout>;
  return (
    <div className="stack">
      <p>
        <strong>Class probabilities per candidate move</strong>
      </p>
      <p className="caption">
        {exp.model.kind === "svm_rbf"
          ? "SVM (RBF) has no predict_proba here, so these are the logistic of its margin. The chosen move has the largest `losing` value."
          : "Scikit-learn predict_proba for each candidate resulting state. The chosen move is the one with the largest `losing` probability."}
      </p>
      <Plot figure={stackedClassProbs(exp.scores.moves, exp.probabilities, exp.scores.bestIndex, turn.optimal.zeroing)} />
    </div>
  );
}

function Compare({ models }: { models: ModelBundle }) {
  const { settings, game } = useSession();
  const state = game.state;
  if (isTerminal(state)) return <Callout>Game is over: no comparison for the terminal state.</Callout>;
  const rows: (string | number)[][] = [];
  let optimal: TurnExplanation["optimal"] | undefined;
  const add = (label: string, turn: TurnExplanation, p: Pipeline) => {
    const exp = explanationFor(turn, p);
    optimal = turn.optimal;
    if (!exp) return;
    const picked = exp.scores.bestMove;
    const agree = turn.optimal.winning ? isOptimalMove(state, picked) : true;
    const ms = turn.timingsMs[p];
    rows.push([label, moveLabel(picked), stateLabel(applyMove(state, picked)), agree ? "✓" : "✗", ms !== undefined ? ms.toFixed(1) : "—"]);
  };
  if (settings.mode === "You vs Model") {
    const v = settings.variants.opp;
    const turn = turnFor(models, state, v);
    add(`VQC (n = ${v.vqcSize})`, turn, "VQC");
    add(`QSVM (n = ${v.qsvmSize})`, turn, "QSVM");
    add(v.classicalName, turn, "Classical");
  } else {
    for (const slot of ["a", "b"] as const) {
      const p = slotPipeline(settings, slot);
      if (p) add(slotLabel(settings, slot), turnFor(models, state, settings.variants[slot]), p);
    }
  }
  const table = nimSumTable(state, defaultBitWidth(state));
  return (
    <div className="stack">
      {optimal && (
        <p>
          <strong>Current state:</strong> {stateLabel(state)} · <strong>Nim-sum:</strong> {optimal.nimSum} · <strong>Optimal move:</strong>{" "}
          {optimal.winning ? optimal.zeroing.map(moveLabel).join(" or ") : "any (losing position)"}
        </p>
      )}
      <DataTable columns={["pipeline", "picked move", "resulting state", "agrees with optimal", "Inference (ms)"]} rows={rows} />
      <h4 className="sub">Nim-sum binary breakdown</h4>
      <DataTable columns={table.columns} rows={table.rows} highlightLast />
    </div>
  );
}

function History() {
  const { game } = useSession();
  const fig = useMemo(
    () =>
      agreementHistoryFigure(game.agreement.map((a) => ({ turn: a.turn, pipeline: a.pipeline, agree: a.agree, wasWinning: a.wasWinning }))),
    [game.agreement],
  );
  return (
    <div className="stack">
      <p className="caption">Running agreement with the Nim-sum optimum. Losing positions (every move is suboptimal) are excluded.</p>
      <Plot figure={fig} />
      {game.moveLog.length > 0 && (
        <>
          <h4 className="sub">Game log</h4>
          <DataTable
            columns={["turn", "player", "state before", "move", "state after"]}
            rows={game.moveLog.map((m) => [m.turn, m.label, stateLabel(m.stateBefore), moveLabel(m.move), stateLabel(m.stateAfter)])}
            maxHeight={240}
          />
        </>
      )}
    </div>
  );
}
