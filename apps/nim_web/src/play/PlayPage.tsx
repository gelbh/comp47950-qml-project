import { useEffect } from "react";
import { Board } from "../components/Board";
import { Callout, Card, Segmented, Select, Slider, Toggle } from "../components/ui";
import type { Pipeline } from "../lib/engine";
import { PIPELINES } from "../lib/engine";
import type { ModelBundle } from "../lib/models";
import { isTerminal, nimSum } from "../lib/nim";
import { useSession } from "../store";
import { ExplanationPanel } from "./Panel";
import {
  CLASSICAL_CHOICES,
  CLASSICAL_SHORT,
  currentSlot,
  MODES,
  newGame,
  pickSlotMove,
  playMove,
  type Settings,
  type Slot,
  STARTING_PRESETS,
  slotLabel,
} from "./state";

export function PlayPage({ models }: { models: ModelBundle }) {
  const { settings, game, setGame } = useSession();
  const cur = currentSlot(game);
  const over = game.winner !== null || isTerminal(game.state);

  // Model vs Model auto-play: wait, then let the model to move play.
  useEffect(() => {
    if (settings.mode !== "Model vs Model" || !settings.autoPlay || over || cur === "human") return;
    const id = window.setTimeout(() => {
      setGame((g) => (g.state === game.state ? playMove(models, settings, g, pickSlotMove(models, settings, cur, g.state), cur) : g));
    }, settings.moveDelay * 1000);
    return () => window.clearTimeout(id);
  }, [settings, game.state, cur, over, models, setGame]);

  const title =
    settings.mode === "You vs Model"
      ? `Nim: you vs ${slotLabel(settings, "opp")}`
      : `Nim: ${slotLabel(settings, game.players[0])} vs ${slotLabel(settings, game.players[1])}`;

  return (
    <div className="play">
      <header className="page-header">
        <h1>{title}</h1>
        <p className="lede">
          Normal-play Nim: whoever takes the last stone wins. The panel on the right always reflects the model that is about to move.
        </p>
      </header>
      <div className="play-grid">
        <div className="play-left">
          <MatchSetup models={models} />
          <BoardColumn models={models} />
        </div>
        <div className="play-right">
          <ExplanationPanel models={models} />
        </div>
      </div>
    </div>
  );
}

function MatchSetup({ models }: { models: ModelBundle }) {
  const { settings, setSettings, setGame } = useSession();
  const update = (patch: Partial<Settings>, reset = false) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    if (reset) setGame(newGame(next));
  };
  return (
    <Card title="Match setup" className="setup">
      <Segmented label="Mode" value={settings.mode} options={MODES} onChange={(mode) => update({ mode }, true)} />
      {settings.mode === "You vs Model" ? (
        <>
          <Select label="Play against" value={settings.opponent} options={PIPELINES} onChange={(opponent) => update({ opponent })} />
          <VariantControls models={models} slot="opp" pipeline={settings.opponent} />
          <Toggle label="You go first" checked={settings.humanFirst} onChange={(humanFirst) => update({ humanFirst }, true)} />
        </>
      ) : (
        <>
          <div className="two-col">
            <div>
              <Select label="Model A" value={settings.modelA} options={PIPELINES} onChange={(modelA) => update({ modelA })} />
              <VariantControls models={models} slot="a" pipeline={settings.modelA} />
            </div>
            <div>
              <Select label="Model B" value={settings.modelB} options={PIPELINES} onChange={(modelB) => update({ modelB })} />
              <VariantControls models={models} slot="b" pipeline={settings.modelB} />
            </div>
          </div>
          <Toggle label="A goes first" checked={settings.aFirst} onChange={(aFirst) => update({ aFirst }, true)} />
          <Toggle
            label="Auto-play"
            checked={settings.autoPlay}
            onChange={(autoPlay) => update({ autoPlay })}
            help="When on, each model move happens automatically with the delay below."
          />
          <Slider
            label="Seconds between moves"
            value={settings.moveDelay}
            min={0.5}
            max={10}
            step={0.5}
            onChange={(moveDelay) => update({ moveDelay })}
            format={(v) => `${v.toFixed(1)} s`}
          />
        </>
      )}
      <Select
        label="Starting position"
        value={settings.startingPreset}
        options={STARTING_PRESETS.map((p) => p.label)}
        onChange={(startingPreset) => update({ startingPreset })}
      />
      <button type="button" className="btn primary block" onClick={() => setGame(newGame(settings))}>
        Start / reset game
      </button>
    </Card>
  );
}

function VariantControls({ models, slot, pipeline }: { models: ModelBundle; slot: "opp" | "a" | "b"; pipeline: Pipeline }) {
  const { settings, setSettings } = useSession();
  const v = settings.variants[slot];
  const set = (patch: Partial<typeof v>) =>
    setSettings((s) => ({ ...s, variants: { ...s.variants, [slot]: { ...s.variants[slot], ...patch } } }));
  if (pipeline === "VQC") {
    const m = models.vqc.find((x) => x.trainSize === v.vqcSize);
    return (
      <div className="variant">
        <Select
          label="Train size (n)"
          value={v.vqcSize}
          options={models.vqc.map((x) => x.trainSize)}
          onChange={(vqcSize) => set({ vqcSize })}
        />
        <Slider label="Shots per move" value={v.shots} min={128} max={2048} step={128} onChange={(shots) => set({ shots })} />
        {m && (
          <p className="caption mono-caption">
            <code>{m.configId}</code> · encoding <code>{m.encoding}</code> · include_nim_sum{" "}
            <code>{String(m.featureKwargs.include_nim_sum ?? "—")}</code>
          </p>
        )}
      </div>
    );
  }
  if (pipeline === "QSVM") {
    const m = models.qsvm.find((x) => x.trainSize === v.qsvmSize);
    return (
      <div className="variant">
        <Select
          label="Train size (n)"
          value={v.qsvmSize}
          options={models.qsvm.map((x) => x.trainSize)}
          onChange={(qsvmSize) => set({ qsvmSize })}
        />
        {m && (
          <p className="caption mono-caption">
            <code>{m.variantId}</code> · include_nim_sum <code>{String(m.includeNimSum)}</code>
          </p>
        )}
      </div>
    );
  }
  return (
    <div className="variant">
      <Select
        label="Classifier"
        value={v.classicalName}
        options={CLASSICAL_CHOICES}
        format={(n) => `${n} (${CLASSICAL_SHORT[n]})`}
        onChange={(classicalName) => set({ classicalName })}
      />
    </div>
  );
}

function BoardColumn({ models }: { models: ModelBundle }) {
  const { settings, game, setGame } = useSession();
  const cur = currentSlot(game);
  const over = game.winner !== null || isTerminal(game.state);
  const interactive = cur === "human" && !over;
  const last = game.moveLog.at(-1);
  const lastTaken = last ? { heap: last.move[0], from: last.stateAfter[last.move[0]], to: last.stateBefore[last.move[0]] } : null;
  const ns = nimSum(game.state);
  const status = over ? "Game over" : cur === "human" ? "Your turn: click a stone" : `${slotLabel(settings, cur)}'s turn`;
  const move = (slot: Slot) => setGame((g) => playMove(models, settings, g, pickSlotMove(models, settings, slot, g.state), slot));
  const auto = settings.mode === "Model vs Model" && settings.autoPlay;

  return (
    <Card className="board-card">
      <h2 className="status" aria-live="polite">
        {status}
      </h2>
      <Board
        state={game.state}
        maxHeap={Math.max(7, ...game.initialState)}
        onMove={interactive ? (m) => setGame((g) => playMove(models, settings, g, m, "human")) : undefined}
        lastTaken={lastTaken}
      />
      {last && (
        <p className="caption">
          Last move: <strong>{last.label}</strong> took {last.move[1]} from heap {last.move[0] + 1}.
        </p>
      )}
      <p className="caption">
        Nim-sum = <strong>{ns}</strong> · {ns !== 0 ? "current player can force a win" : "current player is losing against optimal play"}
      </p>
      {game.state.some((h) => h > 5) && <p className="caption">Heap &gt; 5: outside the training distribution (M ≤ 5).</p>}
      {game.winner !== null && (
        <Callout tone="success">
          {game.winner === "human"
            ? "You took the last stone. You win!"
            : `${slotLabel(settings, game.winner)} took the last stone and wins.`}
        </Callout>
      )}
      {!over &&
        cur !== "human" &&
        (auto ? (
          <p className="caption auto-note">
            <span className="pulse" aria-hidden="true" /> Auto-play on: {slotLabel(settings, cur)} will move in{" "}
            {settings.moveDelay.toFixed(1)}s. Read the right-hand panel to see why.
          </p>
        ) : (
          <button type="button" className="btn primary block" onClick={() => move(cur)}>
            Advance: {slotLabel(settings, cur)} to move
          </button>
        ))}
    </Card>
  );
}
