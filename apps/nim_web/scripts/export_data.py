"""Export demo data for the static Nim QML web app.

Reads the same sources as the Streamlit demo (``notebooks/.workflow_cache/``,
``qml_project``, ``apps/nim_demo``) and writes JSON consumed by the browser:

* ``public/data/models.json``: VQC / QSVM payload parameters and fitted
  classical models (LR coefficients, RBF-SVM support vectors, RF trees).
* ``public/data/figures.json``: Plotly figures for parquet-driven charts,
  produced by the original ``viz`` functions.
* ``public/data/tables.json``: tables shown on Learn pages.
* ``public/data/content.json``: page prose and FAQ from ``content.py``.
* ``public/data/rng.json``: NumPy RNG draws the browser cannot reproduce
  (random CZ pairs, QSVM preview permutation) plus PCA projections.
* ``tests/fixtures/parity.json``: ground truth for the TypeScript port.

Run from the repository root with the Qiskit environment::

    UV_PROJECT_ENVIRONMENT=.venv-qiskit uv run python apps/nim_web/scripts/export_data.py
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
WEB = REPO / "apps" / "nim_web"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "apps" / "nim_demo"))

warnings.filterwarnings("ignore")

from qiskit.quantum_info import Statevector  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import content  # noqa: E402
import loaders  # noqa: E402
import viz  # noqa: E402
from qml_project.baselines.features import (  # noqa: E402
    FEATURE_SET_DESCRIPTIONS,
    PARITY_ABLATION_FEATURE_SETS,
    prepare_features,
)
from qml_project.circuit import build_circuit  # noqa: E402
from qml_project.nim.data import enumerate_states, prepare_experiment_data  # noqa: E402
from qml_project.nim.encoding import (  # noqa: E402
    amplitude_vector,
    angle_parameters,
    binary_angle_features_matrix,
    build_encoding_circuit,
)
from qml_project.qsvm import quantum_kernel_matrix  # noqa: E402

ALL_STATES = np.array(list(itertools.product(range(8), repeat=3)), dtype=np.int32)
CLASSICAL_NAMES = ("Logistic Regression", "SVM (RBF)", "Random Forest")


def _clean(obj: Any) -> Any:
    """Make numpy / pandas values JSON-safe (NaN becomes None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    return obj


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), separators=(",", ":")))
    print(f"wrote {path.relative_to(REPO)} ({path.stat().st_size / 1024:.1f} KiB)")


def _fig(fig: Any) -> dict[str, Any]:
    """Plotly figure as plain JSON without the default template."""
    spec = json.loads(fig.to_json())
    spec.get("layout", {}).pop("template", None)
    return spec


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _vqc_theta_construction_order(payload: Any) -> np.ndarray:
    """``payload.theta`` is indexed by trainable slot (w[0], w[1], ...)."""
    return np.asarray(payload.theta, dtype=np.float64)


def _vqc_exact_class_probs(payload: Any, states: np.ndarray) -> np.ndarray:
    vc = payload.build_vqc()
    feats = payload.feature_transform(states)
    circuit = vc.circuit.remove_final_measurements(inplace=False)
    params = list(circuit.parameters)
    out = np.zeros((len(states), 2))
    theta = _vqc_theta_construction_order(payload)
    for i, x in enumerate(feats):
        binding = {}
        for k in range(vc.n_features):
            binding[vc.feature_params[k]] = float(x[k])
        for k in range(vc.n_trainable):
            binding[vc.trainable_params[k]] = float(theta[k])
        assert set(binding) == set(params)
        probs = Statevector(circuit.assign_parameters(binding)).probabilities()
        half = len(probs) // 2
        out[i, 0] = probs[:half].sum()
        out[i, 1] = probs[half:].sum()
    return out


def export_vqc() -> tuple[list[dict], dict[str, Any]]:
    models, fixtures = [], {}
    for n in loaders.list_vqc_payload_sizes():
        p = loaders.load_vqc_payload(n)
        models.append(
            {
                "trainSize": n,
                "configId": p.config_id,
                "encoding": p.encoding,
                "ansatz": p.ansatz,
                "nQubits": p.n_qubits,
                "nFeatures": p.n_features,
                "nClasses": p.n_classes,
                "nLayers": p.n_layers,
                "czStrategy": p.cz_strategy,
                "czSeed": p.cz_seed,
                "decisionRule": p.decision_rule,
                "observable": p.observable,
                "lossName": p.loss_name,
                "symmetry": p.symmetry,
                "featureKwargs": dict(p.feature_kwargs),
                "theta": _vqc_theta_construction_order(p),
                "trainSizeUsed": p.train_size_used,
                "refitBalancedAccuracy": p.refit_balanced_accuracy,
            }
        )
        fixtures[str(n)] = {
            "features": p.feature_transform(ALL_STATES),
            "classProbs": _vqc_exact_class_probs(p, ALL_STATES),
        }
    return models, fixtures


def export_qsvm() -> tuple[list[dict], dict[str, Any]]:
    models, fixtures = [], {}
    for n in loaders.list_qsvm_payload_sizes():
        p = loaders.load_qsvm_payload(n)
        svc = p.model.model
        assert np.array_equal(np.asarray(svc.support_), np.asarray(p.sv_indices))
        assert np.allclose(np.asarray(svc.dual_coef_).ravel(), np.asarray(p.dual_coef).ravel())
        assert np.isclose(float(svc.intercept_[0]), float(p.intercept))
        k_all = p.model.kernel_to_train(ALL_STATES)
        decision = np.asarray(svc.decision_function(k_all), dtype=np.float64).ravel()
        manual = k_all[:, svc.support_] @ np.asarray(svc.dual_coef_).ravel() + svc.intercept_[0]
        assert np.allclose(decision, manual), "SVC decision_function sign convention changed"
        models.append(
            {
                "trainSize": n,
                "variantId": p.variant_id,
                "encoding": p.encoding,
                "symmetry": p.symmetry,
                "includeNimSum": bool(p.include_nim_sum),
                "M": int(p.M),
                "bitsPerHeap": int(p.bits_per_heap),
                "cSvc": float(p.c_svc),
                "xTrainRaw": np.asarray(p.X_train_raw, dtype=np.int32),
                "yTrain": np.asarray(p.y_train, dtype=np.int32),
                "svIndices": np.asarray(svc.support_, dtype=np.int32),
                "supportVectorsRaw": np.asarray(p.support_vectors_raw, dtype=np.int32),
                "dualCoef": np.asarray(svc.dual_coef_).ravel(),
                "intercept": float(svc.intercept_[0]),
                "trainSizeUsed": int(p.train_size_used),
                "refitBalancedAccuracy": p.refit_balanced_accuracy,
            }
        )
        fixtures[str(n)] = {"decision": decision, "kernelRowFirst8": k_all[:8]}
    return models, fixtures


def _export_tree(tree: Any) -> dict[str, Any]:
    t = tree.tree_
    value = np.asarray(t.value)[:, 0, :]
    sums = value.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    proba = value / sums
    return {
        "left": t.children_left,
        "right": t.children_right,
        "feature": t.feature,
        "threshold": t.threshold,
        "p0": proba[:, 0],
    }


def _classical_model_params(bundle: Any) -> dict[str, Any]:
    model = bundle.model
    classes = [int(c) for c in model.classes_]
    assert classes == [0, 1]
    if bundle.name == "Logistic Regression":
        return {"kind": "lr", "coef": model.coef_.ravel(), "intercept": float(model.intercept_[0])}
    if bundle.name == "SVM (RBF)":
        return {
            "kind": "svm_rbf",
            "supportVectors": model.support_vectors_,
            "dualCoef": model.dual_coef_.ravel(),
            "intercept": float(model.intercept_[0]),
            "gamma": float(model._gamma),
        }
    if bundle.name == "Random Forest":
        return {"kind": "rf", "trees": [_export_tree(e) for e in model.estimators_]}
    raise ValueError(bundle.name)


def export_classical() -> tuple[dict[str, Any], dict[str, Any], list[dict]]:
    models, fixtures, probe = {}, {}, []
    for name in CLASSICAL_NAMES:
        bundle = loaders.load_classical_bundle(model_name=name, feature_set="parity")
        feats = prepare_features(ALL_STATES, feature_set="parity", M=7)
        m = bundle.model
        entry: dict[str, Any] = {}
        if hasattr(m, "predict_proba"):
            entry["proba"] = m.predict_proba(feats)
        else:
            entry["decision"] = np.asarray(m.decision_function(feats)).ravel()
        fixtures[name] = entry
        models[name] = {
            "name": name,
            "featureSet": bundle.feature_set,
            "featureNames": bundle.feature_names,
            "M": bundle.M,
            "trainBalancedAccuracy": bundle.train_balanced_accuracy,
            "testBalancedAccuracy": bundle.test_balanced_accuracy,
            **_classical_model_params(bundle),
        }
        for fs in PARITY_ABLATION_FEATURE_SETS:
            b = loaders.load_classical_bundle(model_name=name, feature_set=fs)
            probe.append(
                {
                    "classifier": name,
                    "feature_set": fs,
                    "description": FEATURE_SET_DESCRIPTIONS.get(fs, ""),
                    "train BA": round(b.train_balanced_accuracy, 3),
                    "OOD test BA": round(b.test_balanced_accuracy, 3),
                    "# features": len(b.feature_names),
                }
            )
    fixtures["features"] = prepare_features(ALL_STATES, feature_set="parity", M=7)
    return models, fixtures, probe


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------


def _round_df(df: Any, digits: int = 3) -> list[dict]:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(digits)
    return out.to_dict(orient="records")


def export_figures_and_tables() -> tuple[dict, dict, dict]:
    summary = loaders.load_summary_dataframes()
    cdf = summary.get("classical_df")
    device_df = loaders.load_device_history()

    figures: dict[str, Any] = {
        "classicalModelsBar": _fig(viz.classical_baseline_models_bar(cdf)),
        "classicalAblationBar": _fig(viz.classical_feature_ablation_bar(cdf)),
        "winlossHeatmaps": _fig(viz.nim_h1_h2_winloss_heatmaps(M=7, k=3)),
    }

    qv_w = summary.get("quantum_winner_rows_vqc")
    qs_w = summary.get("quantum_winner_rows_qsvm")
    vqc_df = qv_w if qv_w is not None and not qv_w.empty else summary.get("vqc_workflow_df")
    qsvm_df = qs_w if qs_w is not None and not qs_w.empty else summary.get("qsvm_workflow_df")
    figures["trainingTimeBar"] = _fig(
        viz.vqc_qsvm_training_time_grouped_bar(vqc_df, qsvm_df, classical_df=cdf)
    )
    if device_df is not None:
        figures["deviceHistoryBar"] = _fig(viz.device_history_bar(device_df))

    combined = viz.build_combined_selection_view(
        summary.get("selection_table"),
        cdf,
        device_df=device_df,
        vqc_workflow_df=summary.get("vqc_workflow_df"),
        qsvm_workflow_df=summary.get("qsvm_workflow_df"),
    )
    if not combined.empty:
        figures["combinedScatter"] = _fig(viz.combined_selection_cost_scatter(combined))

    # PCA grid without the highlight star; the browser projects the star itself.
    data = prepare_experiment_data(k=3, M=7, random_state=42)
    split = data.split
    pca_params: dict[str, Any] = {}
    zs = {}
    for key, fs in (("raw", "raw"), ("parity", "parity"), ("bit", "bit_parity")):
        X = prepare_features(split.X_train, fs, M=7)
        pca = PCA(n_components=2).fit(X)
        zs[key] = pca.transform(X)
        pca_params[key] = {"featureSet": fs, "mean": pca.mean_, "components": pca.components_}
    figures["pcaGrid"] = _fig(
        viz.classical_train_pca_scatter_grid(zs["raw"], zs["parity"], zs["bit"], split.y_train)
    )

    tables: dict[str, Any] = {"nOodTrain": int(len(split.y_train))}
    winners = summary.get("quantum_winners_summary")
    if winners is not None and not winners.empty:
        cols = [
            c
            for c in (
                "pipeline",
                "encoding",
                "include_nim_sum",
                "config_id",
                "variant_id",
                "mean_accuracy",
                "std_accuracy",
                "train_size_used",
                "overall_top",
            )
            if c in winners.columns
        ]
        tables["winners"] = {"columns": cols, "rows": _round_df(winners[cols])}

    grids: dict[str, Any] = {}
    if cdf is not None and not cdf.empty:
        for name in CLASSICAL_NAMES:
            sub = cdf[cdf["model"] == name]
            grid = (
                sub.groupby(["train_size", "feature_set"], as_index=False)["balanced_accuracy"]
                .mean()
                .pivot(index="train_size", columns="feature_set", values="balanced_accuracy")
            )
            ordered = [c for c in PARITY_ABLATION_FEATURE_SETS if c in grid.columns]
            extra = [c for c in grid.columns if c not in PARITY_ABLATION_FEATURE_SETS]
            grid = grid[ordered + extra].reset_index()
            grids[name] = {"columns": list(grid.columns), "rows": _round_df(grid)}
    tables["sampleEfficiency"] = grids

    if device_df is not None:
        tables["device"] = _round_df(device_df[["pipeline", "train_size", "balanced_accuracy", "mean_cost"]])

    return figures, tables, pca_params


# ---------------------------------------------------------------------------
# RNG artefacts and parity fixtures for circuits / encodings / kernels
# ---------------------------------------------------------------------------


def export_rng(pca_params: dict) -> tuple[dict, dict]:
    random_pairs: dict[str, list] = {}
    for nq in range(2, 13):
        vc = build_circuit(nq, 2, 2, n_layers=16, cz_strategy="random", cz_seed=42)
        random_pairs[str(nq)] = vc.cz_pairs_per_layer
    states511 = np.asarray(list(enumerate_states(3, 7)), dtype=np.int32)
    perm = np.random.default_rng(42).permutation(states511.shape[0])
    rng = {
        "randomCzPairs": random_pairs,
        "qsvmPreviewStates": states511[perm],
        "pca": pca_params,
    }

    # Circuit builder grid: gate sequence + depth + trainable count.
    circuits = []
    for nq, nf, nl, cz, ans in itertools.product(
        (2, 3, 4, 7, 12), (2, 4, 9, 16), (None, 3, 6, 10), ("linear", "all", "random"), ("basic_block", "ry_rz")
    ):
        min_layers = max(2, 2 * math.ceil(nf / nq) - 1)
        layers = nl if nl is not None else max(4, min_layers)
        if layers < min_layers:
            continue
        vc = build_circuit(n_qubits=nq, n_features=nf, n_classes=2, n_layers=layers, cz_strategy=cz, ansatz=ans)
        circuits.append(
            {
                "nQubits": nq,
                "nFeatures": nf,
                "nLayers": layers,
                "czStrategy": cz,
                "ansatz": ans,
                "depth": vc.circuit.depth(),
                "nTrainable": vc.n_trainable,
                "nGates": len(vc.circuit.data),
            }
        )

    # Encodings: features, circuit depth / width, for a spread of states.
    enc_cases = []
    sample_states = [(1, 3, 5), (0, 0, 0), (7, 7, 7), (5, 2, 6), (0, 4, 4), (6, 1, 0), (3, 3, 3), (2, 7, 1)]
    for st, enc, sym, ns in itertools.product(
        sample_states, ("angle", "amplitude", "binary"), ("none", "canonical", "equivariant"), (True, False)
    ):
        if enc == "angle":
            fv = angle_parameters(st, M=7, include_nim_sum=ns, symmetry=sym)
        elif enc == "amplitude":
            fv = amplitude_vector(st, M=7, include_nim_sum=ns, symmetry=sym)
        else:
            fv = binary_angle_features_matrix(np.array([st]), bits_per_heap=3, include_nim_sum=ns, symmetry=sym)[0] / np.pi
        qc = build_encoding_circuit(enc, st, M=7, bits_per_heap=3, include_nim_sum=ns, symmetry=sym)
        enc_cases.append(
            {
                "state": st,
                "encoding": enc,
                "symmetry": sym,
                "includeNimSum": ns,
                "features": fv,
                "nQubits": qc.num_qubits,
                "depth": qc.depth(),
            }
        )

    # Kernel matrices on the preview permutation prefix.
    kernels = []
    for enc, sym, ns in itertools.product(
        ("angle", "amplitude", "binary"), ("none", "canonical", "equivariant"), (True, False)
    ):
        X = rng["qsvmPreviewStates"][:24]
        K = quantum_kernel_matrix(
            X, X, encoding=enc, M=7, bits_per_heap=3, include_nim_sum=ns, symmetry=sym,
            estimator_mode="exact_statevector", kernel_backend="manual", validate=False,
        )
        kernels.append({"encoding": enc, "symmetry": sym, "includeNimSum": ns, "K": K})

    return rng, {"circuits": circuits, "encodings": enc_cases, "kernels": kernels}


def export_content() -> dict[str, Any]:
    return {
        "encodingExplanations": content.ENCODING_EXPLANATIONS,
        "ansatzExplanations": content.ANSATZ_EXPLANATIONS,
        "czStrategyExplanations": content.CZ_STRATEGY_EXPLANATIONS,
        "vqcReadoutMarkdown": content.VQC_READOUT_MARKDOWN,
        "resultsPageChartCaption": content.RESULTS_PAGE_CHART_CAPTION,
        "noisePagePlotFootnote": content.NOISE_PAGE_PLOT_FOOTNOTE,
        "parityFeaturesMarkdown": content.PARITY_FEATURES_MARKDOWN,
        "pageTitles": content.PAGE_TITLES,
        "pageBlurbs": content.PAGE_BLURBS,
        "faq": [{"q": q, "a": a} for q, a in content.FAQ],
        "demoEncodings": list(content.DEMO_ENCODINGS),
        "featureSetDescriptions": FEATURE_SET_DESCRIPTIONS,
        "parityAblationFeatureSets": list(PARITY_ABLATION_FEATURE_SETS),
    }


def main() -> None:
    vqc_models, vqc_fx = export_vqc()
    qsvm_models, qsvm_fx = export_qsvm()
    classical_models, classical_fx, probe = export_classical()
    figures, tables, pca_params = export_figures_and_tables()
    tables["classicalProbe"] = probe
    rng, circuit_fx = export_rng(pca_params)

    data_dir = WEB / "public" / "data"
    _write(data_dir / "models.json", {"vqc": vqc_models, "qsvm": qsvm_models, "classical": classical_models})
    _write(data_dir / "figures.json", figures)
    _write(data_dir / "tables.json", tables)
    _write(data_dir / "content.json", export_content())
    _write(data_dir / "rng.json", rng)
    _write(
        WEB / "tests" / "fixtures" / "parity.json",
        {
            "states": ALL_STATES,
            "vqc": vqc_fx,
            "qsvm": qsvm_fx,
            "classical": classical_fx,
            **circuit_fx,
        },
    )


if __name__ == "__main__":
    main()
