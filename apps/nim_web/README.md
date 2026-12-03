# Nim QML web demo

Static React site for the COMP47950 demo, live at **[nim.gelbhart.dev](https://nim.gelbhart.dev)**. It replaces the Streamlit app in [`apps/nim_demo/`](../nim_demo/README.md) with the same Play page (You vs Model and Model vs Model) and the same eleven Learn pages.

Every model runs in the browser. The VQC is a small statevector simulator, the QSVM computes its kernel rows against the exported support vectors, and the classical baselines (logistic regression, RBF SVM, random forest) are evaluated from exported weights. There is no backend; Cloudflare Workers serves the built files as static assets.

## Layout

| Path | Contents |
| --- | --- |
| `src/lib/` | Nim rules, circuit builder, statevector simulator, encodings, model inference, chart builders |
| `src/play/` | Play page state, match setup, explanation panel |
| `src/pages/` | Learn pages (`simple.tsx` for static ones, `interactive.tsx` for the encoding, VQC, QSVM and feature pages) |
| `src/components/` | Plotly wrapper, Markdown with KaTeX, board, SVG circuit drawer, form controls |
| `public/data/` | JSON exported from the notebook cache: model payloads, Plotly figures, tables, page copy, RNG tables |
| `scripts/export_data.py` | Writes `public/data/*.json` and the parity fixtures from `notebooks/.workflow_cache/` |
| `tests/parity.test.ts` | Checks the TypeScript port against Qiskit and scikit-learn on all 512 states |

## Develop

Node 20.19+ (20.x) or 22.12+, as required by Vite 8:

```bash
cd apps/nim_web
npm install
npm run dev
```

Checks before a deploy:

```bash
npm run check   # Biome format and lint
npm test        # parity suite against the Python fixtures
npm run build   # tsc and Vite production build
```

## Refresh data after re-running the notebook

The export reuses the Streamlit app's loaders and figure functions, so it needs the Qiskit environment (`make env-qiskit` once):

```bash
cd apps/nim_web
npm run export
npm test
```

`npm test` must pass after an export. A failure means the TypeScript inference no longer matches the Python models, for example after a change to the circuit layout or feature set.

The export rewrites tracked files, and `npm run deploy` does not run it. Commit `public/data/*.json` and `tests/fixtures/parity.json` together with the updated `notebooks/.workflow_cache/` files, then deploy. A deploy from a checkout without those commits would publish the old data.

## Deploy

The Worker is `nim-qml`, configured in `wrangler.jsonc` with the `nim.gelbhart.dev` custom domain and single-page-app fallback for client-side routes.

Deploys are automatic. The `nim-web` GitHub Actions workflow (`.github/workflows/nim-web.yml`) runs `npm run check`, `npm test` and `npm run build` on every pull request that touches `apps/nim_web`. On a push to `main` it runs the same checks and then deploys the built site. It needs a `CLOUDFLARE_API_TOKEN` repository secret holding a Cloudflare API token made from the "Edit Cloudflare Workers" template. The workflow can also be started by hand from the Actions tab.

To deploy from a local machine instead, log Wrangler in to the Cloudflare account that owns `gelbhart.dev` and run:

```bash
npm run deploy
```

After a deploy, open the site and check:

| Area | Check |
| --- | --- |
| Play, against VQC, QSVM and Classical | Train-size dropdown is populated and a full game finishes |
| Play, Model vs Model | Auto-play runs to a winner |
| Learn: Classical baselines, VQC, QSVM, Training | Plots and tables render |
| Learn: Noise and device, Results | IBM device bars are present |
| Browser console | No errors on any route |

## Differences from the Streamlit app

- Finite-shot VQC sampling uses a seeded pseudo-random multinomial in the browser, so shot counts match the Streamlit app in distribution but not draw for draw. Exact class probabilities are identical.
- Inference timings are measured in the visitor's browser, so they differ from the Python timings.
