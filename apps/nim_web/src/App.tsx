import { Component, type ReactNode, useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Loading } from "./components/ui";
import { useData } from "./data";
import { EncodingPage, ParityFeaturesPage, QsvmPage, VqcPage } from "./pages/interactive";
import { ClassicalPage, DataPage, FaqPage, NoisePage, ProblemPage, ResultsPage, TrainingPage } from "./pages/simple";
import { PlayPage } from "./play/PlayPage";
import { SessionProvider } from "./store";

const LEARN: { path: string; title: string; element: () => ReactNode }[] = [
  { path: "problem", title: "The problem", element: () => <ProblemPage /> },
  { path: "data", title: "Data", element: () => <DataPage /> },
  { path: "classical-features", title: "Classical features", element: () => <ParityFeaturesPage /> },
  { path: "encoding", title: "Encoding", element: () => <EncodingPage /> },
  { path: "classical-baselines", title: "Classical baselines", element: () => <ClassicalPage /> },
  { path: "vqc", title: "VQC architecture", element: () => <VqcPage /> },
  { path: "qsvm", title: "QSVM architecture", element: () => <QsvmPage /> },
  { path: "training", title: "Training", element: () => <TrainingPage /> },
  { path: "noise", title: "Noise & device", element: () => <NoisePage /> },
  { path: "results", title: "Results", element: () => <ResultsPage /> },
  { path: "faq", title: "FAQ", element: () => <FaqPage /> },
];

const REPO_URL = "https://github.com/gelbh/comp47950-qml-project";

function Sidebar({ open, onNavigate }: { open: boolean; onNavigate: () => void }) {
  return (
    <nav className={`sidebar ${open ? "open" : ""}`} aria-label="Pages">
      <NavLink to="/" className="brand" onClick={onNavigate}>
        <span className="brand-mark" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
        <span>
          <span className="brand-title">Nim × QML</span>
          <span className="brand-sub">COMP47950 demo</span>
        </span>
      </NavLink>
      <div className="nav-group">
        <span className="nav-heading">Demo</span>
        <NavLink to="/" end onClick={onNavigate}>
          Play
        </NavLink>
      </div>
      <div className="nav-group">
        <span className="nav-heading">Learn</span>
        {LEARN.map((p, i) => (
          <NavLink key={p.path} to={`/learn/${p.path}`} onClick={onNavigate}>
            <span className="nav-num">{String(i + 1).padStart(2, "0")}</span>
            {p.title}
          </NavLink>
        ))}
      </div>
      <div className="sidebar-foot">
        <a href={REPO_URL} target="_blank" rel="noreferrer">
          Source on GitHub ↗
        </a>
        <span>Models run in your browser.</span>
      </div>
    </nav>
  );
}

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    const title = LEARN.find((p) => pathname.endsWith(`/${p.path}`))?.title;
    document.title = title ? `${title} · Nim QML demo` : "Nim QML demo";
  }, [pathname]);
  return null;
}

class ErrorBoundary extends Component<{ children: ReactNode }, { error?: Error }> {
  state: { error?: Error } = {};
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (this.state.error) {
      return (
        <div className="callout warning" role="alert">
          <strong>Something went wrong.</strong> {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

function Shell() {
  const models = useData("models");
  const [menuOpen, setMenuOpen] = useState(false);
  if (!models) return <Loading />;
  return (
    <SessionProvider models={models}>
      <ScrollToTop />
      <div className="layout">
        <header className="topbar">
          <button
            type="button"
            className="menu-btn"
            aria-expanded={menuOpen}
            aria-label="Toggle navigation"
            onClick={() => setMenuOpen((o) => !o)}
          >
            <span />
            <span />
            <span />
          </button>
          <span className="topbar-title">Nim × QML</span>
        </header>
        <Sidebar open={menuOpen} onNavigate={() => setMenuOpen(false)} />
        <main className="main">
          <ErrorBoundary>
            <Routes>
              <Route path="/" element={<PlayPage models={models} />} />
              {LEARN.map((p) => (
                <Route key={p.path} path={`/learn/${p.path}`} element={p.element()} />
              ))}
              <Route path="*" element={<NotFound />} />
            </Routes>
          </ErrorBoundary>
        </main>
      </div>
    </SessionProvider>
  );
}

function NotFound() {
  return (
    <div className="page-header">
      <h1>Page not found</h1>
      <p className="lede">
        <NavLink to="/">Back to Play</NavLink>
      </p>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ErrorBoundary>
        <Shell />
      </ErrorBoundary>
    </BrowserRouter>
  );
}
