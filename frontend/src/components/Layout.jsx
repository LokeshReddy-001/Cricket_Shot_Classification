import { useEffect, useState } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import { getHealth } from "../services/api";
import ThemeToggle from "./ThemeToggle";

export function Layout() {
  const { pathname } = useLocation();
  useEffect(() => {
    if (pathname !== "/analyze") window.scrollTo(0, 0);
  }, [pathname]);
  const [health, setHealth] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal).then(setHealth).catch(() => {});
    return () => controller.abort();
  }, []);
  return <div className="app-shell">
    <header className="topbar">
      <Link className="brand" to="/" aria-label="Crease home"><span className="brand-mark">C</span><span>crease<span className="brand-dot">.</span></span></Link>
      <div className="topbar-meta"><span className="beta-tag"><span className="live-dot"/>BETA</span><span className="edition">SHOT ANALYSIS&nbsp; / &nbsp;01</span><ThemeToggle/></div>
    </header>
    <main><Outlet context={health}/>
      <footer className="page-footer"><span>BUILT FOR THE LOVE OF THE GAME.</span><span>10 SHOT TYPES &nbsp;·&nbsp; ONE MOMENT AT A TIME</span></footer>
    </main>
  </div>;
}

export function Intro() {
  return <section className="intro">
    <div className="eyebrow"><span className="eyebrow-line"/>YOUR GAME, IN FRAME</div>
    <h1>Every shot tells<br/>a <span>story.</span></h1>
    <p className="intro-copy">Upload a highlight video.</p>
  </section>;
}

export function Readout({ children, ready }) {
  return <aside className="result-card" aria-live="polite">
    <div className="card-heading result-heading"><div><span className="step-label">02 <span>/ READOUT</span></span><h2>The call</h2></div><span className="result-spark">✳</span></div>
    {children}
    <div className="result-footer"><span className="model-indicator"><span className="live-dot"/>{ready ? "MODEL READY" : "MODEL STATUS UNAVAILABLE"}</span><span>EFFNET · TEMPORAL ATTENTION</span></div>
  </aside>;
}
