import { useLayoutEffect, useState } from "react";

export default function ThemeToggle() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme);
  const next = theme === "dark" ? "light" : "dark";

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    const paper = getComputedStyle(document.documentElement).getPropertyValue("--paper").trim();
    document.querySelector('meta[name="theme-color"]').content = paper;
  }, [theme]);

  function toggle() {
    setTheme(next);
    try {
      localStorage.setItem("crease-theme", next);
    } catch { /* The choice still applies for this visit. */ }
  }

  return <button type="button" className="theme-toggle" onClick={toggle} aria-label={`Switch to ${next} theme`}>
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {next === "dark"
        ? <path d="M20.5 13.1A8.6 8.6 0 0 1 10.9 3.5a8.6 8.6 0 1 0 9.6 9.6Z"/>
        : <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></>}
    </svg>
    {next === "dark" ? "Dark" : "Light"}
  </button>;
}
