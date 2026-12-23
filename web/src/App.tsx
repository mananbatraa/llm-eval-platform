import { BrowserRouter, Link, NavLink, Route, Routes } from "react-router";
import { ComparePage } from "./pages/ComparePage";
import { ReviewPage } from "./pages/ReviewPage";
import { RunPage } from "./pages/RunPage";
import { SuitePage } from "./pages/SuitePage";
import { SuitesPage } from "./pages/SuitesPage";

export function AppRoutes() {
  return (
    <div className="shell">
      <nav className="topbar">
        <Link to="/" className="brand">
          <img src="/favicon.svg" alt="" width={22} height={22} /> llm-eval
        </Link>
        <NavLink to="/" end>
          Suites
        </NavLink>
        <a href="/docs" target="_blank" rel="noreferrer">
          API docs
        </a>
      </nav>
      <main>
        <Routes>
          <Route path="/" element={<SuitesPage />} />
          <Route path="/suites/:name" element={<SuitePage />} />
          <Route path="/runs/:id" element={<RunPage />} />
          <Route path="/runs/:id/review" element={<ReviewPage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="*" element={<p>Page not found. <Link to="/">Back to suites</Link></p>} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
