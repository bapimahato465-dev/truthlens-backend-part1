import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import Dashboard from "./pages/Dashboard";
import Analyze from "./pages/Analyze";

function linkClass({ isActive }) {
  return isActive
    ? "font-semibold text-blue-600"
    : "text-gray-600 hover:text-blue-600";
}

export default function App() {
  return (
    <BrowserRouter>
      <nav className="flex items-center gap-6 bg-white px-8 py-4 shadow">
        <span className="text-xl font-bold text-blue-600">TruthLens</span>
        <NavLink to="/" end className={linkClass}>
          Dashboard
        </NavLink>
        <NavLink to="/analyze" className={linkClass}>
          Analyze
        </NavLink>
      </nav>

      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/analyze" element={<Analyze />} />
      </Routes>
    </BrowserRouter>
  );
}