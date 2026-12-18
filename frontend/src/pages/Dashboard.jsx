import { useEffect, useState } from "react";
import {
  PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
} from "recharts";

const API = "http://127.0.0.1:8000";

const COLORS = {
  real: "#16a34a",
  suspicious: "#f59e0b",
  fake: "#dc2626",
};

const BADGE = {
  real: "bg-green-100 text-green-700",
  suspicious: "bg-amber-100 text-amber-700",
  fake: "bg-red-100 text-red-700",
};

function StatCard({ title, value, color }) {
  return (
    <div className="rounded-xl bg-white p-5 shadow">
      <p className="text-sm text-gray-500">{title}</p>
      <p className={`mt-1 text-3xl font-bold ${color}`}>{value}</p>
    </div>
  );
}

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");

  function loadData() {
    fetch(`${API}/api/stats`)
      .then((res) => res.json())
      .then((json) => setStats(json))
      .catch((err) => setError(err.message));

    fetch(`${API}/api/history`)
      .then((res) => res.json())
      .then((json) => setHistory(json))
      .catch((err) => setError(err.message));
  }

  useEffect(() => {
    loadData();
  }, []);

  function deleteScan(id) {
    if (!window.confirm("Are you sure you want to delete this scan?")) return;
    fetch(`${API}/api/history/${id}`, { method: "DELETE" })
      .then(() => loadData())
      .catch((err) => setError(err.message));
  }

  if (error) {
    return <p className="p-8 text-red-600">Error: {error}</p>;
  }
  if (!stats) {
    return <p className="p-8">Loading...</p>;
  }

  const summary = stats.summary || {};
  const pieData = [
    { name: "Real", key: "real", value: summary.real || 0 },
    { name: "Suspicious", key: "suspicious", value: summary.suspicious || 0 },
    { name: "Fake", key: "fake", value: summary.fake || 0 },
  ];

  const barData = Object.entries(stats.by_kind || {}).map(([name, count]) => ({
    name,
    count,
  }));

  return (
    <div className="min-h-screen bg-gray-100 p-8">
      <h1 className="text-3xl font-bold text-blue-600">Dashboard</h1>
      <p className="mb-6 text-gray-500">Overview of all your scans</p>

      {/* Top 4 cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Total Scans" value={stats.total_scans} color="text-gray-800" />
        <StatCard title="Real" value={summary.real || 0} color="text-green-600" />
        <StatCard title="Suspicious" value={summary.suspicious || 0} color="text-amber-500" />
        <StatCard title="Fake" value={summary.fake || 0} color="text-red-600" />
      </div>

      {/* Charts */}
      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl bg-white p-5 shadow">
          <h2 className="mb-2 font-semibold">Real vs Suspicious vs Fake</h2>
          {stats.total_scans === 0 ? (
            <p className="text-gray-500">No scans yet.</p>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={90}>
                  {pieData.map((item) => (
                    <Cell key={item.key} fill={COLORS[item.key]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="rounded-xl bg-white p-5 shadow">
          <h2 className="mb-2 font-semibold">Scans by type</h2>
          {barData.length === 0 ? (
            <p className="text-gray-500">No scans yet.</p>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={barData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="count" fill="#2563eb" />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      <p className="mt-6 text-sm text-gray-500">
        Most checked type: <b>{stats.most_checked_modality || "-"}</b>
      </p>

      {/* Recent scans table */}
      <div className="mt-6 rounded-xl bg-white p-5 shadow">
        <h2 className="mb-3 font-semibold">Recent scans</h2>
        {history.length === 0 ? (
          <p className="text-gray-500">No scans yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b text-gray-500">
                  <th className="py-2 pr-4">ID</th>
                  <th className="py-2 pr-4">Type</th>
                  <th className="py-2 pr-4">File</th>
                  <th className="py-2 pr-4">Verdict</th>
                  <th className="py-2 pr-4">Confidence</th>
                  <th className="py-2 pr-4">Date</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.id} className="border-b last:border-0">
                    <td className="py-2 pr-4">#{item.id}</td>
                    <td className="py-2 pr-4 capitalize">{item.kind}</td>
                    <td className="max-w-xs truncate py-2 pr-4">{item.filename}</td>
                    <td className="py-2 pr-4">
                      <span
                        className={`rounded-full px-3 py-1 text-xs font-semibold ${
                          BADGE[(item.verdict || "").toLowerCase()] || "bg-gray-100 text-gray-700"
                        }`}
                      >
                        {item.verdict}
                      </span>
                    </td>
                    <td className="py-2 pr-4">{(item.confidence * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-4">
                      {new Date(item.created_at).toLocaleString("en-IN")}
                    </td>
                    <td className="py-2">
                      <a
                        href={`${API}/api/report/${item.id}`}
                        className="mr-3 text-blue-600 hover:underline"
                      >
                        PDF
                      </a>
                      <button
                        onClick={() => deleteScan(item.id)}
                        className="text-red-600 hover:underline"
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}