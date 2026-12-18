import { useEffect, useRef, useState } from "react";

const API = "http://127.0.0.1:8000";

const TABS = [
  { key: "image", label: "Image", kind: "file", accept: "image/*", endpoint: "/api/analyze/image", icon: "🖼️" },
  { key: "video", label: "Video", kind: "file", accept: "video/*", endpoint: "/api/analyze/video", icon: "🎬" },
  { key: "audio", label: "Audio", kind: "file", accept: "audio/*", endpoint: "/api/analyze/audio", icon: "🎧" },
  { key: "pdf", label: "PDF", kind: "file", accept: "application/pdf", endpoint: "/api/analyze/pdf", icon: "📄" },
  { key: "qr", label: "QR", kind: "file", accept: "image/*", endpoint: "/api/analyze/qr", icon: "🔳" },
  { key: "text", label: "Text", kind: "text", endpoint: "/api/analyze/text", field: "text" },
  { key: "url", label: "URL", kind: "url", endpoint: "/api/analyze/url", field: "url" },
];

const BADGE = {
  real: "bg-green-100 text-green-700",
  suspicious: "bg-amber-100 text-amber-700",
  fake: "bg-red-100 text-red-700",
};

function pct(value) {
  if (typeof value !== "number") return "-";
  return (value * 100).toFixed(1) + "%";
}

function Bar({ label, value, color }) {
  const width = Math.max(0, Math.min(100, (value || 0) * 100));
  return (
    <div className="mb-3">
      <div className="mb-1 flex justify-between text-sm">
        <span className="text-gray-600">{label}</span>
        <span className="font-semibold">{pct(value)}</span>
      </div>
      <div className="h-2 w-full rounded-full bg-gray-200">
        <div className={"h-2 rounded-full " + color} style={{ width: width + "%" }} />
      </div>
    </div>
  );
}

function Section({ title, children }) {
  return (
    <div className="mt-6">
      <h3 className="mb-2 font-semibold text-gray-800">{title}</h3>
      {children}
    </div>
  );
}

function cleanForDisplay(obj) {
  return JSON.parse(
    JSON.stringify(obj, function (key, value) {
      if (typeof value === "string" && value.length > 200) {
        return "[long data hidden]";
      }
      return value;
    })
  );
}

function ResultCard({ result }) {
  const verdict = result.verdict;
  const confidence = result.confidence;
  const scanId = result.id || result.scan_id || result.analysis_id;
  const ela = result.ela;
  const exif = result.exif;
  const reasons = result.reasons;
  const hasImages = result.heatmap || (ela && ela.image);

  return (
    <div className="mt-6 max-w-3xl rounded-xl bg-white p-6 shadow">
      <h2 className="mb-4 text-lg font-semibold">Result</h2>

      <div className="flex flex-wrap items-center gap-4">
        {verdict && (
          <span
            className={
              "rounded-full px-5 py-1.5 text-base font-bold " +
              (BADGE[String(verdict).toLowerCase()] || "bg-gray-100 text-gray-700")
            }
          >
            {verdict}
          </span>
        )}
        {typeof confidence === "number" && (
          <div>
            <p className="text-3xl font-bold leading-none">{pct(confidence)}</p>
            <p className="text-xs text-gray-500">confidence</p>
          </div>
        )}
        {scanId && (
          <a
            href={API + "/api/report/" + scanId}
            className="ml-auto rounded-lg border border-blue-600 px-4 py-2 text-sm font-semibold text-blue-600 hover:bg-blue-50"
          >
            Download PDF report
          </a>
        )}
      </div>

      {(typeof result.real_probability === "number" ||
        typeof result.fake_probability === "number") && (
        <Section title="Model probabilities">
          <Bar label="Real" value={result.real_probability} color="bg-green-500" />
          <Bar label="Fake" value={result.fake_probability} color="bg-red-500" />
          {typeof result.combined_score === "number" && (
            <Bar label="Combined score (all checks together)" value={result.combined_score} color="bg-blue-500" />
          )}
        </Section>
      )}

      {Array.isArray(reasons) && reasons.length > 0 && (
        <Section title="Why this verdict?">
          <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700">
            {reasons.map((r, i) => (
              <li key={i}>{typeof r === "string" ? r : JSON.stringify(r)}</li>
            ))}
          </ul>
        </Section>
      )}

      {hasImages && (
        <Section title="Visual analysis">
          <div className="grid gap-4 sm:grid-cols-2">
            {result.heatmap && (
              <div>
                <img src={result.heatmap} alt="heatmap" className="w-full rounded-lg border" />
                <p className="mt-1 text-xs text-gray-500">Heatmap: areas the model focused on</p>
              </div>
            )}
            {ela && ela.image && (
              <div>
                <img src={ela.image} alt="ELA" className="w-full rounded-lg border" />
                <p className="mt-1 text-xs text-gray-500">
                  ELA (Error Level Analysis)
                  {typeof ela.score === "number" ? " - score " + ela.score : ""}
                </p>
              </div>
            )}
          </div>
        </Section>
      )}

      {exif && (
        <Section title="EXIF metadata">
          <p className="text-sm text-gray-700">
            Camera metadata present: <b>{exif.present ? "Yes" : "No"}</b>
            {typeof exif.score === "number" ? "  |  score " + exif.score : ""}
          </p>
          {Array.isArray(exif.flags) && exif.flags.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-amber-700">
              {exif.flags.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          )}
        </Section>
      )}

      <Section title="Details">
        <div className="grid gap-2 text-sm text-gray-700 sm:grid-cols-2">
          {result.kind && (
            <p>
              Type: <b className="capitalize">{result.kind}</b>
            </p>
          )}
          {result.filename && (
            <p>
              File: <b>{result.filename}</b>
            </p>
          )}
          {typeof result.face_detected === "boolean" && (
            <p>
              Face detected: <b>{result.face_detected ? "Yes" : "No"}</b>
            </p>
          )}
          {result.model_id && (
            <p className="break-all">
              Model: <b>{result.model_id}</b>
            </p>
          )}
          {typeof result.elapsed_ms === "number" && (
            <p>
              Time taken: <b>{(result.elapsed_ms / 1000).toFixed(1)} s</b>
            </p>
          )}
        </div>
      </Section>

      <details className="mt-6">
        <summary className="cursor-pointer text-sm text-gray-500">Show raw response</summary>
        <pre className="mt-2 max-h-72 overflow-auto rounded-lg bg-gray-100 p-4 text-xs">
          {JSON.stringify(cleanForDisplay(result), null, 2)}
        </pre>
      </details>
    </div>
  );
}

export default function Analyze() {
  const [tabKey, setTabKey] = useState("image");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  const tab = TABS.find((t) => t.key === tabKey);

  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function switchTab(key) {
    setTabKey(key);
    setFile(null);
    setText("");
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  function pickFile(f) {
    if (!f) return;
    setError("");
    setResult(null);
    setFile(f);
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    pickFile(e.dataTransfer.files[0]);
  }

  async function handleSubmit() {
    setError("");
    setResult(null);

    if (tab.kind === "file" && !file) {
      setError("Please choose a file first.");
      return;
    }
    if (tab.kind !== "file" && !text.trim()) {
      setError("Please enter something first.");
      return;
    }

    setLoading(true);
    try {
      let res;
      if (tab.kind === "file") {
        const formData = new FormData();
        formData.append("file", file);
        res = await fetch(API + tab.endpoint, { method: "POST", body: formData });
      } else {
        const body = {};
        body[tab.field] = text;
        res = await fetch(API + tab.endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      }

      const json = await res.json();
      if (!res.ok) {
        setError("Error " + res.status + ": " + JSON.stringify(json.detail || json));
      } else {
        setResult(json);
      }
    } catch (err) {
      setError("Could not connect to the backend: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  const dropBoxClass =
    "flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition " +
    (dragging
      ? "border-blue-600 bg-blue-50"
      : "border-gray-300 bg-gray-50 hover:border-blue-400 hover:bg-blue-50");

  return (
    <div className="min-h-screen bg-gray-100 p-8">
      <h1 className="text-3xl font-bold text-blue-600">Analyze</h1>
      <p className="mb-6 text-gray-500">Check an image, video, audio, PDF, QR code, text or link</p>

      <div className="max-w-3xl rounded-xl bg-white p-6 shadow">
        <div className="mb-4 flex flex-wrap gap-2">
          {TABS.map((t) => (
            <button
              key={t.key}
              onClick={() => switchTab(t.key)}
              className={
                "rounded-lg px-4 py-2 text-sm font-semibold " +
                (tabKey === t.key
                  ? "bg-blue-600 text-white"
                  : "bg-gray-100 text-gray-700 hover:bg-gray-200")
              }
            >
              {t.label}
            </button>
          ))}
        </div>

        {tab.kind === "file" && (
          <div>
            <input
              ref={inputRef}
              type="file"
              accept={tab.accept}
              className="hidden"
              onChange={(e) => pickFile(e.target.files[0])}
            />

            <div
              onClick={() => inputRef.current.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              className={dropBoxClass}
            >
              {file ? (
                <div className="flex flex-col items-center">
                  {preview ? (
                    <img src={preview} alt="preview" className="max-h-56 rounded-lg border" />
                  ) : (
                    <div className="text-5xl">{tab.icon}</div>
                  )}
                  <p className="mt-3 text-sm text-gray-700">{file.name}</p>
                  <p className="text-xs text-gray-500">
                    Click here or drop a new file to change it
                  </p>
                </div>
              ) : (
                <div className="flex flex-col items-center">
                  <div className="text-5xl">{tab.icon}</div>
                  <p className="mt-3 font-semibold text-gray-700">
                    Drag and drop a {tab.label.toLowerCase()} file here
                  </p>
                  <p className="text-sm text-gray-500">
                    or click to choose one from your computer
                  </p>
                </div>
              )}
            </div>

            {file && (
              <button
                onClick={() => {
                  setFile(null);
                  setResult(null);
                  if (inputRef.current) inputRef.current.value = "";
                }}
                className="mt-2 text-sm text-red-600 hover:underline"
              >
                Remove file
              </button>
            )}
          </div>
        )}

        {tab.kind === "text" && (
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={6}
            placeholder="Paste a news article or message here..."
            className="w-full rounded-lg border p-3 text-sm"
          />
        )}

        {tab.kind === "url" && (
          <input
            type="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="https://example.com/some-news-article"
            className="w-full rounded-lg border p-3 text-sm"
          />
        )}

        <button
          onClick={handleSubmit}
          disabled={loading}
          className="mt-4 rounded-lg bg-blue-600 px-6 py-2 font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
        >
          {loading ? "Analyzing... this may take a moment" : "Analyze"}
        </button>

        {error && (
          <p className="mt-4 break-words rounded-lg bg-red-50 p-3 text-sm text-red-700">
            {error}
          </p>
        )}
      </div>

      {result && <ResultCard result={result} />}
    </div>
  );
}