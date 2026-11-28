import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import {
  Activity,
  Boxes,
  CalendarDays,
  ChartNoAxesCombined,
  CircuitBoard,
  Clock3,
  Download,
  FlaskConical,
  Layers3,
  LayoutDashboard,
  Maximize,
  Menu,
  Network,
  RadioTower,
  RefreshCw,
  Settings2,
  ShieldAlert,
  Unplug,
  Waypoints,
  X,
  Zap,
} from "lucide-react";
import { baseUrl, download, probe, request } from "./api";
import { Button } from "./Button";
import { Twin, Inspector } from "./Twin";
import { Explain, Forecast, Risk, Timeline } from "./Charts";
import {
  clock,
  hourly,
  mw,
  type Meta,
  type Models,
  type Plan,
  type View,
} from "./types";
import snapshot from "./demo.json";

const pages = [
  {
    id: "overview",
    name: "System overview",
    icon: LayoutDashboard,
    desc: "Station demand, feeder risk and dispatch in one operating view.",
  },
  {
    id: "digital-twin",
    name: "Grid digital twin",
    icon: Network,
    desc: "Explore station topology and inspect individual feeder forecasts.",
  },
  {
    id: "forecast",
    name: "Demand forecast",
    icon: ChartNoAxesCombined,
    desc: "Compare hourly model estimates with the station supply envelope.",
  },
  {
    id: "risk",
    name: "Trip risk",
    icon: ShieldAlert,
    desc: "Inspect six-hour trip probabilities and classifier flags.",
  },
  {
    id: "dispatch",
    name: "Shedding plan",
    icon: Layers3,
    desc: "Review the optimizer’s day-ahead switching schedule.",
  },
  {
    id: "scenarios",
    name: "Scenario simulator",
    icon: FlaskConical,
    desc: "Evaluate how a change in station supply affects the dispatch plan.",
  },
  {
    id: "models",
    name: "Model insights",
    icon: Boxes,
    desc: "Inspect validation scores and the features behind each model.",
  },
];
const activePage = () =>
  pages.find((p) => "/" + p.id === location.pathname)?.id || "overview";
const defaultBase =
  import.meta.env.VITE_API_BASE_URL ||
  (location.protocol === "http:" ? "http://127.0.0.1:8000" : "");
const demoMeta: Meta = {
  stations: ["GS1"],
  windows: [{ window_id: 0, date: "2026-07-08" }],
  errors: {},
};
function Spark({
  series,
  color,
}: {
  series: (number | null)[];
  color: string;
}) {
  const data = series.filter((n): n is number => n !== null);
  if (data.length < 2) return null;
  const min = Math.min(...data),
    max = Math.max(...data);
  const pts = data
    .map(
      (n, i) =>
        (i * 76) / (data.length - 1) +
        "," +
        (23 - ((n - min) / (max - min || 1)) * 19),
    )
    .join(" ");
  return (
    <svg className="spark" aria-hidden viewBox="0 0 80 28">
      <polyline
        points={pts}
        fill="none"
        stroke={color}
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
    </svg>
  );
}
function Summary({ v, h }: { v: View; h: number }) {
  const load = hourly(v),
    risk = v.risk.filter((r) => r.block === Math.floor(h / 6)),
    plan = v.plan.filter((r) => r.hour === h);
  const cards = [
    {
      label: "Forecast demand",
      num: mw(load[h] ?? undefined),
      unit: "MW",
      icon: Activity,
      sub: "Station total",
      series: load,
      color: "#5dd9b4",
    },
    {
      label: "Available supply",
      num: mw(v.supply.find((s) => s.hour === h)?.available_mw),
      unit: "MW",
      icon: Zap,
      sub: "Supply envelope",
      series: v.supply.map((s) => s.available_mw),
      color: "#eaba67",
    },
    {
      label: "Flagged feeders",
      num: risk.length ? risk.filter((r) => r.trip_flag).length : "—",
      unit: "/ " + v.feeders.length,
      icon: ShieldAlert,
      sub: "Current 6 h block",
      series: v.risk.length
        ? [0, 1, 2, 3].map(
            (b) => v.risk.filter((r) => r.block === b && r.trip_flag).length,
          )
        : [],
      color: "#e59a76",
    },
    {
      label: "Scheduled off",
      num: plan.length ? plan.filter((r) => r.shed).length : "—",
      unit: "feeders",
      icon: CircuitBoard,
      sub: "Selected hour",
      series: v.plan.length
        ? load.map(
            (_, h) => v.plan.filter((r) => r.hour === h && r.shed).length,
          )
        : [],
      color: "#a9b9dc",
    },
  ];
  return (
    <div className="kpis">
      {cards.map((c) => (
        <div className="kpi" key={c.label}>
          <div>
            <c.icon size={16} color={c.color} />
            {c.label}
          </div>
          <strong>
            {c.num} <em>{c.unit}</em>
          </strong>
          <small>{c.sub}</small>
          <Spark series={c.series} color={c.color} />
        </div>
      ))}
    </div>
  );
}
function Scenario({
  v,
  base,
  enabled,
}: {
  v: View;
  base: string;
  enabled: boolean;
}) {
  const [inspection, inspect] = useState<{ id: string; hour: number } | null>(
    null,
  );
  const [factor, setFactor] = useState(100),
    [token, setToken] = useState(""),
    [plan, setPlan] = useState<Plan[] | null>(null),
    [err, setErr] = useState(""),
    [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true);
    setErr("");
    setPlan(null);
    try {
      const r = await request<{ plan: Plan[] }>(base, "/scenarios", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer " + token,
        },
        body: JSON.stringify({
          window: v.window,
          station: v.station,
          supply_pct: factor,
        }),
      });
      setPlan(r.plan);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <section className="panel scenario">
        <div className="eyeline">TASK C OPTIMIZER</div>
        <h2>Supply sensitivity</h2>
        <p>
          Scale the selected station’s available supply and replay the 24-hour
          plan.
        </p>
        <label>
          Supply multiplier <b>{factor}%</b>
          <input
            type="range"
            min="50"
            max="150"
            value={factor}
            disabled={busy}
            onChange={(e) => {
              setFactor(+e.target.value);
              setPlan(null);
            }}
          />
        </label>
        <label>
          Operator token
          <input
            type="password"
            autoComplete="off"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            placeholder="Session only"
          />
        </label>
        <Button
          variant="primary"
          disabled={!enabled || !token || busy || !v.plan.length}
          onClick={run}
        >
          <FlaskConical size={16} />
          {busy ? "Running planner…" : "Run scenario"}
        </Button>
        {!enabled && <p>Connect to the local backend to run a scenario.</p>}
        {err && <p role="alert">{err}</p>}
        {plan && (
          <p role="status">
            Scheduled feeder-hours at {factor}% supply:{" "}
            <b>{plan.filter((r) => r.shed).length}</b> · Baseline:{" "}
            {v.plan.filter((r) => r.shed).length}
          </p>
        )}
      </section>
      {plan && (
        <>
          <Timeline
            v={v}
            plan={plan}
            select={(id, hour) => inspect({ id, hour })}
          />
          {inspection && (
            <section className="panel scenario">
              <div className="eyeline">SCENARIO DISPATCH</div>
              <h2>
                {inspection.id} · {clock(inspection.hour)} PKT
              </h2>
              <p>
                {plan.find(
                  (r) =>
                    r.feeder_id === inspection.id && r.hour === inspection.hour,
                )?.shed
                  ? "Scheduled off"
                  : "Planned on"}{" "}
                at {factor}% supply.
              </p>
            </section>
          )}
        </>
      )}
    </>
  );
}
function Downloads({ base, enabled }: { base: string; enabled: boolean }) {
  const [busy, setBusy] = useState(""),
    [error, setError] = useState("");
  async function get(name: string) {
    setBusy(name);
    setError("");
    try {
      await download(base, name);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }
  return (
    <div
      className="downloads"
      title={
        enabled
          ? "Download submission_a/b/c.csv generated by the models for the loaded folder"
          : "Connect the backend to download the submission files"
      }
    >
      <Download size={15} />
      {(["a", "b", "c"] as const).map((k) => {
        const name = `submission_${k}.csv`;
        return (
          <Button
            key={k}
            disabled={!enabled || !!busy}
            aria-label={"Download " + name}
            onClick={() => void get(name)}
          >
            {busy === name ? "…" : k.toUpperCase()}
          </Button>
        );
      })}
      {error && <small className="download-error">{error}</small>}
    </div>
  );
}

function Connection({
  base,
  accept,
  close,
  demo,
  reconnect,
}: {
  base: string;
  accept: (v: string) => void;
  close: () => void;
  demo: () => void;
  reconnect: () => void;
}) {
  const [value, setValue] = useState(base),
    [err, setErr] = useState(""),
    [busy, setBusy] = useState(false);
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  async function save() {
    setBusy(true);
    setErr("");
    try {
      const url = baseUrl(value.trim());
      await probe(url);
      accept(url);
    } catch (e) {
      setErr(
        (e as Error).message +
          " Check the laptop, tunnel and allowed frontend origin.",
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <dialog ref={ref} onCancel={close}>
      <div className="panel-head">
        <div>
          <div className="eyeline">OPERATOR SETTINGS</div>
          <h2>Backend connection</h2>
        </div>
        <Button aria-label="Close settings" onClick={close}>
          <X size={17} />
        </Button>
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <p>Enter the HTTPS tunnel address for the laptop running FEEDER-24.</p>
        <label>
          Backend URL
          <input
            type="url"
            required
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="https://your-tunnel.trycloudflare.com"
          />
        </label>
        {err && <p role="alert">{err}</p>}
        <Button variant="primary" disabled={busy}>
          {busy ? "Checking health…" : "Verify and save"}
        </Button>
      </form>
      <div className="dialog-actions">
        <Button onClick={reconnect}>
          <RefreshCw size={14} />
          Reconnect
        </Button>
        <Button onClick={demo}>Offline demonstration</Button>
      </div>
    </dialog>
  );
}
export default function App() {
  const [base, setBase] = useState(() => {
      // Shareable link: ?backend=https://<address> connects and remembers it.
      const shared = new URLSearchParams(location.search).get("backend");
      if (shared && /^https:\/\/[^\s/?#]+$/i.test(shared.replace(/\/+$/, ""))) {
        const url = shared.replace(/\/+$/, "");
        localStorage.setItem("feeder24.url", url);
        history.replaceState(null, "", location.pathname + location.hash);
        return url;
      }
      return localStorage.getItem("feeder24.url") ?? defaultBase;
    }),
    [demo, setDemo] = useState(false),
    [online, setOnline] = useState(navigator.onLine),
    [settings, setSettings] = useState(false),
    [menu, setMenu] = useState(false),
    [evalMode, setEval] = useState(false),
    [page, setPage] = useState(activePage),
    [station, setStation] = useState("GS1"),
    [win, setWin] = useState(0),
    [h, setHour] = useState(18),
    [id, setId] = useState("F01");
  const health = useQuery({
    queryKey: ["health", base],
    queryFn: () => probe(base),
    enabled: !!base && !demo,
    refetchInterval: 15000,
    networkMode: "always",
  });
  const connected = health.isSuccess && online && !demo;
  const metadata = useQuery({
    queryKey: ["meta", base],
    queryFn: () => request<Meta>(base, "/metadata"),
    enabled: connected,
  });
  const meta = demo ? demoMeta : metadata.data;
  const s = meta?.stations.includes(station)
    ? station
    : (meta?.stations[0] ?? station);
  const w = meta?.windows.some((v) => v.window_id === win)
    ? win
    : (meta?.windows[0]?.window_id ?? win);
  const dataset = useQuery({
    queryKey: ["view", base, s, w],
    queryFn: () =>
      request<View>(
        base,
        "/stations/" + encodeURIComponent(s) + "/windows/" + w,
      ),
    enabled: connected && !!meta?.windows.length,
    staleTime: 60000,
  });
  const models = useQuery({
    queryKey: ["models", base],
    queryFn: () => request<Models>(base, "/models"),
    enabled: connected && page === "models",
  });
  const v = demo ? (snapshot as View) : connected ? dataset.data : undefined;
  const selected = v?.feeders.some((f) => f.feeder_id === id)
    ? id
    : (v?.feeders[0]?.feeder_id ?? "");
  const p = pages.find((p) => p.id === page)!;
  const status = demo
    ? "Offline demonstration mode"
    : !online || !base
      ? "Disconnected"
      : health.isPending
        ? "Connecting"
        : health.isError
          ? "Backend unavailable"
          : "Connected";
  useEffect(() => {
    const net = () => setOnline(navigator.onLine),
      pop = () => setPage(activePage()),
      full = () => setEval(!!document.fullscreenElement);
    window.addEventListener("online", net);
    window.addEventListener("offline", net);
    window.addEventListener("popstate", pop);
    document.addEventListener("fullscreenchange", full);
    return () => {
      window.removeEventListener("online", net);
      window.removeEventListener("offline", net);
      window.removeEventListener("popstate", pop);
      document.removeEventListener("fullscreenchange", full);
    };
  }, []);
  function go(key: string) {
    setPage(key);
    setMenu(false);
    history.pushState(null, "", "/" + key);
    window.scrollTo(0, 0);
  }
  function pick(id: string, hour: number) {
    setId(id);
    setHour(hour);
    go("digital-twin");
  }
  function retry() {
    setDemo(false);
    setSettings(false);
    if (base) void health.refetch();
    void metadata.refetch();
    if (meta?.windows.length) void dataset.refetch();
  }
  const stableHour = useCallback((value: number) => setHour(value), []);
  async function fullscreen() {
    if (evalMode) {
      setEval(false);
      if (document.fullscreenElement) await document.exitFullscreen();
    } else {
      setEval(true);
      await document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing || !v || !["overview", "digital-twin"].includes(page)) return;
    const timer = setInterval(() => setHour((h) => (h + 1) % 24), 1200);
    return () => clearInterval(timer);
  }, [playing, v, page]);
  const twin = v && (
    <div className="twin-grid">
      <Twin
        v={v}
        h={h}
        id={selected}
        select={setId}
        playing={playing}
        play={() => setPlaying(!playing)}
        setHour={stableHour}
      />
      <Inspector v={v} h={h} id={selected} select={setId} />
    </div>
  );
  return (
    <div
      className={
        "app " + (evalMode ? "evaluation " : "") + (menu ? "menu-open" : "")
      }
    >
      {menu && (
        <button
          className="scrim"
          aria-label="Close navigation"
          onClick={() => setMenu(false)}
        />
      )}
      <aside>
        <div className="brand">
          <div className="brand-mark">
            <Zap fill="currentColor" size={23} />
          </div>
          <div>
            FEEDER<span>-24</span>
            <small>GRID INTELLIGENCE</small>
          </div>
        </div>
        <div className="side-caption">WORKSPACE</div>
        <nav>
          {pages.map((link, i) => (
            <div key={link.id}>
              {i === 5 && <div className="side-caption">ANALYSIS</div>}
              <a
                href={"/" + link.id}
                className={page === link.id ? "active" : ""}
                aria-current={page === link.id ? "page" : undefined}
                onClick={(e) => {
                  if (e.ctrlKey || e.metaKey) return;
                  e.preventDefault();
                  go(link.id);
                }}
              >
                <link.icon size={17} />
                {link.name}
              </a>
            </div>
          ))}
        </nav>
        <div className="side-footer">
          <RadioTower size={20} />
          <div>
            <b>Planning console</b>
            <small>Pakistan Standard Time</small>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header>
          <div className="crumb">
            <Button
              className="mobile-menu"
              aria-label="Navigation"
              onClick={() => setMenu(true)}
            >
              <Menu size={18} />
            </Button>
            <Waypoints size={16} />
            <span>Workspace</span>
            <i>/</i>
            {evalMode ? (
              <select
                aria-label="Evaluation page"
                value={page}
                onChange={(e) => go(e.target.value)}
              >
                {pages.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            ) : (
              <b>{p.name}</b>
            )}
          </div>
          <div className="tools">
            <Downloads base={base} enabled={connected} />
            <button
              className={"status " + (connected ? "good" : "")}
              onClick={() => setSettings(true)}
            >
              <i />
              {status}
            </button>
            <Button
              aria-label="Backend settings"
              onClick={() => setSettings(true)}
            >
              <Settings2 size={16} />
            </Button>
            <Button
              aria-label="Toggle full-screen evaluation"
              onClick={fullscreen}
            >
              <Maximize size={16} />
            </Button>
          </div>
        </header>
        <main>
          <div className="title-row">
            <div>
              <div className="eyeline title-tag">
                <i />
                GRID OPERATIONS
              </div>
              <h1>{p.name}</h1>
              <p>{p.desc}</p>
            </div>
            <span className="pkt">
              <Clock3 size={15} />
              PKT <b>UTC+05</b>
            </span>
          </div>
          {demo && (
            <div className="notice">
              Offline demonstration · saved GS1 model outputs, 8 July 2026.{" "}
              <button onClick={() => setSettings(true)}>Connect backend</button>
            </div>
          )}
          {meta && (
            <div className="filters">
              <label>
                <RadioTower />
                Station
                <select
                  aria-label="Station"
                  value={s}
                  onChange={(e) => setStation(e.target.value)}
                >
                  {meta.stations.map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </select>
              </label>
              <label>
                <CalendarDays />
                Window
                <select
                  aria-label="Planning window"
                  value={w}
                  onChange={(e) => setWin(+e.target.value)}
                >
                  {meta.windows.map((w) => (
                    <option key={w.window_id} value={w.window_id}>
                      {w.date.slice(0, 10)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <Clock3 />
                Hour
                <select
                  aria-label="Forecast hour"
                  value={h}
                  onChange={(e) => setHour(+e.target.value)}
                >
                  {Array.from({ length: 24 }, (_, i) => (
                    <option key={i} value={i}>
                      {clock(i)}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}
          {v && Object.keys(v.errors).length > 0 && (
            <div className="notice">
              {Object.entries(v.errors).map(([k, v]) => (
                <div key={k}>
                  {k}: {v}
                </div>
              ))}
            </div>
          )}
          <motion.div
            className="content"
            key={page}
            initial={{ opacity: 0.5, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
          >
            {page === "models" && connected && models.data ? (
              <Explain model={models.data} />
            ) : !v ? (
              <section className="panel empty">
                <Unplug />
                <h2>
                  {connected
                    ? metadata.isLoading || dataset.isLoading
                      ? "Loading planning window…"
                      : "Planning data unavailable"
                    : status}
                </h2>
                <p>
                  {health.error?.message ||
                    metadata.error?.message ||
                    dataset.error?.message ||
                    meta?.errors.inputs ||
                    "Connect to the local inference service to inspect a planning window."}
                </p>
                <div>
                  <Button variant="primary" onClick={() => setSettings(true)}>
                    Configure connection
                  </Button>
                  <Button onClick={retry}>Reconnect</Button>
                  <Button onClick={() => setDemo(true)}>
                    Open offline demonstration
                  </Button>
                </div>
              </section>
            ) : (
              <>
                {(page === "overview" || page === "digital-twin") && (
                  <>
                    <Summary v={v} h={h} />
                    {twin}
                  </>
                )}
                {page === "overview" && (
                  <div className="pair">
                    <Forecast v={v} h={h} setHour={stableHour} />
                    <Risk v={v} select={pick} />
                  </div>
                )}
                {page === "forecast" && (
                  <>
                    <Summary v={v} h={h} />
                    <Forecast v={v} h={h} setHour={stableHour} />
                  </>
                )}
                {page === "risk" && <Risk v={v} select={pick} />}
                {page === "dispatch" && <Timeline v={v} select={pick} />}
                {page === "scenarios" && (
                  <Scenario
                    key={[base, demo, s, w].join("-")}
                    v={v}
                    base={base}
                    enabled={connected}
                  />
                )}
                {page === "models" && (
                  <section className="panel empty">
                    <Boxes />
                    <h2>
                      {demo
                        ? "Model insights require a backend connection"
                        : models.error?.message || "Loading model insights…"}
                    </h2>
                  </section>
                )}
              </>
            )}
          </motion.div>
        </main>
      </div>
      {settings && (
        <Connection
          base={base}
          close={() => setSettings(false)}
          accept={(url) => {
            localStorage.setItem("feeder24.url", url);
            setBase(url);
            setDemo(false);
            setSettings(false);
            if (url === base) void health.refetch();
          }}
          reconnect={retry}
          demo={() => {
            setDemo(true);
            setSettings(false);
          }}
        />
      )}
    </div>
  );
}
