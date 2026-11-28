import { memo, useEffect, useState } from "react";
import {
  ReactFlow,
  Background,
  Handle,
  Position,
  useReactFlow,
  ReactFlowProvider,
  type NodeProps,
  type Node,
} from "@xyflow/react";
import {
  CircuitBoard,
  Pause,
  Play,
  Minus,
  Plus,
  Scan,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { clock, mw, pct, type View } from "./types";

type Tile = Node<
  {
    label: string;
    value: string;
    kind: string;
    selected?: boolean;
    upper?: boolean;
  },
  "tile"
>;
function Tower() {
  return (
    <svg
      width="58"
      height="68"
      viewBox="0 0 58 68"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d="M29 3 17 61m12-58 12 58M12 62h12m11 0h12M29 3l-8 12h16L29 3Zm-8 12L9 23h40l-12-8M20 25 5 34h48l-15-9M22 35l16 15-19 8 16-23M24 24l12 9M34 24l-12 9M9 23v5m40-5v5M5 34v5m48-5v5" />
    </svg>
  );
}
const TileNode = memo(({ data }: NodeProps<Tile>) => {
  if (data.kind === "junction")
    return (
      <div className="junction">
        {[Position.Left, Position.Right, Position.Top, Position.Bottom].map(
          (p) => (
            <Handle
              key={p}
              id={p}
              type={p === Position.Left ? "target" : "source"}
              position={p}
            />
          ),
        )}
      </div>
    );
  if (data.kind === "source")
    return (
      <div className="tower">
        <Tower />
        <b>{data.label}</b>
        <small>GRID STATION</small>
        <Handle type="source" position={Position.Right} />
      </div>
    );
  return (
    <div
      className={"feed-node " + data.kind + (data.selected ? " chosen" : "")}
    >
      <Handle
        type="target"
        position={data.upper ? Position.Bottom : Position.Top}
      />
      <CircuitBoard size={18} />
      <b>{data.label}</b>
      <span>{data.value}</span>
    </div>
  );
});
const nodeTypes = { tile: TileNode };
function Diagram({
  view,
  hour,
  selected,
  onSelect,
}: {
  view: View;
  hour: number;
  selected: string;
  onSelect: (id: string) => void;
}) {
  const rf = useReactFlow();
  const [host, setHost] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!host) return;
    const observer = new ResizeObserver(() => {
      void rf.fitView({ padding: 0.12, maxZoom: 1.35 });
    });
    observer.observe(host);
    return () => observer.disconnect();
  }, [host, rf, view.feeders.length]);
  const nodes: Tile[] = [
    {
      id: "source",
      type: "tile",
      position: { x: 0, y: 69 },
      data: { kind: "source", label: view.station, value: "" },
    },
  ];
  const edges = [];
  let prev = "source";
  for (let i = 0; i < Math.ceil(view.feeders.length / 2); i++) {
    const x = 160 + i * 105,
      id = "joint" + i;
    nodes.push({
      id,
      type: "tile",
      position: { x: x + 29, y: 117 },
      data: { kind: "junction", label: "", value: "" },
    });
    edges.push({
      id: prev + id,
      source: prev,
      target: id,
      sourceHandle: prev === "source" ? undefined : Position.Right,
      targetHandle: Position.Left,
      type: "straight",
      className: "bus",
    });
    prev = id;
    for (const [j, f] of view.feeders.slice(i * 2, i * 2 + 2).entries()) {
      const plan = view.plan.find(
        (p) => p.hour === hour && p.feeder_id === f.feeder_id,
      );
      const kind = plan ? (plan.shed ? "shed" : "on") : "unknown";
      const demand = view.forecast.find(
        (r) => r.hour === hour && r.feeder_id === f.feeder_id,
      );
      nodes.push({
        id: f.feeder_id,
        type: "tile",
        position: { x, y: j ? 167 : 0 },
        data: {
          kind,
          selected: f.feeder_id === selected,
          upper: !j,
          label: f.feeder_id,
          value: mw(demand?.demand_mw) + " MW",
        },
      });
      edges.push({
        id: id + f.feeder_id,
        source: id,
        sourceHandle: j ? Position.Bottom : Position.Top,
        target: f.feeder_id,
        type: "straight",
        animated: kind === "on",
        className: "wire " + kind,
      });
    }
  }
  return (
    <div className="diagram" ref={setHost}>
      <div className="diagram-tag">
        <i /> SINGLE-LINE DIAGRAM
      </div>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, n) => {
          if (view.feeders.some((f) => f.feeder_id === n.id)) onSelect(n.id);
        }}
        fitView
        fitViewOptions={{ padding: 0.12, maxZoom: 1.35 }}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        minZoom={0.15}
        maxZoom={2}
        proOptions={{ hideAttribution: true }}
        zoomOnScroll={false}
      >
        <Background gap={18} size={1} color="#44504d" />
      </ReactFlow>
      <div className="map-tools">
        {[
          [Plus, "Zoom in", () => rf.zoomIn()],
          [Minus, "Zoom out", () => rf.zoomOut()],
          [Scan, "Fit diagram", () => rf.fitView({ padding: 0.12 })],
        ].map(([Icon, label, fn]) => {
          const I = Icon as typeof Plus;
          return (
            <button
              key={String(label)}
              aria-label={String(label)}
              onClick={fn as () => void}
            >
              <I size={15} />
            </button>
          );
        })}
      </div>
    </div>
  );
}
export function Twin({
  v,
  h,
  select,
  id,
  playing,
  play,
  setHour,
}: {
  v: View;
  h: number;
  id: string;
  select: (id: string) => void;
  playing: boolean;
  play: () => void;
  setHour: (hour: number) => void;
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyeline">NETWORK TOPOLOGY</div>
          <h2>Grid digital twin</h2>
        </div>
        <span className="chip">
          <Zap size={13} />
          11 kV network
        </span>
      </div>
      <ReactFlowProvider>
        <Diagram view={v} hour={h} selected={id} onSelect={select} />
      </ReactFlowProvider>
      <div className="playback">
        <button
          aria-label={
            playing ? "Pause forecast playback" : "Play forecast hours"
          }
          onClick={play}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </button>
        <span>00h</span>
        <input
          type="range"
          aria-label="Twin forecast hour"
          min="0"
          max="23"
          value={h}
          onChange={(e) => setHour(+e.target.value)}
        />
        <span>23h</span>
      </div>
      <div className="legend">
        <span>
          <i className="green" />
          Planned on
        </span>
        <span>
          <i className="amber" />
          Scheduled off
        </span>
        <span>
          <i className="gray" />
          Unknown
        </span>
        <small>PKT · {clock(h)}</small>
      </div>
    </section>
  );
}
export function Inspector({
  v,
  h,
  id,
  select,
}: {
  v: View;
  h: number;
  id: string;
  select: (id: string) => void;
}) {
  const f = v.feeders.find((f) => f.feeder_id === id);
  if (!f) return null;
  const d = v.forecast.find((r) => r.feeder_id === id && r.hour === h),
    risk = v.risk.find(
      (r) => r.feeder_id === id && r.block === Math.floor(h / 6),
    ),
    p = v.plan.find((r) => r.feeder_id === id && r.hour === h);
  return (
    <section className="panel inspect">
      <div className="panel-head">
        <div>
          <div className="eyeline">ASSET DETAIL</div>
          <h2>Feeder inspector</h2>
        </div>
        <CircuitBoard size={21} />
      </div>
      <div className="inspect-body">
        <div className="asset-name">
          <div className="asset-icon">
            <Zap />
          </div>
          <div>
            <select
              aria-label="Inspect feeder"
              value={id}
              onChange={(e) => select(e.target.value)}
            >
              {v.feeders.map((f) => (
                <option key={f.feeder_id}>{f.feeder_id}</option>
              ))}
            </select>
            <small>
              {v.station} · {f.category || "Snapshot"}
            </small>
          </div>
        </div>
        <dl>
          {[
            ["Forecast load", mw(d?.demand_mw) + " MW"],
            ["Rated capacity", mw(f.capacity_mw) + " MW"],
            ["Trip probability", pct(risk?.trip_prob)],
            [
              "Dispatch plan",
              p ? (p.shed ? "Scheduled off" : "Planned on") : "Unavailable",
            ],
          ].map(([a, b]) => (
            <div key={a}>
              <dt>{a}</dt>
              <dd>{b}</dd>
            </div>
          ))}
        </dl>
        {f.critical !== undefined && (
          <div className="footnote">
            <ShieldCheck size={15} />
            {f.critical ? "Critical · protected feeder" : "Switchable feeder"}
          </div>
        )}
      </div>
    </section>
  );
}
