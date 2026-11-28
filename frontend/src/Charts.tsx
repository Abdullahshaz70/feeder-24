import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { clock, hourly, mw, pct, type View, type Plan, type Models } from "./types";
echarts.use([
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  CanvasRenderer,
]);
export function Forecast({
  v,
  h,
  setHour,
}: {
  v: View;
  h: number;
  setHour: (h: number) => void;
}) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!el.current) return;
    const plot = echarts.init(el.current);
    const common = { type: "line", showSymbol: false, smooth: 0.2 };
    plot.setOption({
      animation: false,
      grid: { left: 46, right: 18, top: 30, bottom: 30 },
      tooltip: {
        trigger: "axis",
        valueFormatter: (n: number) =>
          n == null ? "Unavailable" : n.toFixed(2) + " MW",
      },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: Array.from({ length: 24 }, (_, i) => clock(i)),
        axisLabel: { color: "#9aa8ad", interval: 3 },
        axisLine: { lineStyle: { color: "#3d474e" } },
      },
      yAxis: {
        type: "value",
        name: "MW",
        nameTextStyle: { color: "#adb7bb" },
        axisLabel: { color: "#9aa8ad" },
        splitLine: { lineStyle: { color: "#2d373d", type: "dashed" } },
      },
      series: [
        {
          ...common,
          name: "Forecast demand",
          data: hourly(v),
          itemStyle: { color: "#5cd6b7" },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "#347d70aa" },
              { offset: 1, color: "#347d7000" },
            ]),
          },
          markLine: {
            symbol: "none",
            label: { show: false },
            lineStyle: { color: "#ced7d3", type: "dotted" },
            data: [{ xAxis: h }],
          },
        },
        {
          ...common,
          name: "Available supply",
          data: Array.from(
            { length: 24 },
            (_, i) => v.supply.find((s) => s.hour === i)?.available_mw ?? null,
          ),
          itemStyle: { color: "#f7b54e" },
          lineStyle: { type: "dashed" },
        },
      ],
    });
    const handler = (pos: { offsetX: number; offsetY: number }) => {
      if (plot.containPixel("grid", [pos.offsetX, pos.offsetY])) {
        const point = plot.convertFromPixel("grid", [pos.offsetX, pos.offsetY]);
        setHour(Math.max(0, Math.min(23, Math.round(point[0]))));
      }
    };
    plot.getZr().on("click", handler);
    const ro = new ResizeObserver(() => plot.resize());
    ro.observe(el.current);
    return () => {
      ro.disconnect();
      plot.dispose();
    };
  }, [v, h, setHour]);
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyeline">DAY-AHEAD MODEL</div>
          <h2>Demand forecast</h2>
        </div>
        <span className="chip">24 hours</span>
      </div>
      <div className="chart-legend">
        <i className="green" />
        Forecast demand{" "}
        {v.supply.length > 0 && (
          <>
            <i className="amber" />
            Available supply
          </>
        )}
      </div>
      {!v.forecast.length && (
        <p className="notice">Demand model unavailable.</p>
      )}
      <div
        className="chart"
        ref={el}
        role="img"
        aria-label="Hourly forecast demand and available supply in megawatts"
      />
      <details className="hour-table">
        <summary>Inspect hourly values</summary>
        <table>
          <caption>Baseline before dispatch · {v.station} · MW</caption>
          <thead><tr><th>Hour (PKT)</th><th>Demand</th><th>Supply</th><th>Supply − demand</th></tr></thead>
          <tbody>{hourly(v).map((demand, hour) => {
            const supply = v.supply.find(row => row.hour === hour)?.available_mw;
            return <tr key={hour} className={hour === h ? "selected-hour" : ""}>
              <th><button onClick={() => setHour(hour)}>{clock(hour)}</button></th>
              <td>{mw(demand ?? undefined)}</td><td>{mw(supply)}</td>
              <td>{mw(supply == null || demand == null ? undefined : supply - demand)}</td>
            </tr>
          })}</tbody>
        </table>
      </details>
    </section>
  );
}
export function Risk({
  v,
  select,
}: {
  v: View;
  select: (id: string, h: number) => void;
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyeline">TRIP CLASSIFIER</div>
          <h2>Feeder risk heatmap</h2>
        </div>
        <span className="chip">6 h blocks</span>
      </div>
      <div className="heat">
        <div className="heat-row">
          <small>Feeder</small>
          {["00–06", "06–12", "12–18", "18–24"].map((s) => (
            <small key={s}>{s}</small>
          ))}
        </div>
        {v.feeders.map((f) => (
          <div className="heat-row" key={f.feeder_id}>
            <b>{f.feeder_id}</b>
            {[0, 1, 2, 3].map((b) => {
              const r = v.risk.find(
                (r) => r.block === b && r.feeder_id === f.feeder_id,
              );
              return (
                <button
                  key={b}
                  title={
                    f.feeder_id +
                    " · " +
                    clock(b * 6) +
                    " PKT · " +
                    pct(r?.trip_prob)
                  }
                  onClick={() => select(f.feeder_id, b * 6)}
                  style={{
                    background: r
                      ? r.trip_flag
                        ? "#72552c"
                        : "#234b44"
                      : "#343b41",
                  }}
                >
                  {pct(r?.trip_prob)}
                </button>
              );
            })}
          </div>
        ))}
      </div>
      <div className="legend">
        <span>
          <i className="green" />
          Below cutoff
        </span>
        <span>
          <i className="amber" />
          Flagged
        </span>
      </div>
    </section>
  );
}
export function Timeline({
  v,
  plan = v.plan,
  select,
}: {
  v: View;
  plan?: Plan[];
  select: (id: string, h: number) => void;
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <div className="eyeline">24-HOUR DISPATCH</div>
          <h2>Load-shedding timeline</h2>
        </div>
      </div>
      <div className="scroll">
        <div className="timeline">
          <div className="time-row">
            <small>PKT</small>
            {Array.from({ length: 24 }, (_, h) => (
              <small key={h}>{String(h).padStart(2, "0")}</small>
            ))}
          </div>
          {v.feeders.map((f) => (
            <div className="time-row" key={f.feeder_id}>
              <b>{f.feeder_id}</b>
              {Array.from({ length: 24 }, (_, h) => {
                const p = plan.find(
                  (p) => p.feeder_id === f.feeder_id && p.hour === h,
                );
                const label = p
                  ? p.shed
                    ? "Scheduled off"
                    : "Planned on"
                  : "Unknown";
                return (
                  <button
                    key={h}
                    className={p ? (p.shed ? "off" : "on") : "unknown"}
                    onClick={() => select(f.feeder_id, h)}
                    title={f.feeder_id + " · " + clock(h) + " · " + label}
                    aria-label={f.feeder_id + " " + clock(h) + " " + label}
                  >
                    {p?.shed ? "−" : ""}
                  </button>
                );
              })}
            </div>
          ))}
        </div>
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
      </div>
    </section>
  );
}
export function Explain({ model }: { model: Models }) {
  return (
    <div className="pair">
      {["demand", "trip"].map((k) => (
        <section className="panel" key={k}>
          <div className="panel-head">
            <div>
              <div className="eyeline">
                LIGHTGBM · {k === "trip" ? "CLASSIFIER" : "REGRESSOR"}
              </div>
              <h2>{k === "trip" ? "Trip risk" : "Demand forecast"}</h2>
            </div>
          </div>
          <div className="model-body">
            <p>{model.cohorts[k]} · recorded validation</p>
            <div className="metric-pair">
              {Object.entries(model.metrics[k]).map(([label, value]) => (
                <div key={label}>
                  <small>{label}</small>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>
            <h3>Feature importance</h3>
            <small>Share of total split gain · top 10 features</small>
            {model.importance[k]?.slice(0, 10).map((r) => (
              <div key={r.feature} className="gain">
                <div>
                  <span>{r.feature}</span>
                  <b>{r.gain_pct.toFixed(1)}%</b>
                </div>
                <progress max={100} value={r.gain_pct} />
              </div>
            )) || <p>Model importance unavailable.</p>}
            {k === "trip" && model.threshold != null && (
              <p>Classification cutoff · {pct(model.threshold)}</p>
            )}
          </div>
        </section>
      ))}
    </div>
  );
}
