export type Feeder = {
  feeder_id: string;
  category?: string;
  capacity_mw?: number;
  critical?: number;
};
export type Plan = { feeder_id: string; hour: number; shed: number };
export type View = {
  station: string;
  window: number;
  feeders: Feeder[];
  supply: { hour: number; available_mw: number }[];
  forecast: { feeder_id: string; hour: number; demand_mw: number }[];
  risk: {
    feeder_id: string;
    block: number;
    trip_prob: number;
    trip_flag: number;
  }[];
  plan: Plan[];
  errors: Record<string, string>;
};
export type Meta = {
  stations: string[];
  windows: { window_id: number; date: string }[];
  errors: Record<string, string>;
};
export type Models = {
  source: string;
  metrics: Record<string, Record<string, number>>;
  cohorts: Record<string, string>;
  threshold: number | null;
  importance: Record<string, { feature: string; gain_pct: number }[]>;
  errors: Record<string, string>;
};
export const clock = (h: number) => String(h).padStart(2, "0") + ":00";
export const mw = (v?: number) => (v == null ? "—" : v.toFixed(1));
export const pct = (v?: number) =>
  v == null ? "—" : (100 * v).toFixed(1) + "%";
export function hourly(v: View) {
  return Array.from({ length: 24 }, (_, h) => {
    const rows = v.forecast.filter((r) => r.hour === h);
    return rows.length ? rows.reduce((s, r) => s + r.demand_mw, 0) : null;
  });
}
