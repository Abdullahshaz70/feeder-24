export function baseUrl(value: string) {
  const url = new URL(value);
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if (
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== "/" ||
    (url.protocol !== "https:" &&
      !(url.protocol === "http:" && loopback && location.protocol === "http:"))
  )
    throw Error(
      "Use an HTTPS backend origin, or local HTTP during development.",
    );
  return url.origin;
}
export async function request<T>(
  base: string,
  path: string,
  init?: RequestInit,
): Promise<T> {
  if (!base) throw Error("Set the HTTPS tunnel address in Connection.");
  const res = await fetch(baseUrl(base) + path, {
    ...init,
    credentials: "omit",
    redirect: "error",
    signal: AbortSignal.timeout(12000),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : body.detail?.detail || "Backend returned HTTP " + res.status,
    );
  }
  return res.json();
}
export async function download(base: string, name: string) {
  if (!base) throw Error("Set the HTTPS tunnel address in Connection.");
  const res = await fetch(baseUrl(base) + "/submissions/" + name, {
    credentials: "omit",
    redirect: "error",
    signal: AbortSignal.timeout(30000),
  });
  if (!res.ok) throw Error("Backend returned HTTP " + res.status);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await res.blob());
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
export async function probe(base: string) {
  const result = await request<{
    service: string;
    version: number;
    status: string;
  }>(base, "/health");
  if (
    result.service !== "FEEDER-24" ||
    result.version !== 1 ||
    result.status !== "ready"
  )
    throw Error(
      "This address did not return a compatible FEEDER-24 health check.",
    );
  return true;
}
