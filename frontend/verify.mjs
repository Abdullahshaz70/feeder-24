import assert from "node:assert/strict";
import { chromium } from "@playwright/test";

const browser = await chromium.launch({
  channel: process.env.QA_BROWSER || "chrome",
  headless: true,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const root = process.env.QA_URL || "http://127.0.0.1:5173";
  await page.goto(root);
  await page.getByRole("button", { name: "Connected", exact: true }).waitFor();
  await page.getByRole("heading", { name: "Grid digital twin" }).waitFor();
  await page.getByLabel("Station", { exact: true }).selectOption("GS2");
  await page.getByLabel("Planning window").selectOption("1");
  await page.getByLabel("Forecast hour", {exact:true}).selectOption("5");
  await page.locator(".feed-node").first().waitFor();
  await page.locator(".feed-node").nth(1).click();
  assert.equal(
    await page.getByLabel("Inspect feeder").inputValue(),
    await page.locator(".feed-node").nth(1).locator("b").innerText(),
  );
  await page.getByRole("link", { name: "Trip risk" }).click();
  await page.locator(".heat-row button").first().click();
  assert.equal(await page.getByLabel("Forecast hour", {exact:true}).inputValue(), "0");
  await page.getByRole("link", { name: "Shedding plan" }).click();
  await page.locator(".time-row button").first().click();
  await page.getByRole("link", { name: "Model insights" }).click();
  await page.getByText("Feature importance", { exact: true }).first().waitFor();
  await page.getByRole("link", { name: "Scenario simulator" }).click();
  await page.getByLabel("Operator token").fill("invalid-test-value");
  await page.getByRole("button", { name: "Run scenario" }).click();
  await page.getByRole("alert").waitFor();
  if (process.env.FEEDER_OPERATOR_TOKEN) {
    await page.getByLabel("Operator token").fill(process.env.FEEDER_OPERATOR_TOKEN);
    await page.getByRole("slider", { name: /Supply multiplier/ }).press("ArrowLeft");
    await page.getByRole("button", { name: "Run scenario" }).click();
    await page.getByRole("heading", { name: "Load-shedding timeline" }).waitFor();
    await page.locator(".time-row button").first().click();
    await page.getByText("SCENARIO DISPATCH", {exact:true}).waitFor();
  }
  await page.getByRole("button", { name: "Backend settings" }).click();
  await page.getByLabel("Backend URL").fill("http://127.0.0.1:7999");
  await page.getByRole("button", { name: "Verify and save" }).click();
  await page.locator("dialog [role=alert]").waitFor();
  assert.equal(
    await page.evaluate(() => localStorage.getItem("feeder24.url")),
    null,
  );
  await page.getByLabel("Backend URL").fill("http://127.0.0.1:8000");
  await page.getByRole("button", { name: "Verify and save" }).click();
  await page.waitForFunction(
    () => localStorage.getItem("feeder24.url") === "http://127.0.0.1:8000",
  );
  await page.route("**/health", (route) => route.abort());
  await page.reload();
  await page
    .getByRole("button", { name: "Backend unavailable", exact: true })
    .waitFor();
  await page
    .getByRole("button", { name: "Open offline demonstration" })
    .click();
  await page
    .getByRole("button", { name: "Offline demonstration mode" })
    .waitFor();
  await page.unroute("**/health");
  await page.getByRole("button", { name: "Backend settings" }).click();
  await page.getByRole("button", { name: "Reconnect", exact: true }).click();
  await page.getByRole("button", { name: "Connected", exact: true }).waitFor();
  await page.getByRole("link", { name: "System overview" }).click();
  await page.getByLabel("Play forecast hours").click();
  const hour = await page.getByLabel("Forecast hour", {exact:true}).inputValue();
  await page.waitForFunction(h => document.querySelector('select[aria-label="Forecast hour"]').value !== h, hour);
  await page.getByLabel("Pause forecast playback").click();
  await page.getByText("Inspect hourly values", {exact:true}).click();
  await page.locator(".hour-table").getByRole("button", {name:"14:00"}).click();
  assert.equal(await page.getByLabel("Forecast hour", {exact:true}).inputValue(), "14");
  await page.getByText("Inspect hourly values", {exact:true}).click();
  await page.evaluate(() => scrollTo(0, 0));
  if (process.env.QA_SCREENSHOT) await page.screenshot({path:process.env.QA_SCREENSHOT});
  await page.getByLabel("Toggle full-screen evaluation").click();
  await page.locator(".app.evaluation").waitFor();
  await page.getByLabel("Evaluation page").selectOption("dispatch");
  await page.getByLabel("Evaluation page").selectOption("overview");
  await page.getByLabel("Toggle full-screen evaluation").click();
  for (const width of [1440, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    await page.waitForTimeout(250);
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      "Viewport overflow at " + width,
    );
  }
  await page.getByRole("button", { name: "Navigation", exact: true }).click();
  await page.getByRole("link", { name: "Demand forecast" }).click();
  await page.getByRole("img", { name: /Hourly forecast/ }).waitFor();
  assert.deepEqual(errors, []);
  console.log(
    "Verified navigation, selectors, topology, risk and plan drilldown, scenario authorization, runtime URL validation, outage and recovery, fullscreen and 4 viewport sizes.",
  );
} finally {
  await browser.close();
}
