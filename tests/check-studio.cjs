// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { chromium, firefox, webkit } = require("playwright");

async function checkStep(page, root) {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.locator("#particles").press("Home");
  await page.locator("#steps").press("Home");
  await page.locator("#steps").press("ArrowRight");
  await page.waitForFunction(() =>
    document.querySelector("#v_frame").textContent === "2 / 2" &&
    document.querySelector("#v_particles").textContent === "100" &&
    document.querySelector("#dlPng").hasAttribute("href"));

  const chosen = url => url.origin === root.origin && url.pathname === "/api/render.png" &&
    url.searchParams.get("progress") === "0.5" && url.searchParams.get("steps") === "2";
  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  await page.route(chosen, async route => { await waiting; await route.continue(); }, { times: 1 });
  const request = page.waitForRequest(req => chosen(new URL(req.url())));
  await page.locator("#frame").press("ArrowLeft");
  await request;
  for (const link of ["#dlPng", "#dlJson"]) assert.equal(await page.locator(link).getAttribute("href"), null);
  const received = page.waitForResponse(res => chosen(new URL(res.url())));
  release();
  const response = await received;
  const report = JSON.parse(await response.headerValue("X-DiffuseLab-Telemetry"));
  assert.equal(report.frame.step, 1);
  assert.equal(report.frame.nfe, 1);
  const original = await response.body();
  await page.waitForFunction(() => document.querySelector("#dlPng").hasAttribute("href"));
  assert.equal(await page.locator("#v_frame").textContent(), "1 / 2");
  assert.match(await page.locator("#stats").textContent(), /STEP: 1 \/ 2/);
  assert.equal(await page.locator("#preview").getAttribute("src"), await page.locator("#dlPng").getAttribute("href"));
  async function download(selector) {
    const event = page.waitForEvent("download");
    await page.locator(selector).click();
    return readFile(await (await event).path());
  }
  assert.ok(original.equals(await download("#dlPng")));
  const data = JSON.parse((await download("#dlJson")).toString("utf8"));
  assert.deepEqual(data.frame, report.frame);
  assert.equal(data.steps, 2);
  assert.deepEqual(data.trajectories[0].step_indices, [0, 1, 2]);
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    const errors = [];
    const duplicateRequests = [];
    page.on("request", request => {
      if (new URL(request.url()).pathname === "/api/analyze") duplicateRequests.push(request.url());
    });
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => [...document.images].some(i => i.complete && i.naturalWidth > 0));
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({ width, height: 760 });
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const view = await page.evaluate(() => {
        const fields = [...document.querySelectorAll("input:not([type=hidden]),textarea,select")];
        const missing = fields.filter(el => {
          const named = [...el.labels].some(label =>
            label.control === el && label.textContent.trim() !== "");
          return !named && !el.getAttribute("aria-label")?.trim();
        });
        const controls = [...fields, ...document.querySelectorAll("button, a[href]")];
        const outside = controls.filter(el => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && (r.left < -2 || r.right > innerWidth + 2);
        });
        return {
          pageWidth: document.documentElement.scrollWidth,
          preview: Math.max(...[...document.images].map(i => i.clientWidth)),
          count: fields.length,
          unlabeled: missing.map(el => el.id),
          outside: outside.map(el => el.id || el.textContent.trim()),
        };
      });
      assert.ok(view.count > 0);
      assert.deepEqual(view.unlabeled, [], "Fields need an accessible name");
      assert.deepEqual(view.outside, [], "Controls must fit at " + width + " px");
      assert.equal(view.pageWidth, width);
      assert.ok(view.preview >= Math.min(200, width * 0.6), JSON.stringify(view));
      if (width <= 800) {
        assert.ok(view.preview >= width - 30, JSON.stringify(view));
        const navigation = page.getByRole("navigation");
        await navigation.getByText("Preview", { exact: true }).click();
        await page.waitForFunction(() => {
          const image = document.getElementById("preview").getBoundingClientRect();
          return image.y >= 45 && image.y < innerHeight;
        });
        await navigation.getByText("Settings", { exact: true }).click();
        await page.waitForFunction(() => {
          const box = document.getElementById("settings").getBoundingClientRect();
          return box.top >= 45 && box.top < innerHeight;
        });
      }
    }
    await checkStep(page, root);
    assert.deepEqual(duplicateRequests, []);
    assert.deepEqual(errors, []);
    console.log("Studio passed at eight widths and exported the selected step");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
