import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

function parseArgs(argv) {
  const args = { file: "", browser: "", screenshot: "" };
  for (let index = 0; index < argv.length; index += 1) {
    const item = argv[index];
    if (item === "--file") args.file = argv[++index] ?? "";
    else if (item === "--browser") args.browser = argv[++index] ?? "";
    else if (item === "--screenshot") args.screenshot = argv[++index] ?? "";
    else if (!args.file) args.file = item;
  }
  return args;
}

function browserCandidates() {
  const candidates = [];
  if (process.env.YUNCHAO_BROWSER) candidates.push(process.env.YUNCHAO_BROWSER);
  if (process.env.REA_BROWSER_EXECUTABLE) candidates.push(process.env.REA_BROWSER_EXECUTABLE);
  if (os.platform() === "win32") {
    candidates.push(
      "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
      "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
      "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
      "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    );
  } else if (os.platform() === "darwin") {
    candidates.push(
      "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    );
  } else {
    candidates.push(
      "/usr/bin/microsoft-edge",
      "/usr/bin/google-chrome",
      "/usr/bin/chromium",
      "/usr/bin/chromium-browser",
    );
  }
  return candidates.filter((candidate) => fs.existsSync(candidate));
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForJson(url, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) return await response.json();
    } catch {
      // Browser is still starting.
    }
    await sleep(150);
  }
  throw new Error(`timed out waiting for ${url}`);
}

class CdpClient {
  constructor(url) {
    this.url = url;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.events = [];
  }

  async connect() {
    this.socket = new WebSocket(this.url);
    await new Promise((resolve, reject) => {
      this.socket.addEventListener("open", resolve, { once: true });
      this.socket.addEventListener("error", reject, { once: true });
    });
    this.socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      if (message.id) {
        const callback = this.pending.get(message.id);
        if (!callback) return;
        this.pending.delete(message.id);
        if (message.error) callback.reject(new Error(message.error.message));
        else callback.resolve(message.result);
        return;
      }
      this.events.push(message);
      const handler = this.listeners.get(message.method);
      if (handler) handler(message.params);
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.socket.send(JSON.stringify({ id, method, params }));
    });
  }

  on(method, handler) {
    this.listeners.set(method, handler);
  }

  async evaluate(expression) {
    const result = await this.send("Runtime.evaluate", {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (result.exceptionDetails) {
      throw new Error(result.exceptionDetails.text ?? "evaluation failed");
    }
    return result.result?.value;
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.file) throw new Error("usage: node scripts/m4_offline_check.mjs <file>");
  const filePath = path.resolve(args.file);
  if (!fs.existsSync(filePath)) throw new Error(`file not found: ${filePath}`);
  const browser = args.browser || browserCandidates()[0];
  if (!browser) throw new Error("no local Chromium/Edge executable found");
  const port = await freePort();
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), "yunchao-m4-"));
  const browserProcess = spawn(
    browser,
    [
      "--headless=new",
      "--disable-gpu",
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-extensions",
      "--disable-background-networking",
      "--disable-component-update",
      "--disable-sync",
      "--metrics-recording-only",
      "--mute-audio",
      `--user-data-dir=${profileDir}`,
      `--remote-debugging-port=${port}`,
      "about:blank",
    ],
    { stdio: "ignore", windowsHide: true },
  );
  const consoleErrors = [];
  const externalNetwork = [];
  try {
    await waitForJson(`http://127.0.0.1:${port}/json/version`);
    const targets = await waitForJson(`http://127.0.0.1:${port}/json/list`);
    const page = targets.find((target) => target.type === "page");
    if (!page) throw new Error("no page target in headless browser");
    const cdp = new CdpClient(page.webSocketDebuggerUrl);
    await cdp.connect();
    cdp.on("Runtime.exceptionThrown", (params) => {
      consoleErrors.push(params.exceptionDetails?.text ?? "uncaught exception");
    });
    cdp.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        consoleErrors.push(
          (params.args ?? [])
            .map((item) => item.value ?? item.description ?? "")
            .join(" "),
        );
      }
    });
    cdp.on("Network.requestWillBeSent", (params) => {
      const url = params.request?.url ?? "";
      if (/^https?:/i.test(url)) externalNetwork.push(url);
    });
    await cdp.send("Runtime.enable");
    await cdp.send("Page.enable");
    await cdp.send("Network.enable");
    await cdp.send("Page.navigate", { url: pathToFileURL(filePath).href });
    let ready = false;
    for (let attempt = 0; attempt < 120; attempt += 1) {
      await sleep(100);
      const status = await cdp.evaluate(
        "document.querySelector('.header-status')?.innerText ?? ''",
      );
      if (String(status).includes("引擎就绪")) {
        ready = true;
        break;
      }
    }
    const pageInfo = await cdp.evaluate(`(() => {
      const resources = performance.getEntriesByType('resource')
        .map((entry) => entry.name)
        .filter((name) => !name.startsWith('data:'));
      return {
        title: document.title,
        status: document.querySelector('.header-status')?.innerText ?? '',
        tabCount: document.querySelectorAll('.workspace-tab').length,
        hasManualText: document.body.innerText.includes('辅助分析'),
        externalResources: resources,
        scriptSources: document.querySelectorAll('script[src]').length,
        linkSources: document.querySelectorAll('link[href]').length,
        bodyTextLength: document.body.innerText.length,
      };
    })()`);
    const report = {
      ok:
        ready &&
        pageInfo.tabCount === 3 &&
        pageInfo.scriptSources === 0 &&
        pageInfo.externalResources.length === 0 &&
        externalNetwork.length === 0 &&
        consoleErrors.length === 0,
      file: filePath,
      browser,
      ready,
      page: pageInfo,
      externalNetwork,
      consoleErrors,
    };
    if (args.screenshot) {
      const capture = await cdp.send("Page.captureScreenshot", { format: "png" });
      fs.writeFileSync(path.resolve(args.screenshot), Buffer.from(capture.data, "base64"));
      report.screenshot = path.resolve(args.screenshot);
    }
    console.log(JSON.stringify(report, null, 2));
    if (!report.ok) process.exitCode = 1;
    cdp.socket.close();
  } finally {
    browserProcess.kill();
    await sleep(300);
    try {
      fs.rmSync(profileDir, { recursive: true, force: true });
    } catch {
      // The browser may still be releasing files on Windows; temp cleanup is best effort.
    }
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
