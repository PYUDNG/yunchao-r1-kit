// ==UserScript==
// @name         AutoDL CPU 算力市场抢机助手
// @namespace    yunchao.autodl-cpu-sniper
// @version      2.0.0
// @description  在 AutoDL「租用新实例」页监测 CPU 空闲主机，直接提交按量计费创建订单（无需源实例/克隆）。
// @match        https://www.autodl.com/*
// @run-at       document-idle
// @grant        none
// @noframes
// ==/UserScript==

(function () {
  'use strict';

  const KEY_PREFIX = 'autodl-cpu-sniper:v2:';
  const LOCK_PREFIX = 'autodl-cpu-sniper:v2-lock:';
  const HOST_ID = 'autodl-cpu-sniper-host';
  const MAX_LOG_ENTRIES = 80;
  const PAGE_SIZE = 200;
  const MAX_PRICE_DEFAULT = 0.93;
  const INTERVAL_DEFAULT_MS = 800;
  const MIN_INTERVAL_MS = 500;
  const MAX_INTERVAL_MS = 10000;
  const POLL_TIMEOUT_MS = 8000;
  const ORDER_TIMEOUT_MS = 10000;
  const EXIST_TIMEOUT_MS = 120000;
  const STOCK_FAILURE_COOLDOWN_MS = 6000;
  const TRANSIENT_FAILURE_COOLDOWN_MS = 1500;
  const INTERVAL_OPTIONS = [500, 800, 1000, 2000, 5000];
  const CREATE_PATH = '/create';
  // AutoDL 基础镜像：PyTorch 2.1.2 / Python 3.10 / CUDA 11.8。
  // 该 UUID 读取自当前账号的 /api/v1/image/all；如果平台改版，在脚本里更新它即可。
  const MARKET_IMAGE_UUID = 'base-image-lbdbb183fk';
  const MARKET_IMAGE_LABEL = 'PyTorch 2.1.2 / Python 3.10 / CUDA 11.8';
  const KIT_REPO_URL = 'https://github.com/PYUDNG/yunchao-r1-kit';
  const KIT_DIR = '/root/autodl-tmp/yunchao-r1-kit';
  const KIT_COMMAND = 'source /etc/network_turbo >/dev/null 2>&1; rm -rf ' + KIT_DIR
    + '; git clone --depth 1 ' + KIT_REPO_URL + '.git ' + KIT_DIR
    + ' && bash ' + KIT_DIR + '/bootstrap.sh --run';

  if (window.top !== window.self) return;

  const path = location.pathname.replace(/\/+$/, '') || '/';

  // The monitor only runs on the real compute-market create page. On other
  // AutoDL pages a small badge points back to a still-running create tab/state.
  if (path !== CREATE_PATH) {
    showResumeBadgeOutsideCreatePage();
    return;
  }

  startCreatePage();

  function startCreatePage() {
    const stateKey = KEY_PREFIX + 'market';
    const lockName = LOCK_PREFIX + 'market';
    let ctx = null;
    let metaState = 'loading';
    let metaError = '';
    let metaRetryTimer = null;
    let metaRetryable = false;
    let tickTimer = null;
    let ticking = false;
    let consecutivePollErrors = 0;
    let lastPollErrorLogAt = 0;
    let lastTickStartedAt = 0;
    let throttleSuspected = false;
    let wakeLock = null;
    let collapsed = false;
    let primaryBusy = false;
    const recentFailures = new Map();

    async function bootstrap() {
      mountUi();
      bindUi();
      recoverInterruptedOrder();
      render();
      await loadContextAndResume();
    }

    function baseState() {
      return {
        version: 1,
        pageUrl: location.href,
        running: false,
        phase: 'idle',
        config: {
          maxHourly: MAX_PRICE_DEFAULT,
          intervalMs: INTERVAL_DEFAULT_MS,
          accepted: false
        },
        stats: {
          checks: 0,
          attempts: 0,
          startedAt: null,
          lastCheckAt: null,
          eligibleCount: 0,
          candidates: [],
          pollError: ''
        },
        success: null,
        lastError: null,
        pending: null,
        logs: [],
        updatedAt: Date.now()
      };
    }

    function normalizeConfig(raw) {
      const out = {
        maxHourly: MAX_PRICE_DEFAULT,
        intervalMs: INTERVAL_DEFAULT_MS,
        accepted: false
      };
      if (!raw || typeof raw !== 'object') return out;
      const price = Number(raw.maxHourly);
      if (Number.isFinite(price) && price > 0 && price <= 100) out.maxHourly = Math.round(price * 100) / 100;
      const interval = Number(raw.intervalMs);
      if (Number.isFinite(interval)) out.intervalMs = Math.min(MAX_INTERVAL_MS, Math.max(MIN_INTERVAL_MS, Math.round(interval)));
      out.accepted = !!raw.accepted;
      return out;
    }

    function normalizeState(raw) {
      const fallback = baseState();
      if (!raw || typeof raw !== 'object') return fallback;
      const out = Object.assign({}, fallback, raw);
      out.config = normalizeConfig(raw.config);
      out.stats = Object.assign({}, fallback.stats, raw.stats && typeof raw.stats === 'object' ? raw.stats : {});
      if (!Array.isArray(out.stats.candidates)) out.stats.candidates = [];
      out.stats.eligibleCount = Number.isFinite(Number(out.stats.eligibleCount)) ? Number(out.stats.eligibleCount) : 0;
      out.stats.checks = Number.isFinite(Number(out.stats.checks)) ? Number(out.stats.checks) : 0;
      out.stats.attempts = Number.isFinite(Number(out.stats.attempts)) ? Number(out.stats.attempts) : 0;
      if (typeof out.stats.pollError !== 'string') out.stats.pollError = '';
      out.logs = Array.isArray(raw.logs) ? raw.logs.slice(-MAX_LOG_ENTRIES).filter(isValidLogEntry) : [];
      if (!['idle', 'monitoring', 'ordering', 'success', 'error', 'stopped', 'unknown'].includes(out.phase)) out.phase = 'idle';
      if (typeof out.running !== 'boolean') out.running = false;
      if (out.phase === 'monitoring' && !out.running) out.phase = 'stopped';
      if (out.running && out.phase !== 'monitoring' && out.phase !== 'ordering') out.running = false;
      if (out.success && typeof out.success !== 'object') out.success = null;
      if (out.pending && typeof out.pending !== 'object') out.pending = null;
      return out;
    }

    function isValidLogEntry(entry) {
      return !!entry && typeof entry === 'object' && typeof entry.text === 'string' && Number.isFinite(Number(entry.t));
    }

    function readState() {
      try {
        const raw = localStorage.getItem(stateKey);
        if (!raw) return baseState();
        return normalizeState(JSON.parse(raw));
      } catch (_) {
        return baseState();
      }
    }

    function writeState(st) {
      try {
        if (st.logs.length > MAX_LOG_ENTRIES) st.logs.splice(0, st.logs.length - MAX_LOG_ENTRIES);
        st.updatedAt = Date.now();
        localStorage.setItem(stateKey, JSON.stringify(st));
      } catch (_) {
        // localStorage can be unavailable/full. Core polling should not crash.
      }
      return st;
    }

    function addLog(st, level, text) {
      st.logs.push({ t: Date.now(), level: level || 'info', text: String(text) });
      if (st.logs.length > MAX_LOG_ENTRIES) st.logs.splice(0, st.logs.length - MAX_LOG_ENTRIES);
    }

    function recoverInterruptedOrder() {
      const st = readState();
      if (st.phase === 'ordering') {
        st.running = false;
        st.phase = 'unknown';
        st.lastError = '上次提交创建实例的请求在拿到结果前页面已关闭或刷新，下单结果不明。请先到 AutoDL 控制台和费用订单核对，确认没有新建实例后再重新开启。';
        addLog(st, 'err', '检测到上次提交被中断：已停止自动操作，避免重复下单。');
        writeState(st);
      }
      st.pageUrl = location.href;
      writeState(st);
    }

    const el = {
      host: null,
      shadow: null,
      badge: null,
      detail: null,
      sourceLine: null,
      bgNotice: null,
      availCount: null,
      priceHint: null,
      candidates: null,
      maxPrice: null,
      interval: null,
      accept: null,
      primary: null,
      stats: null,
      logs: null,
      resultBox: null,
      resultTitle: null,
      resultText: null,
      collapse: null,
      body: null,
      clearLog: null
    };

    bootstrap();

    function mountUi() {
      const old = document.getElementById(HOST_ID);
      if (old) old.remove();
      const host = document.createElement('div');
      host.id = HOST_ID;
      host.style.all = 'initial';
      host.style.position = 'fixed';
      host.style.right = '16px';
      host.style.bottom = '16px';
      host.style.width = 'min(372px, calc(100vw - 24px))';
      host.style.zIndex = '2147483646';
      host.style.fontFamily = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif';
      const shadow = host.attachShadow({ mode: 'open' });
      shadow.innerHTML = `
        <style>
          * { box-sizing: border-box; }
          .card {
            color: #172033;
            background: #f8fafc;
            border: 1px solid #cfd8e6;
            border-radius: 16px;
            box-shadow: 0 18px 50px rgba(15, 23, 42, .28), 0 2px 8px rgba(15, 23, 42, .12);
            overflow: hidden;
            max-height: calc(100vh - 32px);
            display: flex;
            flex-direction: column;
            font-size: 13px;
            line-height: 1.45;
          }
          .head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 12px 14px;
            color: #fff;
            background: linear-gradient(135deg, #10234e 0%, #1c3e87 60%, #2c5fbd 100%);
            flex: none;
          }
          .title { font-size: 15px; font-weight: 700; letter-spacing: .2px; }
          .srcline { margin-top: 2px; font-size: 11px; color: #d5e2ff; word-break: break-all; }
          .iconbtn {
            width: 28px; height: 28px; flex: none;
            border: 1px solid rgba(255,255,255,.28);
            border-radius: 8px;
            background: rgba(255,255,255,.08);
            color: #fff; cursor: pointer; font-size: 18px; line-height: 1;
          }
          .body { padding: 12px 14px 14px; overflow: auto; }
          .statusrow { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 9px; }
          .badge {
            display: inline-flex; align-items: center; gap: 6px;
            border-radius: 999px; padding: 3px 9px;
            font-size: 12px; font-weight: 700; white-space: nowrap;
            background: #e8edf5; color: #475569;
          }
          .badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #94a3b8; }
          .badge.live { background: #dcfce7; color: #166534; }
          .badge.live::before { background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.16); }
          .badge.hot { background: #ffedd5; color: #9a3412; }
          .badge.hot::before { background: #f97316; }
          .badge.ok { background: #bbf7d0; color: #14532d; }
          .badge.ok::before { background: #16a34a; }
          .badge.err { background: #fee2e2; color: #991b1b; }
          .badge.err::before { background: #ef4444; }
          .badge.warn { background: #fef3c7; color: #92400e; }
          .badge.warn::before { background: #f59e0b; }
          .detail { flex: 1; min-width: 0; color: #475569; font-size: 12px; word-break: break-word; }
          .notice {
            margin-bottom: 9px; padding: 7px 9px;
            border: 1px solid #fcd34d; border-radius: 8px;
            background: #fff7d6; color: #854d0e; font-size: 12px;
          }
          .metric {
            display: flex; align-items: baseline; justify-content: space-between; gap: 10px;
            padding: 9px 10px; border-radius: 10px;
            border: 1px solid #dbe4f0; background: #fff;
          }
          .metric .label { color: #64748b; font-size: 12px; }
          .metric .value { font-size: 13px; color: #334155; }
          .metric strong { font-size: 20px; line-height: 1; color: #1d4ed8; }
          .cands { min-height: 20px; margin: 6px 2px 9px; color: #475569; font-size: 12px; word-break: break-word; }
          .fields { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
          label.field { display: flex; flex-direction: column; gap: 4px; color: #475569; font-size: 12px; }
          input[type=number], select {
            font: inherit; color: #0f172a; background: #fff;
            width: 100%; border: 1px solid #cbd5e1; border-radius: 8px;
            padding: 6px 8px; outline: none;
          }
          input[type=number]:focus, select:focus { border-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59,130,246,.14); }
          input:disabled, select:disabled { background: #eef2f7; color: #64748b; cursor: not-allowed; }
          .costnote { margin: 0 0 8px; padding: 7px 9px; border-radius: 8px; background: #eff6ff; color: #334155; font-size: 12px; }
          .accept { display: flex; gap: 7px; align-items: flex-start; margin: 0 0 9px; color: #334155; font-size: 12px; cursor: pointer; }
          .accept input { flex: none; margin-top: 2px; }
          .primary {
            width: 100%; border: 0; border-radius: 9px; padding: 9px 12px;
            font: inherit; font-weight: 700; font-size: 14px; color: #fff; cursor: pointer;
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            box-shadow: 0 5px 14px rgba(37, 99, 235, .25);
          }
          .primary:hover:not(:disabled) { filter: brightness(1.06); }
          .primary.stop { background: linear-gradient(135deg, #dc2626, #b91c1c); box-shadow: 0 5px 14px rgba(220,38,38,.22); }
          .primary:disabled { opacity: .5; cursor: not-allowed; box-shadow: none; }
          .stats { margin: 7px 0 8px; color: #64748b; font-size: 11px; word-break: break-word; }
          .loghead { display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; color: #64748b; font-size: 11px; }
          .link { border: 0; background: transparent; padding: 0; color: #2563eb; font: inherit; cursor: pointer; }
          .logs {
            height: 108px; overflow: auto; border-radius: 8px; padding: 6px 8px;
            background: #0f172a; color: #dbeafe; font-family: Consolas, "Courier New", monospace;
            font-size: 11px; line-height: 1.5; white-space: pre-wrap; word-break: break-word;
          }
          .logline { display: block; }
          .logline.warn { color: #fde68a; }
          .logline.err { color: #fca5a5; }
          .logline.hit { color: #fdba74; }
          .logline.success { color: #86efac; }
          .result { margin-bottom: 9px; border-radius: 9px; padding: 8px 9px; border: 1px solid; font-size: 12px; }
          .result[hidden] { display: none; }
          .result.success { border-color: #86efac; background: #f0fdf4; color: #14532d; }
          .result.error { border-color: #fca5a5; background: #fef2f2; color: #7f1d1d; }
          .result.warn { border-color: #fcd34d; background: #fffbeb; color: #78350f; }
          .result strong { display: block; margin-bottom: 3px; font-size: 13px; }
          .result .mono { font-family: Consolas, monospace; word-break: break-all; }
          .result a { color: #1d4ed8; text-decoration: underline; }
          a { color: inherit; }
        </style>
        <div class="card" id="card">
          <div class="head">
            <div>
              <div class="title">AutoDL · CPU 抢机助手</div>
              <div class="srcline" id="sourceLine">正在读取算力市场配置…</div>
            </div>
            <button class="iconbtn" id="collapse" type="button" title="折叠/展开" aria-label="折叠或展开面板">−</button>
          </div>
          <div class="body" id="panelBody">
            <div class="statusrow">
              <span class="badge" id="stateBadge">待机</span>
              <span class="detail" id="detail">正在读取配置…</span>
            </div>
            <div class="notice" id="bgNotice" hidden></div>
            <div class="result" id="resultBox" hidden>
              <strong id="resultTitle"></strong>
              <div id="resultText"></div>
              <div style="margin-top:5px"><button class="link" id="copyInit" type="button">复制实例初始化命令</button></div>
              <div style="margin-top:5px"><a href="/console/instance/list" target="_blank" rel="noopener noreferrer">打开 AutoDL 实例列表核对 ↗</a></div>
            </div>
            <div class="metric">
              <div>
                <div class="label">当前可抢</div>
                <div class="cands" id="cands" style="margin:1px 0 0;min-height:0">尚未开始检查</div>
              </div>
              <div class="value"><strong id="availCount">—</strong> 台 <span id="priceHint"></span></div>
            </div>
            <div class="fields">
              <label class="field">最高单价（元/时）
                <input id="maxPrice" type="number" min="0.01" max="100" step="0.01" inputmode="decimal">
              </label>
              <label class="field">检查间隔
                <select id="interval"></select>
              </label>
            </div>
            <div class="costnote">从算力市场直接创建（不依赖源实例）：CPU 32 核、按量计费、仅系统盘、不扩容；订单成功即开始计费。仅选择页面判定可选且价格不超限的主机。</div>
            <label class="accept"><input id="accept" type="checkbox"> 我知道：抢到后会自动创建并开机，并产生 AutoDL 费用。</label>
            <button class="primary" id="primary" type="button">开始自动抢机</button>
            <div class="stats" id="stats"></div>
            <div class="loghead"><span>运行记录（最新在下方）</span><button class="link" id="clearLog" type="button">清空日志</button></div>
            <div class="logs" id="logs"></div>
          </div>
        </div>
      `;
      document.documentElement.appendChild(host);
      el.host = host;
      el.shadow = shadow;
      const idMap = {
        stateBadge: 'badge', detail: 'detail', sourceLine: 'sourceLine', bgNotice: 'bgNotice',
        availCount: 'availCount', priceHint: 'priceHint', cands: 'candidates', maxPrice: 'maxPrice',
        interval: 'interval', accept: 'accept', primary: 'primary', stats: 'stats', logs: 'logs',
        resultBox: 'resultBox', resultTitle: 'resultTitle', resultText: 'resultText', copyInit: 'copyInit',
        collapse: 'collapse', panelBody: 'panelBody', clearLog: 'clearLog'
      };
      for (const [id, key] of Object.entries(idMap)) el[key] = shadow.getElementById(id);
      for (const ms of INTERVAL_OPTIONS) {
        const opt = document.createElement('option');
        opt.value = String(ms);
        opt.textContent = ms === 500 ? '0.5 秒（极速）' : ms === 800 ? '0.8 秒（推荐）' : ms === 1000 ? '1 秒' : ms === 2000 ? '2 秒' : '5 秒';
        el.interval.appendChild(opt);
      }
      return el;
    }

    function mountFatalNotice(message) {
      const host = document.createElement('div');
      host.id = HOST_ID;
      host.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:2147483646;width:min(372px,calc(100vw - 24px));font-family:Microsoft YaHei,sans-serif;';
      const box = document.createElement('div');
      box.style.cssText = 'background:#fff7ed;border:1px solid #fdba74;border-radius:12px;padding:12px 14px;color:#7c2d12;font-size:13px;line-height:1.6;box-shadow:0 12px 30px rgba(15,23,42,.2);';
      box.textContent = 'AutoDL CPU 抢机助手：' + message;
      host.appendChild(box);
      document.documentElement.appendChild(host);
    }

    function bindUi() {
      el.collapse.addEventListener('click', () => {
        collapsed = !collapsed;
        el.panelBody.style.display = collapsed ? 'none' : '';
        el.collapse.textContent = collapsed ? '+' : '−';
      });
      el.accept.addEventListener('change', () => {
        const st = readState();
        if (st.running || st.phase === 'ordering') { el.accept.checked = st.config.accepted; return; }
        st.config.accepted = !!el.accept.checked;
        writeState(st);
        render();
      });
      el.maxPrice.addEventListener('change', saveConfigFromInputs);
      el.interval.addEventListener('change', saveConfigFromInputs);
      el.primary.addEventListener('click', onPrimaryClick);
      el.clearLog.addEventListener('click', () => {
        const st = readState();
        st.logs = [];
        writeState(st);
        render();
      });
      el.copyInit.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(KIT_COMMAND);
          const st = readState();
          addLog(st, 'info', '已复制实例初始化命令，请在实例的 JupyterLab 终端中粘贴执行。');
          writeState(st);
          render();
        } catch (_) {
          alert(KIT_COMMAND);
        }
      });
      window.addEventListener('storage', (ev) => {
        if (ev.key !== stateKey) return;
        render();
        const st = readState();
        // A follower tab keeps a slow tick of its own so it can take over via
        // Web Locks if the leader closes. Only kick it when it has no timer
        // yet (e.g. another tab just pressed Start); don't ping-pong on every
        // heartbeat write from the leader.
        if (!st.running || st.phase !== 'monitoring') releaseWakeLock();
        if (st.running && st.phase === 'monitoring' && tickTimer === null && !ticking) kickNow(0);
      });
      document.addEventListener('visibilitychange', () => {
        render();
        if (document.visibilityState === 'visible') {
          if (readState().running) {
            requestWakeLock();
            kickNow(0);
          }
        }
      });
      window.addEventListener('focus', () => {
        if (readState().running) kickNow(0);
      });
    }

    function saveConfigFromInputs() {
      const st = readState();
      if (st.running || st.phase === 'ordering') return;
      const parsed = readInputConfig(st.config.accepted);
      if (!parsed.ok) {
        render();
        return;
      }
      st.config = parsed.config;
      writeState(st);
      render();
    }

    function readInputConfig(accepted) {
      const price = Number(el.maxPrice.value);
      const interval = Number(el.interval.value);
      if (!Number.isFinite(price) || price <= 0 || price > 100) {
        return { ok: false, error: '最高单价请填写 0.01～100 之间的数字。' };
      }
      if (!Number.isFinite(interval) || interval < MIN_INTERVAL_MS || interval > MAX_INTERVAL_MS) {
        return { ok: false, error: '检查间隔必须在 0.5～10 秒之间。' };
      }
      return { ok: true, config: normalizeConfig({ maxHourly: price, intervalMs: interval, accepted: !!accepted }) };
    }

    async function loadContextAndResume() {
      metaState = 'loading';
      metaError = '';
      metaRetryable = false;
      render();
      try {
        ctx = await loadContext();
        metaState = ctx.ok ? 'ready' : 'error';
        if (!ctx.ok) metaError = ctx.errors.join('；');
      } catch (err) {
        metaState = 'error';
        metaError = '读取算力市场配置失败：' + errorMessage(err);
        metaRetryable = !(err && (err.status === 401 || err.status === 403));
      }
      if (metaState === 'ready') {
        const st = readState();
        st.pageUrl = location.href;
        writeState(st);
        render();
        if (st.running && st.phase === 'monitoring') {
          addLog(st, 'info', '页面已载入，继续上次的监控。');
          writeState(st);
          render();
          requestWakeLock();
          kickNow(0);
        }
      } else {
        render();
        if (metaRetryable) {
          clearTimeout(metaRetryTimer);
          metaRetryTimer = setTimeout(() => {
            if (metaState !== 'ready') void loadContextAndResume();
          }, 3000);
        }
      }
    }

    async function loadContext() {
      const commonJson = await api('GET', '/api/v1/common', { needAuth: false, timeoutMs: 8000 });
      if (!isSuccess(commonJson)) throw new Error(commonJson && commonJson.msg ? commonJson.msg : 'common 接口失败');
      const regions = (commonJson.data && Array.isArray(commonJson.data.region_list)) ? commonJson.data.region_list : [];
      const signSet = new Set();
      for (const r of regions) {
        if (r && r.visible === 'all' && r.region_sign) signSet.add(r.region_sign);
      }
      const issues = [];
      if (signSet.size === 0) issues.push('无法读取 AutoDL 地区列表');
      let imageLabel = '';
      try {
        const imageJson = await api('POST', '/api/v1/image/all', { body: {}, timeoutMs: 8000 });
        if (isSuccess(imageJson)) {
          const search = (nodes, trail) => {
            for (const node of (Array.isArray(nodes) ? nodes : [])) {
              if (!node || typeof node !== 'object') continue;
              const leaf = node.label_name && typeof node.label_name === 'object' ? node.label_name : null;
              const label = leaf ? (leaf.v || '') : (node.label || node.label_name || '');
              const next = trail.concat(label ? [String(label)] : []);
              const uuid = (leaf && leaf.uuid) || node.image_uuid || '';
              if (uuid === MARKET_IMAGE_UUID) {
                imageLabel = next.join(' / ');
                return true;
              }
              if (search(node.children, next)) return true;
            }
            return false;
          };
          search(imageJson.data, []);
        }
      } catch (err) {
        issues.push('读取镜像列表失败：' + errorMessage(err));
      }
      if (!imageLabel) {
        issues.push('当前账号可用镜像里找不到冻结的 CPU 基础镜像 ' + MARKET_IMAGE_UUID);
      }
      return {
        ok: issues.length === 0,
        errors: issues,
        regionSignList: Array.from(signSet),
        regionName: '全部可见地区（' + signSet.size + ' 个）',
        gpuName: 'CPU',
        imageUuid: MARKET_IMAGE_UUID,
        imageLabel
      };
    }

    function onPrimaryClick() {
      if (primaryBusy) return;
      const current = readState();
      if (current.phase === 'ordering') return;
      if (current.running && current.phase === 'monitoring') {
        stopMonitoring('已手动停止监控。');
        return;
      }
      if (current.phase === 'unknown') {
        const ack = readState();
        ack.phase = 'stopped';
        ack.running = false;
        ack.lastError = null;
        addLog(ack, 'info', '已手动清除“下单结果未知”警告。请确认已在控制台核对过。');
        writeState(ack);
        render();
        return;
      }
      if (metaState !== 'ready' || !ctx || !ctx.ok) {
        render();
        return;
      }
      if (!el.accept.checked) {
        render();
        return;
      }
      const parsed = readInputConfig(true);
      if (!parsed.ok) {
        alert(parsed.error);
        return;
      }
      const st = readState();
      if (st.running) return;
      st.config = parsed.config;
      st.running = true;
      st.phase = 'monitoring';
      st.lastError = null;
      st.success = null;
      st.pending = null;
      st.stats = {
        checks: 0,
        attempts: 0,
        startedAt: Date.now(),
        lastCheckAt: null,
        eligibleCount: 0,
        candidates: [],
        pollError: ''
      };
      recentFailures.clear();
      consecutivePollErrors = 0;
      throttleSuspected = false;
      addLog(st, 'info', '开始监控 CPU：最高 ¥' + parsed.config.maxHourly.toFixed(2) + '/时，每 ' + parsed.config.intervalMs + ' 毫秒检查一次。');
      writeState(st);
      render();
      requestWakeLock();
      kickNow(0);
    }

    function stopMonitoring(reasonText) {
      const st = readState();
      if (st.phase === 'ordering') return;
      if (!st.running && st.phase !== 'monitoring') return;
      st.running = false;
      st.phase = 'stopped';
      st.lastError = null;
      st.pending = null;
      addLog(st, 'info', reasonText || '已手动停止监控。');
      writeState(st);
      render();
      releaseWakeLock();
    }

    function render() {
      if (!el || !el.badge) return;
      const st = readState();
      const phase = st.phase;
      const running = !!st.running && phase === 'monitoring';
      const ordering = phase === 'ordering';
      const locked = running || ordering;

      if (ctx) {
        el.sourceLine.textContent = '算力市场直创 · ' + ctx.regionName + ' · CPU 32 核 · 基础镜像 ' + MARKET_IMAGE_LABEL;
      } else if (metaState === 'loading') {
        el.sourceLine.textContent = '算力市场直创 · 正在读取地区和镜像信息…';
      } else {
        el.sourceLine.textContent = '算力市场直创 · 配置读取失败';
      }

      let label = '待机';
      let tone = '';
      if (phase === 'monitoring') {
        if (st.stats.pollError) { label = '网络波动'; tone = 'warn'; }
        else { label = '监控中'; tone = 'live'; }
      } else if (phase === 'ordering') { label = '正在提交创建'; tone = 'hot'; }
      else if (phase === 'success') { label = '已抢到'; tone = 'ok'; }
      else if (phase === 'error') { label = '已停止'; tone = 'err'; }
      else if (phase === 'unknown') { label = '需要核对'; tone = 'warn'; }
      else if (phase === 'stopped') { label = '已停止'; tone = ''; }
      el.badge.textContent = label;
      el.badge.className = 'badge' + (tone ? ' ' + tone : '');

      let detail = '';
      if (metaState === 'loading') detail = '正在读取源实例和地区信息…';
      else if (metaState === 'error') detail = metaError || '配置读取失败';
      else if (phase === 'idle') detail = '确认费用提示后，点击下方按钮开始盯机';
      else if (phase === 'monitoring') {
        detail = st.stats.pollError ? '上次查询失败，自动重试中：' + st.stats.pollError : '等待有资源释放，发现可用 CPU 主机会立即创建';
      } else if (phase === 'ordering') {
        detail = '正在向 ' + (st.pending && (st.pending.alias || st.pending.machineId) || '空闲主机') + ' 提交创建请求，勿关闭标签页';
      } else if (phase === 'success') detail = st.success && st.success.uuid ? '新实例 ' + st.success.uuid : '创建下单已成功';
      else if (phase === 'error') detail = st.lastError || '已停止，请检查错误信息';
      else if (phase === 'unknown') detail = '上次下单结果未知，请先到控制台和订单页核对';
      else if (phase === 'stopped') detail = '当前没有监控；可再次开始';
      el.detail.textContent = detail;

      const bgShown = (st.running && document.hidden) || (throttleSuspected && running);
      el.bgNotice.hidden = !bgShown;
      el.bgNotice.textContent = throttleSuspected
        ? '检测到浏览器降低了计时器频率。抢机时请让这个标签页保持在前台（不要最小化或切到后台）。'
        : '这个标签页目前在后台，浏览器可能把检查频率降到约每分钟一次。请回到本页前台。';

      const priceText = st.config.maxHourly.toFixed(2);
      el.priceHint.textContent = '（≤ ¥' + priceText + '/时）';
      el.availCount.textContent = st.stats.lastCheckAt ? String(st.stats.eligibleCount) : '—';
      if (st.stats.lastCheckAt) {
        el.candidates.textContent = st.stats.eligibleCount > 0 && st.stats.candidates.length
          ? st.stats.candidates.map(c => (c.alias || c.machine_id) + ' · 空闲 ' + c.idle + ' · ¥' + Number(c.price).toFixed(2) + '/时').join('　') + (st.stats.eligibleCount > st.stats.candidates.length ? '　…' : '')
          : '当前没有符合价格和在线/名额条件的空闲 CPU';
      } else {
        el.candidates.textContent = running ? '等待第一次检查…' : '尚未开始检查';
      }

      if (!locked) {
        const shadowActive = el.shadow && el.shadow.activeElement;
        if (shadowActive !== el.maxPrice) el.maxPrice.value = priceText;
        if (shadowActive !== el.interval) el.interval.value = String(st.config.intervalMs);
        el.accept.checked = !!st.config.accepted;
      }
      el.maxPrice.disabled = locked;
      el.interval.disabled = locked;
      el.accept.disabled = locked;
      el.clearLog.disabled = ordering;

      el.primary.classList.toggle('stop', running);
      if (ordering) {
        el.primary.textContent = '正在提交创建…';
        el.primary.disabled = true;
      } else if (running) {
        el.primary.textContent = '停止监控';
        el.primary.disabled = false;
      } else if (phase === 'unknown') {
        el.primary.textContent = '我已核对，清除警告';
        el.primary.disabled = false;
      } else if (phase === 'success') {
        el.primary.textContent = '再次开始盯机';
        el.primary.disabled = metaState !== 'ready' || !st.config.accepted;
      } else if (phase === 'error' || phase === 'stopped') {
        el.primary.textContent = '重新开始盯机';
        el.primary.disabled = metaState !== 'ready' || !st.config.accepted;
      } else {
        el.primary.textContent = '开始自动抢机';
        el.primary.disabled = metaState !== 'ready' || !st.config.accepted;
      }
      if (metaState !== 'ready' && !running && phase !== 'unknown') el.primary.disabled = true;

      const parts = [];
      if (st.stats.lastCheckAt) parts.push('已检查 ' + Number(st.stats.checks).toLocaleString('zh-CN') + ' 次');
      if (st.stats.lastCheckAt) parts.push('最近检查 ' + fmtClock(st.stats.lastCheckAt));
      if (st.stats.attempts > 0) parts.push('已发起创建 ' + st.stats.attempts + ' 次');
      if (running && st.stats.startedAt) parts.push('已运行 ' + fmtDuration(Date.now() - st.stats.startedAt));
      if (st.stats.pollError) parts.push('查询错误：' + st.stats.pollError);
      el.stats.textContent = parts.join(' · ');

      const result = st.phase === 'success' ? st.success : null;
      if (st.phase === 'success' && result) {
        el.resultBox.hidden = false;
        el.resultBox.className = 'result success';
        el.resultTitle.textContent = '创建下单成功' + (result.alias ? ' · ' + result.alias : '');
        let txt = '新实例 UUID：' + (result.uuid || '接口未返回，请到控制台查看') + '；按量计费 ¥' + Number(result.price || 0).toFixed(2) + '/时。自动下单已停止。';
        if (result.uuid && result.exists === true) txt += ' 控制台已能查到这个实例。';
        else if (result.uuid && result.timeout) txt += ' 两分钟内尚未查到实例，请到控制台/订单核对。';
        else if (result.uuid) txt += ' 正在等待实例出现在控制台…';
        txt += ' 实例启动后，请在 JupyterLab 终端执行「复制实例初始化命令」得到的命令：自动拉取冻结的 GitHub 部署包并运行只读诊断。';
        el.resultText.textContent = txt;
      } else if (st.phase === 'error') {
        el.resultBox.hidden = false;
        el.resultBox.className = 'result error';
        el.resultTitle.textContent = '已停止：' + (st.lastError || '发生错误');
        el.resultText.textContent = '没有继续自动下单。处理完上面的问题后，可以重新点击开始。';
      } else if (st.phase === 'unknown') {
        el.resultBox.hidden = false;
        el.resultBox.className = 'result warn';
        el.resultTitle.textContent = '下单结果未知：请先核对，勿直接重试';
        el.resultText.textContent = st.lastError || '请求可能已到达 AutoDL 服务器。请到实例列表和费用订单确认是否创建了新实例。';
      } else {
        el.resultBox.hidden = true;
      }

      const lines = st.logs.slice(-24);
      if (lines.length === 0) {
        el.logs.textContent = '还没有运行记录。';
      } else {
        el.logs.textContent = '';
        for (const entry of lines) {
          const line = document.createElement('span');
          line.className = 'logline' + (entry.level && entry.level !== 'info' ? ' ' + entry.level : '');
          line.textContent = '[' + fmtClock(entry.t) + '] ' + entry.text;
          el.logs.appendChild(line);
        }
        el.logs.scrollTop = el.logs.scrollHeight;
      }
    }

    function kickNow(delay) {
      if (metaState !== 'ready') return;
      const st = readState();
      if (!st.running || st.phase !== 'monitoring') return;
      if (ticking) return;
      if (tickTimer !== null) clearTimeout(tickTimer);
      tickTimer = setTimeout(() => { tickTimer = null; void tick(); }, Math.max(0, delay || 0));
    }

    function scheduleNext(delay) {
      if (tickTimer !== null) clearTimeout(tickTimer);
      tickTimer = setTimeout(() => { tickTimer = null; void tick(); }, Math.max(0, delay));
    }

    async function tick() {
      if (ticking) return;
      const before = readState();
      if (!before.running || before.phase !== 'monitoring' || metaState !== 'ready') { render(); return; }

      const secondTickGap = lastTickStartedAt ? Date.now() - lastTickStartedAt : 0;
      if (document.hidden && lastTickStartedAt && secondTickGap > Math.max(3000, before.config.intervalMs * 3 + 1200)) {
        if (!throttleSuspected) {
          addLog(before, 'warn', '检测到浏览器把后台计时器降频了；请把此标签页保持在前台以保证抢机速度。');
          writeState(before);
        }
        throttleSuspected = true;
      }
      lastTickStartedAt = Date.now();
      ticking = true;
      let lockBusy = false;
      try {
        if (navigator.locks && typeof navigator.locks.request === 'function') {
          await navigator.locks.request(lockName, { ifAvailable: true }, async (lock) => {
            if (!lock) { lockBusy = true; return; }
            const fresh = readState();
            if (!fresh.running || fresh.phase !== 'monitoring') return;
            await runMonitoringPass();
          });
        } else {
          await runMonitoringPass();
        }
      } catch (err) {
        handlePollFailure(err);
      } finally {
        ticking = false;
      }
      const st = readState();
      if (st.running && st.phase === 'monitoring') {
        const base = normalizeConfig(st.config).intervalMs;
        let delay = base + Math.floor(Math.random() * Math.min(120, Math.round(base * 0.12)));
        if (consecutivePollErrors > 0) {
          delay = Math.min(12000, Math.max(base * 2, Math.round(base * Math.pow(2, Math.min(consecutivePollErrors, 4)))));
        } else if (lockBusy) {
          // Another tab is the current leader. Keep a slow fallback tick so
          // this tab can take over if the leader closes, without doubling load.
          delay = Math.max(delay, Math.round(base * 3 + Math.random() * base));
        }
        scheduleNext(delay);
      }
      render();
    }

    async function runMonitoringPass() {
      let st = readState();
      if (!st.running || st.phase !== 'monitoring') return;
      let rows;
      try {
        rows = await fetchMachineRows(ctx);
      } catch (err) {
        handlePollFailure(err);
        return;
      }
      consecutivePollErrors = 0;
      st = readState();
      if (!st.running || st.phase !== 'monitoring') return;

      const prevCount = Number(st.stats.eligibleCount) || 0;
      const prevCandidates = Array.isArray(st.stats.candidates) ? st.stats.candidates : [];
      const prevKey = candidateKey(prevCandidates);
      const eligible = selectableMachines(rows, ctx, st.config);
      const nextKey = candidateKey(eligible);
      st.stats.checks = (Number(st.stats.checks) || 0) + 1;
      st.stats.lastCheckAt = Date.now();
      st.stats.eligibleCount = eligible.length;
      st.stats.candidates = eligible.slice(0, 3).map(compactCandidate);
      st.stats.pollError = '';

      if (eligible.length > 0 && prevCount === 0) {
        addLog(st, 'hit', '发现 ' + eligible.length + ' 台符合条件：' + eligible.slice(0, 3).map(displayCandidate).join('；'));
      } else if (eligible.length > 0 && nextKey !== prevKey) {
        addLog(st, 'info', '可抢主机变化：' + eligible.slice(0, 3).map(displayCandidate).join('；'));
      } else if (eligible.length === 0 && prevCount > 0) {
        addLog(st, 'info', '刚才的空闲主机已被占走，继续监控。');
      }
      writeState(st);
      render();

      if (eligible.length > 0) {
        await attemptCandidates(eligible);
      }
    }

    async function fetchMachineRows(context) {
      const bodyBase = {
        charge_type: 'payg',
        region_sign: '',
        gpu_type_name: [context.gpuName],
        machine_tag_name: [],
        gpu_idle_num: 1,
        mount_net_disk: false,
        instance_disk_size_order: '',
        date_range: '',
        date_from: '',
        date_to: '',
        page_size: PAGE_SIZE,
        pay_price_order: '',
        gpu_idle_type: '',
        default_order: true,
        region_sign_list: context.regionSignList,
        cpu_arch: [],
        chip_corp: []
      };
      const all = [];
      let page = 1;
      let maxPage = 1;
      do {
        const json = await api('POST', '/api/v1/user/machine/list', {
          body: Object.assign({}, bodyBase, { page_index: page }),
          timeoutMs: POLL_TIMEOUT_MS
        });
        if (!isSuccess(json)) {
          const err = new Error((json && json.msg) || (json && json.code) || '主机列表查询失败');
          err.code = json && json.code;
          throw err;
        }
        const data = json.data || {};
        if (Array.isArray(data.list)) all.push(...data.list);
        maxPage = Math.max(1, Number(data.max_page) || Math.ceil((Number(data.result_total) || all.length) / PAGE_SIZE));
        page += 1;
      } while (page <= maxPage && page <= 20);
      return all;
    }

    function selectableMachines(rows, context, config) {
      const maxPrice = Number(config.maxHourly);
      return (Array.isArray(rows) ? rows : []).filter((m) => {
        if (!m || !m.machine_id) return false;
        if (m.gpu_name !== 'CPU') return false;
        if (m.payg === false) return false;
        if (!(Number(m.gpu_idle_num) > 0)) return false;
        if ([3, 4, 5, 6].includes(m.on_line)) return false; // AutoDL UI treats these as unavailable/maintenance.
        if (!(Number(m.max_instance_num) > Number(m.binding_instance_num))) return false;
        if (!(Number(m.payg_price) / 1000 <= maxPrice + 1e-9)) return false;
        return true;
      }).sort((a, b) => {
        return (Number(a.payg_price) - Number(b.payg_price))
          || (Number(b.gpu_idle_num) - Number(a.gpu_idle_num))
          || String(a.machine_id).localeCompare(String(b.machine_id));
      });
    }

    function candidateKey(list) {
      return (Array.isArray(list) ? list : []).map(x => String(x.machine_id) + ':' + String(x.gpu_idle_num || x.idle || '')).join('|');
    }

    function compactCandidate(m) {
      return { machine_id: m.machine_id, alias: (m.machine_alias || '') + (m.region_name ? '·' + m.region_name : ''), idle: Number(m.gpu_idle_num) || 0, price: (Number(m.payg_price) || 0) / 1000 };
    }

    function displayCandidate(m) {
      return (m.machine_alias || m.machine_id) + (m.region_name ? '·' + m.region_name : '') + '（空闲 ' + (m.gpu_idle_num || m.idle) + '，¥' + (Number(m.payg_price || m.price) / 1000).toFixed(2) + '/时）';
    }

    async function attemptCandidates(candidates) {
      for (const m of candidates) {
        const st = readState();
        if (!st.running || st.phase !== 'monitoring') return;
        const recent = recentFailures.get(m.machine_id);
        if (recent && recent.until > Date.now()) continue;
        const outcome = await submitOrder(m);
        if (outcome === 'success' || outcome === 'stop') return;
        // 'retry': immediately try the next available eligible host from the same snapshot.
      }
    }

    function buildOrderPayload(m) {
      return {
        instance_info: {
          machine_id: m.machine_id,
          charge_type: 'payg',
          req_gpu_amount: 1,
          base_image_uuid: ctx.imageUuid,
          instance_name: '',
          private_image_uuid: '',
          reproduction_uuid: '',
          cg_application_uuid: '',
          cg_application_info: { image_name: '', current_version_id: 0, current_version: '', image_id: 0 },
          expand_data_disk: 0,
          reproduction_id: 0
        },
        price_info: {
          coupon_id_list: [],
          machine_id: m.machine_id,
          charge_type: 'payg',
          duration: 1,
          num: 1,
          expand_data_disk: 0
        }
      };
    }

    async function submitOrder(m) {
      let st = readState();
      if (!st.running || st.phase !== 'monitoring') return 'stop';
      const payload = buildOrderPayload(m);
      st.phase = 'ordering';
      st.pending = { machineId: m.machine_id, alias: m.machine_alias || m.machine_id, price: (Number(m.payg_price) || 0) / 1000, at: Date.now() };
      st.stats.attempts = (Number(st.stats.attempts) || 0) + 1;
      addLog(st, 'hit', (m.machine_alias || m.machine_id) + ' 有 ' + m.gpu_idle_num + ' 个空闲，立即提交创建（¥' + (Number(m.payg_price) / 1000).toFixed(2) + '/时）…');
      writeState(st);
      render();

      let response = null;
      let json = null;
      let raw = '';
      try {
        const res = await fetchWithTimeout('/api/v1/order/instance/create/payg', {
          method: 'POST',
          headers: Object.assign({ 'content-type': 'application/json;charset=UTF-8' }, authHeaders()),
          body: JSON.stringify(payload),
          credentials: 'include',
          cache: 'no-store'
        }, ORDER_TIMEOUT_MS);
        response = res;
        try { raw = await res.text(); } catch (_) { raw = ''; }
        try { json = raw ? JSON.parse(raw) : null; } catch (_) { json = null; }
      } catch (err) {
        return handleUnknownOrderResult(m, err);
      }

      if (response && response.ok && json && json.code === 'Success') {
        handleOrderSuccess(m, json.data);
        return 'success';
      }
      if (response && (response.status === 401 || response.status === 403 || response.status === 400 || response.status === 422)) {
        fatalOrderError(m, (json && json.msg) || ('HTTP ' + response.status + '，创建请求被拒绝'));
        return 'stop';
      }
      if (response && response.ok && json && typeof json.code === 'string') {
        return handleBusinessOrderResult(m, json);
      }
      return handleUnknownOrderResult(m, new Error((json && json.msg) || ('HTTP ' + (response ? response.status : '?') + '，响应无法确认')));
    }

    function handleBusinessOrderResult(m, json) {
      const code = String(json.code || '');
      const msg = String(json.msg || '');
      const text = code + ' ' + msg;
      const stockGone = code === 'MachineGpuNumUpdateFailed' || /空闲.{0,12}(不足|没有)|资源不足|库存不足|已被.{0,8}(租|占)|售罄|更换主机|该主机.*不足/.test(text);
      const transient = /系统繁忙|服务繁忙|请稍后|稍后再试|稍后重试|请求过于频繁|操作频繁|too many|temporarily/i.test(text);
      const st = readState();
      if (!st.running || st.phase !== 'ordering') return 'stop';
      st.pending = null;

      if (stockGone) {
        recentFailures.set(m.machine_id, { until: Date.now() + STOCK_FAILURE_COOLDOWN_MS });
        st.phase = 'monitoring';
        st.lastError = null;
        const reason = (msg || '空闲数量不足').replace(/[。.!！]+$/, '');
        addLog(st, 'warn', (m.machine_alias || m.machine_id) + ' 没抢到：' + reason + '。立即尝试下一台；若没有就继续监控。');
        writeState(st);
        render();
        return 'retry';
      }
      if (transient) {
        recentFailures.set(m.machine_id, { until: Date.now() + TRANSIENT_FAILURE_COOLDOWN_MS });
        st.phase = 'monitoring';
        st.lastError = null;
        addLog(st, 'warn', '创建请求暂时失败：' + (msg || code).replace(/[。.!！]+$/, '') + '。稍后继续检查。');
        writeState(st);
        render();
        return 'retry';
      }
      if (code === 'OrderUnpaidMoreThanThree') {
        fatalOrderError(m, '已有 3 个未支付订单，请先处理未支付订单，再重新开启。' + (msg ? '（' + msg + '）' : ''));
      } else if (code === 'TORecharge') {
        fatalOrderError(m, '余额不足，请先充值。' + (msg ? '（' + msg + '）' : ''));
      } else if (code === 'TORealName') {
        fatalOrderError(m, '需要先完成实名认证。' + (msg ? '（' + msg + '）' : ''));
      } else {
        fatalOrderError(m, '创建失败：' + (msg || code || '未知错误'));
      }
      return 'stop';
    }

    function fatalOrderError(m, message) {
      const st = readState();
      st.running = false;
      st.phase = 'error';
      st.pending = null;
      st.lastError = String(message || '创建失败');
      addLog(st, 'err', '已停止自动操作：' + st.lastError);
      writeState(st);
      render();
      releaseWakeLock();
    }

    function handleUnknownOrderResult(m, err) {
      const st = readState();
      st.running = false;
      st.phase = 'unknown';
      st.lastError = '向 ' + (m.machine_alias || m.machine_id) + ' 提交创建实例的请求结果不明：' + errorMessage(err)
        + '。请求可能已经到达 AutoDL。请立即到实例列表和费用订单核对是否已创建新实例；确认没有创建之前，不要重新开启自动抢机。';
      st.pending = null;
      addLog(st, 'err', st.lastError);
      writeState(st);
      render();
      releaseWakeLock();
      return 'stop';
    }

    function handleOrderSuccess(m, data) {
      let uuid = '';
      if (data && typeof data === 'object') uuid = data.uuid || data.instance_uuid || data.id || '';
      else if (data !== null && data !== undefined) uuid = String(data);
      const st = readState();
      st.running = false;
      st.phase = 'success';
      st.pending = null;
      st.lastError = null;
      st.success = {
        uuid: String(uuid || ''),
        machineId: m.machine_id,
        alias: m.machine_alias || m.machine_id,
        price: (Number(m.payg_price) || 0) / 1000,
        at: Date.now(),
        exists: false,
        timeout: false,
        checkedAt: null
      };
      addLog(st, 'success', '创建下单成功！新实例 ' + (st.success.uuid || '（接口未返回 UUID）') + '，主机 ' + st.success.alias + '，¥' + st.success.price.toFixed(2) + '/时。已停止自动下单。');
      writeState(st);
      render();
      releaseWakeLock();
      if (st.success.uuid) void watchCreatedInstance(st.success.uuid);
    }

    async function watchCreatedInstance(uuid) {
      const started = Date.now();
      while (Date.now() - started < EXIST_TIMEOUT_MS) {
        await sleep(1000);
        const before = readState();
        if (before.phase !== 'success' || !before.success || before.success.uuid !== uuid) return;
        let exists = false;
        try {
          const json = await api('GET', '/api/v1/instance/exist?instance_uuid=' + encodeURIComponent(uuid), { timeoutMs: 6000 });
          exists = isSuccess(json) && !!json.data;
        } catch (_) {
          // Existence polling is only confirmation; keep trying until timeout.
        }
        const st = readState();
        if (st.phase !== 'success' || !st.success || st.success.uuid !== uuid) return;
        st.success.checkedAt = Date.now();
        if (exists) {
          st.success.exists = true;
          st.success.timeout = false;
          addLog(st, 'success', '控制台已能查到新实例 ' + uuid + '。');
          writeState(st);
          render();
          return;
        }
        writeState(st);
      }
      const st = readState();
      if (st.phase === 'success' && st.success && st.success.uuid === uuid && !st.success.exists) {
        st.success.timeout = true;
        st.success.checkedAt = Date.now();
        addLog(st, 'warn', '下单已成功受理，但两分钟内控制台尚未出现实例；请打开实例列表和订单页核对。');
        writeState(st);
        render();
      }
    }

    function handlePollFailure(err) {
      const st = readState();
      if (!st.running || st.phase !== 'monitoring') return;
      const msg = errorMessage(err);
      if ((err && (err.status === 401 || err.status === 403)) || (err && err.code === 'RequestParameterIsWrong')) {
        st.running = false;
        st.phase = 'error';
        st.lastError = (err && (err.status === 401 || err.status === 403)) ? '登录已失效，请刷新页面并重新登录 AutoDL 后再开启。' : ('查询参数被服务器拒绝：' + msg);
        addLog(st, 'err', st.lastError);
        writeState(st);
        render();
        releaseWakeLock();
        return;
      }
      consecutivePollErrors += 1;
      st.stats.pollError = msg;
      if (Date.now() - lastPollErrorLogAt > 15000) {
        addLog(st, 'warn', '查询空闲主机失败：' + msg + '（将自动重试）');
        lastPollErrorLogAt = Date.now();
      }
      writeState(st);
      render();
    }

    function api(method, requestPath, options) {
      const opts = options || {};
      return apiRequest(method, requestPath, opts);
    }

    async function apiRequest(method, requestPath, opts) {
      const headers = {};
      if (opts.needAuth !== false) Object.assign(headers, authHeaders());
      headers['content-type'] = 'application/json;charset=UTF-8';
      const init = {
        method,
        headers,
        credentials: 'include',
        cache: 'no-store'
      };
      if (opts.body !== undefined) init.body = JSON.stringify(opts.body);
      let res;
      try {
        res = await fetchWithTimeout(requestPath, init, opts.timeoutMs || 10000);
      } catch (err) {
        throw err;
      }
      let text = '';
      try { text = await res.text(); } catch (_) {}
      let json = null;
      if (text) {
        try { json = JSON.parse(text); } catch (_) {}
      }
      if (!res.ok) {
        const e = new Error((json && json.msg) || ('HTTP ' + res.status));
        e.status = res.status;
        e.payload = json;
        if (json && json.code) e.code = json.code;
        throw e;
      }
      if (!json || typeof json !== 'object') {
        throw new Error('服务器返回了无法解析的内容（HTTP ' + res.status + '）');
      }
      return json;
    }

    function authHeaders() {
      const token = localStorage.getItem('token');
      if (!token) {
        const e = new Error('未登录 AutoDL 或登录状态已失效');
        e.status = 401;
        throw e;
      }
      const h = { authorization: token };
      try {
        const v = JSON.parse(localStorage.getItem('app_version') || 'null');
        if (v && v.version) h.appversion = v.version;
      } catch (_) {}
      return h;
    }

    async function fetchWithTimeout(url, init, timeoutMs) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        return await fetch(url, Object.assign({}, init, { signal: controller.signal }));
      } catch (err) {
        if (err && err.name === 'AbortError') {
          const e = new Error('请求超时（' + timeoutMs + ' ms）');
          e.name = 'TimeoutError';
          throw e;
        }
        throw err;
      } finally {
        clearTimeout(timer);
      }
    }

    async function requestWakeLock() {
      if (!navigator.wakeLock || typeof navigator.wakeLock.request !== 'function') return;
      if (document.visibilityState !== 'visible') return;
      if (wakeLock) return;
      const st = readState();
      if (!st.running) return;
      try {
        const sentinel = await navigator.wakeLock.request('screen');
        wakeLock = sentinel;
        sentinel.addEventListener('release', () => {
          if (wakeLock === sentinel) wakeLock = null;
        });
      } catch (_) {
        // Screen Wake Lock is best effort and may be refused by the browser.
      }
    }

    function releaseWakeLock() {
      try { if (wakeLock) void wakeLock.release(); } catch (_) {}
      wakeLock = null;
    }

    function isSuccess(json) {
      return !!json && json.code === 'Success';
    }

    function errorMessage(err) {
      if (!err) return '未知错误';
      if (err.name === 'TimeoutError') return err.message || '请求超时';
      if (err.name === 'TypeError' && /fetch|network/i.test(String(err.message || ''))) return '网络连接失败';
      return String(err.message || err);
    }

    function shortId(id) {
      if (!id) return '—';
      return id.length > 14 ? id.slice(0, 6) + '…' + id.slice(-6) : id;
    }

    function fmtClock(t) {
      try { return new Date(t).toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' }); }
      catch (_) { return '--:--:--'; }
    }

    function fmtDuration(ms) {
      const total = Math.max(0, Math.floor(ms / 1000));
      const h = Math.floor(total / 3600);
      const m = Math.floor((total % 3600) / 60);
      const s = total % 60;
      return (h ? String(h).padStart(2, '0') + ':' : '') + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
    }

    function sleep(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
  }

  function safeBool(value) {
    if (value === undefined || value === null) return false;
    const s = String(value).trim().toLowerCase();
    return !(s === '' || s === '0' || s === 'false' || s === 'null' || s === 'undefined');
  }

  function showResumeBadgeOutsideCreatePage() {
    let best = null;
    try {
      for (let i = 0; i < localStorage.length; i += 1) {
        const k = localStorage.key(i);
        if (!k || !k.startsWith(KEY_PREFIX)) continue;
        let st;
        try { st = JSON.parse(localStorage.getItem(k) || 'null'); } catch (_) { continue; }
        if (!st || !st.running) continue;
        if (!best || Number(st.updatedAt || 0) > Number(best.updatedAt || 0)) best = st;
      }
    } catch (_) {}
    if (!best || !best.pageUrl) return;

    const host = document.createElement('div');
    host.id = 'autodl-cpu-sniper-resume-badge';
    host.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:2147483646;font-family:Microsoft YaHei,sans-serif;';
    const link = document.createElement('a');
    link.href = best.pageUrl;
    link.textContent = '⏸ CPU 盯机已暂停：当前不在创建实例页，点此回到盯机页继续';
    link.style.cssText = 'display:block;max-width:360px;padding:10px 13px;border-radius:10px;background:#7c2d12;color:#fff;font-size:12px;line-height:1.5;text-decoration:none;box-shadow:0 8px 24px rgba(15,23,42,.28);';
    host.appendChild(link);
    document.documentElement.appendChild(host);
  }
})();
