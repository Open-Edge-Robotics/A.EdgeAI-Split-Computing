// Operation screen: polls the edge API (on this server) once a second and sends the operator's settings.
"use strict";
const MODEL_NAMES = { resnet50: "ResNet-50 (이미지 분류)", smolvla: "SmolVLA (로봇 액션 생성)" };
const $ = (id) => document.getElementById(id);
let S = null, editing = false, lastOk = 0;

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const optName = (id) => (S && S.options[id] ? S.options[id].name : `선택지 ${id}`);
function source(src) {
  if (!src) return "";
  if (src.startsWith("ppo:")) { const m = src.match(/seed(\d+)/); return `${src.includes("_split_") ? "분할 전용 PPO" : "PPO 정책"}${m ? ` (시드 ${m[1]})` : ""}`; }
  return { initial: "시작값", fixed: "고정 선택", http: "API 고정 선택", "model switch": "모델 전환" }[src] || `고정 (${src})`;
}
function setState(el, level, text) { el.className = `status-${level}`; el.textContent = text; }
function deadline() { return S ? 1000 / S.request_hz : null; }

// ---- settings --------------------------------------------------------------------------------------
function renderSettings() {
  $("apply-mode").disabled = S.switching;
  const box = $("models");
  if (box.dataset.models !== S.models.join(",")) {
    box.dataset.models = S.models.join(",");
    box.innerHTML = S.models.map((m) => `<label class="row"><input type="radio" name="model" value="${m}"> ${MODEL_NAMES[m] || m}</label>`).join("");
    box.querySelectorAll("input").forEach((i) => i.addEventListener("change", () => switchModel(i.value)));
  }
  box.querySelectorAll("input").forEach((i) => { i.checked = i.value === S.model; i.disabled = S.switching; });
  const sel = $("fixed-option");
  const key = S.model + S.options.length;
  if (sel.dataset.key !== key) {
    sel.dataset.key = key;
    sel.innerHTML = S.options.map((o) => `<option value="${o.id}">${o.id} ${o.name} · ${fmt(o.uplink_mb, 3)} MB</option>`).join("");
    editing = false;
  }
  $("split-row").hidden = !S.split_only_available;
  if (!editing) {
    $("split-only").checked = Boolean(S.control.split_only);
    document.querySelectorAll("input[name=mode]").forEach((i) => { i.checked = i.value === S.control.mode; });
    if (S.control.mode === "ppo") {
      const bw = $("bandwidth"), value = String(S.control.bandwidth_mbps ?? "");
      if (![...bw.options].some(o => o.value === value)) bw.add(new Option(value + " Mbps", value));
      bw.value = value;
    }
    if (S.control.mode === "fixed") sel.value = String(S.control.option);
  }
}
async function switchModel(m) {
  $("model-note").textContent = `${MODEL_NAMES[m] || m}(으)로 전환 중. 로봇이 다시 접속합니다`;
  try { await api("api/v1/model", { model: m }); $("model-note").textContent = ""; }
  catch (e) { $("model-note").textContent = `전환 실패: ${e.message}`; }
  poll();
}
["bandwidth", "split-only", "fixed-option"].forEach((id) => $(id).addEventListener("change", () => { editing = true; }));
document.querySelectorAll("input[name=mode]").forEach((i) => i.addEventListener("change", () => { editing = true; }));
$("apply-mode").addEventListener("click", async () => {
  const mode = document.querySelector("input[name=mode]:checked")?.value;
  const body = mode === "ppo"
    ? { mode, bandwidth_mbps: Number($("bandwidth").value) || null, split_only: S.split_only_available && $("split-only").checked }
    : { mode: "fixed", option: Number($("fixed-option").value) };
  try { await api("api/v1/control", body); $("mode-note").textContent = ""; editing = false; }
  catch (e) { $("mode-note").textContent = `적용 실패: ${e.message}`; }
  poll();
});
// ---- status ----------------------------------------------------------------------------------------
function renderStatus(windows) {
  const d = S.decision, w = S.window || {};
  $("decision").textContent = optName(d.option);
  $("decision-meta").textContent = `결정 ${d.epoch}번 · ${source(d.source)}`;
  const real = S.robots.filter((r) => !r.virtual).length;
  $("m-robots").innerHTML = `${S.robots.length}<span class="unit">대</span> <span class="src">실제 ${real} · 가상 ${S.robots.length - real}</span>`;
  const lim = deadline();
  const lat = w.latency_ms;
  const warn = lat !== null && lat !== undefined && lim && lat > lim;
  $("m-latency").innerHTML = `${fmt(lat)}<span class="unit"> ms</span>`;
  $("latency-warning").hidden = !warn;
  $("latency-warning").textContent = `평균 지연이 모델의 기준 주기 ${fmt(lim, 0)} ms를 초과했습니다.`;
  $("m-uplink").innerHTML = `${fmt(w.uplink_mbps)}<span class="unit"> Mbps</span>`;
  const bw = S.bandwidth || {};
  const src = { traffic: "트래픽", probe: "프로브", none: "없음" }[bw.source] || bw.source;
  $("m-bw").innerHTML = `${fmt(bw.mbps, 0)}<span class="unit"> Mbps</span> <span class="src">${src}</span>`;
  $("m-queue").innerHTML = `${fmt(w.wait_ms)}<span class="unit"> ms</span> <span class="src">큐 ${S.queue_len}건</span>`;
  $("m-gpu").innerHTML = `${fmt(w.gpu_ms)}<span class="unit"> ms</span>`;
  $("robots").innerHTML = S.robots.length ? S.robots.map((r) => `<tr><td>${r.robot}</td><td>${r.virtual ? "가상" : "실제"}</td>
    <td>${r.option === null ? "–" : `${r.option} ${optName(r.option)}`}</td><td class="num">${fmt(r.latency_ms)}</td>
    <td class="num">${fmt(r.uplink_mbps)}</td><td class="num">${r.frames}</td><td class="num">${r.drops}</td></tr>`).join("") : `<tr><td class="empty" colspan="7">접속한 로봇 없음</td></tr>`;
  const ws = windows.filter((x) => x.model === S.model);
  chart($("chart-latency"), ws, [{ key: "latency_ms", cls: "main", label: "평균 지연" }], lim ? { y: lim, label: `요청 주기 ${fmt(lim, 0)} ms` } : null);
  chart($("chart-uplink"), ws, [{ key: "uplink_mbps", cls: "main", label: "상향 전송" }, { key: "bandwidth_mbps", cls: "other", label: "측정 대역폭" }]);
}

function chart(svg, ws, series, ref) {
  const W = svg.clientWidth || 600, H = 150, L = 44, R = 84, T = 8, B = 22;
  const now = Date.now() / 1000, span = 120;
  const pts = ws.filter((w) => now - w.t <= span);
  let ymax = 1;
  for (const s of series) for (const w of pts) if (w[s.key] != null) ymax = Math.max(ymax, w[s.key]);
  if (ref) ymax = Math.max(ymax, ref.y * 1.15);
  const step = niceStep(ymax / 3);
  ymax = Math.ceil(ymax / step) * step;
  const x = (t) => L + (W - L - R) * (1 - (now - t) / span), y = (v) => T + (H - T - B) * (1 - v / ymax);
  let out = "";
  for (let v = 0; v <= ymax + 1e-9; v += step) out += `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`;
  for (let i = 1; i < pts.length; i++) if (pts[i].decision !== pts[i - 1].decision) out += `<line class="switch" x1="${x(pts[i].t)}" x2="${x(pts[i].t)}" y1="${T}" y2="${H - B}"/>`;
  const labels = [];
  if (ref) {
    labels.push({ y: y(ref.y), label: ref.label, cls: "" });
    out += `<line class="ref" x1="${L}" x2="${W - R}" y1="${y(ref.y)}" y2="${y(ref.y)}"/>`;
  }
  for (const s of series) {
    const p = pts.filter((w) => w[s.key] != null);
    if (!p.length) continue;
    out += `<polyline class="${s.cls}" points="${p.map((w) => `${x(w.t).toFixed(1)},${y(w[s.key]).toFixed(1)}`).join(" ")}"/>`;
    const last = p[p.length - 1];
    labels.push({ y: y(last[s.key]), label: s.label, cls: s.cls === "main" ? "lbl-main" : "" });
  }
  labels.sort((a, b) => a.y - b.y);
  if (labels.length === 2 && labels[1].y - labels[0].y < 16) {
    labels[0].y = Math.min(labels[0].y, H - B - 16);
    labels[1].y = labels[0].y + 16;
  }
  for (const label of labels) {
    out += `<text class="${label.cls}" x="${W - R + 6}" y="${label.y + 4}">${label.label}</text>`;
  }
  out += `<polyline class="axis" points="${L},${T} ${L},${H - B} ${W - R},${H - B}"/>`;
  for (const s of [120, 90, 60, 30, 0]) out += `<text x="${x(now - s)}" y="${H - 6}" text-anchor="middle">${s ? `-${s} s` : "지금"}</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = out;
}
function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw || 1)), f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

function renderHistory(hist) {
  $("history").innerHTML = hist.slice().reverse().map((d) => {
    const inp = d.inputs ? `로봇 ${d.inputs.robots}대 · 대역폭 ${fmt(d.inputs.bandwidth_mbps, 0)} Mbps · 지연 ${fmt(d.inputs.latency_ms)} ms` : "";
    const name = `${d.option} ${d.model === S.model ? optName(d.option) : ""}`;
    const change = d.source === "model switch" ? `${MODEL_NAMES[d.model] || d.model} 시작 · ${name}`
      : d.prev === undefined || d.prev === null ? `시작 · ${name}` : `${d.prev} → ${name}`;
    return `<li>${change}<div class="src">${source(d.source)}</div>${inp ? `<div class="in">${inp}</div>` : ""}</li>`;
  }).join("");
}

// ---- loop ------------------------------------------------------------------------------------------
async function poll() {
  try {
    S = await api("api/v1/status");
    const n = S.request_hz >= 4 ? 500 : Math.ceil(125 * S.request_hz);
    const [windows, hist] = await Promise.all([api(`api/v1/windows?n=${n}`), api("api/v1/history?n=30")]);
    lastOk = Date.now();
    if (S.switching) setState($("edge-state"), "warning", "경고 · 모델 전환 중");
    else setState($("edge-state"), "normal", "정상 · 엣지 연결됨");
    $("run").textContent = MODEL_NAMES[S.model] || S.model;
    renderSettings();
    renderStatus(windows);
    renderHistory(hist);
  } catch (e) {
    if (Date.now() - lastOk > 3000) {
      setState($("edge-state"), "error", "오류 · 엣지 응답 없음");
      $("apply-mode").disabled = true;
    }
  }
}
poll();
setInterval(poll, 1000);
