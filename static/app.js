// TinyLLM UI: vanilla JS, charts drawn by hand on <canvas>. No libraries, no network calls
// except to this server.
const $ = (id) => document.getElementById(id);
const COLORS = { blue: "#7c9cff", green: "#3ddc97", orange: "#ffb454", pink: "#ff6b9a",
                 grid: "#243049", text: "#8b97ad" };

// ---------------------------------------------------------------- navigation
let currentPage = "playground";
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === b.dataset.page));
  currentPage = b.dataset.page;
  if (currentPage === "metrics") pollMetrics();
  if (currentPage === "how") drawAttentionMask();
}));

// ---------------------------------------------------------------- canvas helpers
function setupCanvas(canvas) {
  // Match the canvas pixel buffer to its CSS size (sharp on HiDPI screens).
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.height / (canvas._dpr || 1);
  canvas._dpr = dpr;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return { ctx, w, h };
}

function lineChart(canvas, series, { yLabel = "" } = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 44, r: 12, t: 22, b: 22 };
  const n = Math.max(2, ...series.map((s) => s.values.length));
  const maxY = Math.max(1, ...series.flatMap((s) => s.values)) * 1.15;
  const x = (i) => pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
  const y = (v) => h - pad.b - (v / maxY) * (h - pad.t - pad.b);
  ctx.font = "11px system-ui"; ctx.fillStyle = COLORS.text; ctx.strokeStyle = COLORS.grid;
  for (let k = 0; k <= 4; k++) {                       // horizontal grid + y labels
    const v = (maxY * k) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y(v)); ctx.lineTo(w - pad.r, y(v)); ctx.stroke();
    ctx.fillText(v >= 10 ? v.toFixed(0) : v.toFixed(1), 6, y(v) + 4);
  }
  ctx.fillText(yLabel + "  (last " + n + " samples)", pad.l, 12);
  series.forEach((s, si) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
    s.values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = s.color; ctx.fillText("● " + s.label, w - pad.r - 110, 12 + si * 14);
  });
}

function barChart(canvas, bars) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 16, r: 16, t: 26, b: 40 };
  const maxV = Math.max(1, ...bars.map((b) => b.value)) * 1.15;
  const slot = (w - pad.l - pad.r) / bars.length;
  ctx.font = "12px system-ui"; ctx.textAlign = "center";
  bars.forEach((b, i) => {
    const bh = (b.value / maxV) * (h - pad.t - pad.b);
    const bx = pad.l + i * slot + slot * 0.2, by = h - pad.b - bh;
    ctx.fillStyle = b.color; ctx.fillRect(bx, by, slot * 0.6, bh);
    ctx.fillStyle = "#e6ebf5"; ctx.fillText(b.value.toFixed(1), bx + slot * 0.3, by - 6);
    ctx.fillStyle = COLORS.text; ctx.fillText(b.label, bx + slot * 0.3, h - pad.b + 18);
  });
  ctx.textAlign = "left";
}

// ---------------------------------------------------------------- playground
let controller = null;
$("temperature").oninput = (e) => ($("temp_v").textContent = e.target.value);
$("top_p").oninput = (e) => ($("top_p_v").textContent = e.target.value);

function requestBody() {
  const stop = $("stop").value.replace(/\\n/g, "\n");
  const body = {
    prompt: $("prompt").value, max_tokens: +$("max_tokens").value,
    temperature: +$("temperature").value, top_k: +$("top_k").value, top_p: +$("top_p").value,
    stream: $("stream").checked,
  };
  if (stop) body.stop = [stop];
  if ($("seed").value !== "") body.seed = +$("seed").value;
  return body;
}

function addText(text, cls) {
  const span = document.createElement("span");
  span.className = cls; span.textContent = text;
  $("output").appendChild(span);
  $("output").scrollTop = $("output").scrollHeight;
}

function showStats(s) {
  $("gen_stats").innerHTML = Object.entries(s).map(([k, v]) => `${k} <b>${v}</b>`).join("");
}

async function generate() {
  const body = requestBody();
  $("output").innerHTML = ""; addText(body.prompt, "p");
  $("go").disabled = true; $("abort").disabled = false;
  controller = new AbortController();
  const t0 = performance.now();
  let first = null, chunks = 0, last = null;
  try {
    const resp = await fetch("/v1/completions", { method: "POST", signal: controller.signal,
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!resp.ok) throw new Error(await resp.text());
    if (!body.stream) {
      last = await resp.json();
      first = performance.now();
      addText(last.choices[0].text, "t");
    } else {
      // Server-Sent Events over fetch: read the body stream, split on blank lines.
      const reader = resp.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 2);
          if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
          const ev = JSON.parse(line.slice(6));
          const text = ev.choices[0].text;
          if (text) { if (first === null) first = performance.now(); addText(text, "t"); chunks++; }
          last = ev;
          const secs = (performance.now() - (first || t0)) / 1000;
          showStats({ "TTFT (client)": first ? ((first - t0).toFixed(0) + " ms") : "-",
                      chunks, "tok/s": secs > 0 ? (chunks / secs).toFixed(1) : "-" });
        }
      }
    }
    const total = (performance.now() - t0) / 1000;
    const toks = last.usage ? last.usage.completion_tokens : chunks;
    showStats({ "TTFT (server)": (last.timing?.ttft_ms ?? "-") + " ms",
                "TTFT (client)": ((first ?? performance.now()) - t0).toFixed(0) + " ms",
                tokens: toks, "tok/s": (toks / total).toFixed(1),
                finish: last.choices[0].finish_reason });
  } catch (e) {
    if (e.name !== "AbortError") addText("\n[error] " + e.message, "p");
  } finally {
    $("go").disabled = false; $("abort").disabled = true;
  }
}
$("go").onclick = generate;
$("abort").onclick = () => controller && controller.abort();

// ---------------------------------------------------------------- live metrics
let polling = false;
function tile(label, value, sub = "") {
  return `<div class="tile"><div class="label">${label}</div><div class="value">${value ?? "-"}</div>` +
         `<div class="sub">${sub}</div></div>`;
}
async function pollMetrics() {
  if (polling) return;
  polling = true;
  while (currentPage === "metrics") {
    try {
      const m = await (await fetch("/metrics")).json();
      $("tiles").innerHTML = [
        tile("tokens / sec (10s)", m.tokens_per_sec_10s),
        tile("queue depth", m.queue_depth, `batch ${m.batch_size} / ${m.max_batch_size}`),
        tile("KV cache", m.kv_cache_reserved_mb + " MB", `used ${m.kv_cache_used_mb} MB`),
        tile("TTFT p50", m.ttft_ms.p50 && m.ttft_ms.p50 + " ms", `p95 ${m.ttft_ms.p95 ?? "-"} ms`),
        tile("inter-token p50", m.inter_token_latency_ms.p50 && m.inter_token_latency_ms.p50 + " ms",
             `p95 ${m.inter_token_latency_ms.p95 ?? "-"} ms`),
        tile("latency p50", m.e2e_latency_ms.p50 && (m.e2e_latency_ms.p50 / 1000).toFixed(2) + " s",
             `p95 ${m.e2e_latency_ms.p95 ? (m.e2e_latency_ms.p95 / 1000).toFixed(2) : "-"} s`),
        tile("prefill avg", m.prefill_ms_avg && m.prefill_ms_avg + " ms", "per request"),
        tile("decode step avg", m.decode_step_ms_avg && m.decode_step_ms_avg + " ms", "per batched step"),
        tile("requests done", m.requests_finished, `${m.tokens_generated_total} tokens total`),
      ].join("");
      const s = m.series;
      lineChart($("c_tps"), [{ label: "tokens/s", color: COLORS.green, values: s.map((p) => p.tokens_per_sec) }]);
      lineChart($("c_batch"), [
        { label: "batch size", color: COLORS.blue, values: s.map((p) => p.batch_size) },
        { label: "queue depth", color: COLORS.orange, values: s.map((p) => p.queue_depth) }]);
      lineChart($("c_kv"), [{ label: "KV MB", color: COLORS.pink, values: s.map((p) => p.kv_cache_mb) }]);
      const md = m.model, tr = md.train || {};
      $("model_info").innerHTML = [
        ["parameters", (md.params / 1e6).toFixed(2) + "M"],
        ["layers / heads / dim", `${md.n_layer} / ${md.n_head} / ${md.n_embd}`],
        ["context / vocab", `${md.block_size} / ${md.vocab_size} chars`],
        ["KV bytes per token", m.kv_bytes_per_token],
        ["train / val loss", `${tr.final_train_loss ?? "-"} / ${tr.final_val_loss ?? "-"}`],
        ["training", `${tr.steps ?? "-"} steps, ${tr.seconds ?? "-"} s on CPU`],
      ].map(([k, v]) => `<div><span>${k}</span>${v}</div>`).join("");
    } catch (e) { /* server restarting: try again next tick */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
  polling = false;
}
$("burst").onclick = () => {
  const prompts = ["Once upon a time", "The fox", "In the morning", "The little robot"];
  for (let i = 0; i < 16; i++) {
    fetch("/v1/completions", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: prompts[i % 4], max_tokens: 40 + 10 * (i % 6) }) });
  }
};

// ---------------------------------------------------------------- benchmarks
const benchHistory = [];
document.querySelectorAll("[data-bench]").forEach((b) => b.addEventListener("click", async () => {
  const body = { kind: b.dataset.bench, num_requests: +$("b_n").value,
                 max_new_tokens: +$("b_tok").value, batch_size: +$("b_bs").value };
  $("b_status").textContent = "running...";
  document.querySelectorAll("[data-bench]").forEach((x) => (x.disabled = true));
  try {
    const resp = await fetch("/benchmark", { method: "POST", headers: { "Content-Type": "application/json" },
                                           body: JSON.stringify(body) });
    const r = await resp.json();
    if (!resp.ok) throw new Error(r.detail || resp.statusText);
    const label = (run) => body.kind === "kv_cache" ? (run.use_kv_cache ? "cache ON" : "cache OFF")
                                                     : `batch ${run.batch_size}`;
    barChart($("c_bench"), r.runs.map((run, i) => ({ label: label(run), value: run.tokens_per_sec,
                                                     color: i ? COLORS.green : COLORS.orange })));
    benchHistory.unshift(...r.runs.map((run) => ({ ...run, label: label(run) })).reverse());
    $("b_table").innerHTML = `<div class="big">${r.speedup}x</div><p class="hint">speedup of the last run</p>` +
      "<table><tr><th>config</th><th>tok/s</th><th>wall s</th><th>p50 ms</th><th>p95 ms</th><th>TTFT p50</th></tr>" +
      benchHistory.slice(0, 10).map((x) => `<tr><td>${x.label}</td><td>${x.tokens_per_sec}</td><td>${x.wall_s}</td>` +
        `<td>${x.latency_p50_ms}</td><td>${x.latency_p95_ms}</td><td>${x.ttft_p50_ms}</td></tr>`).join("") + "</table>";
    $("b_status").textContent = "";
  } catch (e) {
    $("b_status").textContent = "error: " + e.message;
  } finally {
    document.querySelectorAll("[data-bench]").forEach((x) => (x.disabled = false));
  }
}));

// ---------------------------------------------------------------- how it works
function drawAttentionMask() {
  const { ctx, w, h } = setupCanvas($("c_attn"));
  const tokens = "Once upon".split("");
  const n = tokens.length, cell = Math.min((h - 30) / n, (w - 40) / n);
  ctx.font = "12px ui-monospace, monospace"; ctx.textAlign = "center";
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = COLORS.text;
    ctx.fillText(tokens[i] === " " ? "␣" : tokens[i], 30 + i * cell + cell / 2, 14);
    ctx.fillText(tokens[i] === " " ? "␣" : tokens[i], 14, 20 + i * cell + cell / 2 + 4);
    for (let j = 0; j < n; j++) {
      // Allowed cells get a made-up but plausible weight (recent tokens matter more).
      const allowed = j <= i;
      ctx.fillStyle = allowed ? `rgba(124,156,255,${0.25 + 0.75 * Math.pow((j + 1) / (i + 1), 2)})` : "#1f2738";
      ctx.fillRect(30 + j * cell + 1, 20 + i * cell + 1, cell - 2, cell - 2);
    }
  }
  ctx.textAlign = "left";
}
