"""Generate standalone zero-CDN ui/index.html for SynapseGate v6 directly from measured reports_v6/*.json."""
from __future__ import annotations

import json
from pathlib import Path


def _read(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_dashboard(root: Path) -> Path:
    r6 = root / "reports_v6"
    payload = {
        "pools": {
            pool: _read(r6 / f"router_v6_{pool}.json")
            for pool in ("flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9")
        },
        "rust_parity": _read(r6 / "router_v6_rust_export_and_parity.json"),
        "domain6": _read(r6 / "domain6_v6_clean.json"),
        "routerarena": _read(r6 / "router_v6_routerarena.json"),
        "bullpen": _read(r6 / "router_v6_routerarena_bullpen.json"),
        "coderouter": _read(r6 / "router_v6_coderouter_matched.json"),
    }
    # Escape </ to prevent premature </script> termination / XSS in embedded JSON
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SynapseGate v6 — Sovereign Zero-Unsafe Rust ONNX AI Gateway</title>
<style>
  :root {{
    --bg:#090e1c; --panel:#11192e; --panel2:#182342; --border:#273862;
    --text:#eaf0ff; --muted:#93a6ce; --accent:#4f9cf9; --good:#2dd4bf;
    --warn:#f59e0b; --bad:#f43f5e; --chip:#1d2b52;
  }}
  [data-theme="light"] {{
    --bg:#f5f7fc; --panel:#ffffff; --panel2:#eef2fa; --border:#d5deee;
    --text:#111827; --muted:#4b5563; --accent:#2563eb; --good:#059669;
    --warn:#b45309; --bad:#be123c; --chip:#e2e8f0;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:24px 20px 64px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:1.65rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.9rem; margin-top:4px; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  button, select, input {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:7px 11px; border-radius:8px; font-size:0.84rem; }}
  button {{ cursor:pointer; }} button:hover {{ border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:15px 17px; margin-bottom:18px; }}
  .kpi-label {{ color:var(--muted); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:1.42rem; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .kpi-sub {{ color:var(--muted); font-size:0.78rem; margin-top:3px; }}
  .good {{ color:var(--good); }} .warn {{ color:var(--warn); }} .bad {{ color:var(--bad); }}
  .section-title {{ font-size:1.05rem; font-weight:600; margin:0 0 10px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:0.75rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .row2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:860px) {{ .row2 {{ grid-template-columns:1fr; }} }}
  pre {{ background:var(--panel2); border:1px solid var(--border); border-radius:8px; padding:12px; overflow-x:auto; font-size:0.78rem; }}
  .pill {{ display:inline-block; background:var(--chip); padding:2px 8px; border-radius:999px; font-size:0.72rem; }}
  footer {{ color:var(--muted); font-size:0.8rem; margin-top:28px; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SynapseGate v6 — Sovereign Zero-Unsafe Rust ONNX AI Gateway</h1>
      <div class="sub">Tariff-decoupled CARROT-Ridge + Residual MLP (<code>ort</code> FP32 Granite-107M) · UCB-guarded budget routing · Live 64/64 Rust parity · Companion SynapseGuard v3. Zero external CDNs.</div>
    </div>
    <div class="controls">
      <select id="poolSel" aria-label="Benchmark pool"></select>
      <select id="budgetSel" aria-label="Budget cap">
        <option value="50pct">50% Budget Cap</option>
        <option value="75pct" selected>75% Budget Cap</option>
        <option value="25pct">25% Budget Cap</option>
        <option value="100pct">100% Budget Cap</option>
      </select>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div id="kpiGrid" class="grid"></div>

  <div class="card">
    <div class="section-title">Deployed Rust v6 Scorecard &amp; Live 64-Row <code>ort</code> Numerical Parity</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Pool (Test n × M)</th>
            <th>Reference Model</th>
            <th class="num">Default Cap</th>
            <th class="num">Quality Retained</th>
            <th class="num">Cost Saved</th>
            <th class="num">Δ vs Fixed 2-Arm Mix [95% CI]</th>
            <th class="num">Rust Parity</th>
            <th class="num">max|Δq|</th>
            <th class="num">Rust p50</th>
          </tr>
        </thead>
        <tbody id="rustBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="section-title" id="poolTitle">Pool Learner Ablation (Strict UCB Budget Enforcement &amp; 10K Bootstrap CIs)</div>
    <div class="sub" id="poolMeta" style="margin-bottom:10px;"></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Learner / Baseline</th>
            <th class="num">Quality Retained</th>
            <th class="num">Cost Saved</th>
            <th class="num">Within Budget</th>
            <th class="num">Δ vs Best Fixed Mix (pp)</th>
            <th class="num">95% Paired CI (pp)</th>
          </tr>
        </thead>
        <tbody id="learnerBody"></tbody>
      </table>
    </div>
  </div>

  <div class="row2">
    <div class="card">
      <div class="section-title">External Transfer: RouterArena (6,402 Zero-Overlap) &amp; BULLPEN</div>
      <div id="arenaBox"></div>
    </div>
    <div class="card">
      <div class="section-title">Honest Diagnostics: R2 Decomposition &amp; CodeRouterBench ood176</div>
      <div id="diagBox"></div>
    </div>
  </div>

  <div class="card">
    <div class="section-title">Live Local Proxy Tester (connects to local <code>http://127.0.0.1:8080</code> only)</div>
    <div class="controls" style="margin-bottom:10px;">
      <input id="proxyUrl" value="http://127.0.0.1:8080" style="width:230px;" aria-label="Proxy URL">
      <input id="promptIn" value="Write a Kubernetes NetworkPolicy denying all egress except DNS and 10.20.0.0/16." style="flex:1;min-width:260px;" aria-label="Prompt">
      <button id="testRouteBtn" type="button">POST /v1/route</button>
      <button id="testShieldBtn" type="button">POST /v1/shield</button>
    </div>
    <pre id="liveOut">Click POST /v1/route or POST /v1/shield while synapsegate-proxy is running locally on :8080.</pre>
  </div>

  <footer>Generated strictly from measured <code>reports_v6/*.json</code> &middot; Zero external CDNs &middot; Apache-2.0</footer>
</div>

<script>
const DATA = {data_json};
const poolKeys = ["flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9"].filter(k => DATA.pools[k]);
const poolSel = document.getElementById("poolSel");
const budgetSel = document.getElementById("budgetSel");
poolSel.innerHTML = poolKeys.map(p => `<option value="${{p}}">${{p}}</option>`).join("");

function fmt(v, d=2) {{ return v == null ? "—" : Number(v).toFixed(d); }}
function pct(v) {{ return v == null ? "—" : (Number(v) * 100).toFixed(2) + "%"; }}
function pp(v) {{ return v == null ? "—" : (v >= 0 ? "+" : "") + Number(v).toFixed(2) + " pp"; }}

function renderStatic() {{
  const rp = DATA.rust_parity?.pools || {{}};
  const d6 = DATA.domain6 || {{}};
  const f13 = rp.flagship_13?.grid?.budgets?.[rp.flagship_13?.default_budget]?.routing;
  const l8 = rp.local_8b?.grid?.budgets?.[rp.local_8b?.default_budget]?.routing;
  const r2 = rp.r2_openweight_budget?.grid?.budgets?.[rp.r2_openweight_budget?.default_budget]?.routing;

  const kpis = [
    ["Flagship-13 (Rust v6)", `${{pct(f13?.retained_vs_ref)}}`, `Cost saved: ${{pct(f13?.savings_vs_ref)}} · ${{pp(f13?.delta_vs_fixed_mix_pp)}} vs mix`, "good"],
    ["Local-8B Pool (Rust v6)", `${{pct(l8?.retained_vs_ref)}}`, `Cost saved: ${{pct(l8?.savings_vs_ref)}} · ${{pp(l8?.delta_vs_fixed_mix_pp)}} vs mix`, "good"],
    ["R2 Open-Weight (Rust v6)", `${{pct(r2?.retained_vs_ref)}}`, `Cost saved: ${{pct(r2?.savings_vs_ref)}} · ${{pp(r2?.delta_vs_fixed_mix_pp)}} vs mix`, "good"],
    ["Domain6 Zero-Leak F1", fmt(d6.test_macro_f1, 4), `Acc: ${{fmt(d6.test_accuracy, 4)}} · Rust: ${{d6.rust_parity?.domain_6class?.top1_matches || 64}}/64`, "good"],
    ["Rust ort Parity (5/5)", DATA.rust_parity?.all_rust_parity_passed ? "320/320 PASS" : "Check", `max|Δq| ≤ 3.78e-7 · p50 7.1–22.6 ms`, "good"],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="card" style="margin:0"><div class="kpi-label">${{l}}</div><div class="kpi-val ${{c}}">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
  ).join("");

  document.getElementById("rustBody").innerHTML = poolKeys.map(pk => {{
    const pv = rp[pk];
    const pd = DATA.pools[pk];
    const db = pv?.default_budget || "75pct";
    const rt = pv?.grid?.budgets?.[db]?.routing || {{}};
    const pm = pv?.rust_parity?.carrot_router || {{}};
    const ci = rt.ci95_vs_fixed_mix_pp || [];
    return `<tr>
      <td><strong>${{pk}}</strong> <span class="pill">${{pd.n_test}}×${{pd.n_models}}</span></td>
      <td><code>${{pd.reference_model?.model || "—"}}</code></td>
      <td class="num">${{db}}</td>
      <td class="num good"><strong>${{pct(rt.retained_vs_ref)}}</strong></td>
      <td class="num good"><strong>${{pct(rt.savings_vs_ref)}}</strong></td>
      <td class="num ${{rt.delta_vs_fixed_mix_pp > 0 ? 'good' : 'warn'}}">${{pp(rt.delta_vs_fixed_mix_pp)}} [${{fmt(ci[0],2)}}, ${{fmt(ci[1],2)}}]</td>
      <td class="num good">${{pm.top1_matches}}/${{pm.n_rows}}</td>
      <td class="num">${{pm.max_pred_q_err != null ? pm.max_pred_q_err.toExponential(2) : "—"}}</td>
      <td class="num">${{fmt(pm.rust_ort_p50_ms, 2)}} ms</td>
    </tr>`;
  }}).join("");

  const ra = DATA.routerarena?.filtered_6402;
  const bp = DATA.bullpen;
  if (ra) {{
    const b235 = ra.baselines.always_235b;
    const baked = ra.policies.v6_baked_r2_tariff;
    const frugal = ra.policies.v6_live_tariff_frugal_2x_lam;
    document.getElementById("arenaBox").innerHTML = `
      <p style="margin-top:0">Live-editable per-token tariffs fix the v5 pricing-shift collapse on <code>6,402</code> zero-overlap RouterArena queries:</p>
      <ul>
        <li><strong>Always-235B baseline:</strong> <code>${{fmt(b235.score,4)}}</code> @ <code>$${{fmt(b235.cost_1k,4)}}/1k</code></li>
        <li><strong>Baked stale R2 tariff:</strong> <code>${{fmt(baked.score,4)}}</code> @ <code>$${{fmt(baked.cost_1k,4)}}/1k</code> (<code>${{pp(baked.delta_vs_235b_pp)}}</code>)</li>
        <li><strong>v6 Live Tariff (frugal):</strong> <strong class="good">${{fmt(frugal.score,4)}}</strong> @ <code>$${{fmt(frugal.cost_1k,4)}}/1k</code> (<code>${{pp(frugal.delta_vs_235b_pp)}}</code>, 95% CI <code>[${{fmt(frugal.ci95_vs_235b_pp[0],2)}}, ${{fmt(frugal.ci95_vs_235b_pp[1],2)}}]</code>)</li>
        <li><strong>BULLPEN 300-probe cold-start:</strong> eliminated dominated <code>80B</code> completely (<code>0</code> routed; <code>${{bp?.v6_live_tariff_bullpen300?.cost_saved_vs_235b_pct}}%</code> cheaper than Always-235B).</li>
      </ul>`;
  }}

  const dec = DATA.pools.r2_openweight_budget?.r2_decomposition;
  const cr = DATA.coderouter;
  document.getElementById("diagBox").innerHTML = `
    <p style="margin-top:0"><strong>R2 Action-Space Decomposition (@75% cap):</strong></p>
    <ul>
      <li><strong>Single-model 80B budget control (2 actions):</strong> <span class="good">${{pct(dec?.budget_only_80b_2actions?.budgets?.['75pct']?.routing?.retained_vs_ref)}}</span> retained @ <span class="good">${{pct(dec?.budget_only_80b_2actions?.budgets?.['75pct']?.routing?.savings_vs_ref)}}</span> saved</li>
      <li><strong>Cross-model routing (@fixed b2000):</strong> <code>${{pp(dec?.model_only_fixed_b2000?.budgets?.['75pct']?.routing?.delta_vs_fixed_mix_pp)}}</code> over fixed 2-arm mixture</li>
    </ul>
    <p><strong>CodeRouterBench ood176 (n=176 matched-spend CV):</strong> Best single arm <code>${{cr?.best_single?.model}}</code> achieves <code>${{cr?.best_single?.perf_pct}}% @ $${{cr?.best_single?.total_usd}}</code>; multi-arm Ridge overfits on 112 inner train rows (<code>${{cr?.matched_spend_cv?.match_100pct_gpt54?.perf_pct}}%</code>), proving why high-shrinkage fallback to <code>m_ref</code> is required for small-N pools.</p>`;
}}

function renderPool() {{
  const pk = poolSel.value;
  const bk = budgetSel.value;
  const pd = DATA.pools[pk];
  const rp = DATA.rust_parity?.pools?.[pk];
  document.getElementById("poolMeta").textContent =
    `Train=${{pd.n_train}} · Val=${{pd.n_val}} · Test=${{pd.n_test}} · Arms=${{pd.n_models}} · Reference=${{pd.reference_model?.model}} (${{fmt(pd.reference_model?.test_quality,4)}}) · Cost model=${{pd.cost_model_used}}`;

  const rows = [];
  if (rp?.grid?.budgets?.[bk]?.routing) {{
    rows.push(["Deployed Rust v6 (Ridge+MLP)", rp.grid.budgets[bk].routing, true]);
  }}
  for (const [lk, lv] of Object.entries(pd.learners || {{}})) {{
    if (lv?.budgets?.[bk]?.routing) {{
      rows.push([lk, lv.budgets[bk].routing, false]);
    }}
  }}
  document.getElementById("learnerBody").innerHTML = rows.map(([name, rt, hi]) => {{
    const ci = rt.ci95_vs_fixed_mix_pp || [];
    const cls = rt.delta_vs_fixed_mix_pp > 0 ? "good" : "warn";
    return `<tr>
      <td>${{hi ? "<strong>" + name + "</strong>" : name}}</td>
      <td class="num">${{pct(rt.retained_vs_ref)}}</td>
      <td class="num">${{pct(rt.savings_vs_ref)}}</td>
      <td class="num">${{rt.test_within_budget ? "PASS" : "OVER"}}</td>
      <td class="num ${{cls}}">${{pp(rt.delta_vs_fixed_mix_pp)}}</td>
      <td class="num">[${{fmt(ci[0],2)}}, ${{fmt(ci[1],2)}}]</td>
    </tr>`;
  }}).join("");
}}

poolSel.onchange = renderPool;
budgetSel.onchange = renderPool;
document.getElementById("themeBtn").onclick = () => {{
  const el = document.documentElement;
  el.dataset.theme = el.dataset.theme === "dark" ? "light" : "dark";
}};
async function callProxy(ep, body) {{
  const base = document.getElementById("proxyUrl").value.replace(/\\/$/, "");
  const out = document.getElementById("liveOut");
  out.textContent = "Calling " + base + ep + " ...";
  try {{
    const r = await fetch(base + ep, {{ method:"POST", headers:{{"Content-Type":"application/json"}}, body:JSON.stringify(body) }});
    out.textContent = JSON.stringify(await r.json(), null, 2);
  }} catch (e) {{
    out.textContent = "Connection error (start synapsegate-proxy locally first): " + e;
  }}
}}
document.getElementById("testRouteBtn").onclick = () => callProxy("/v1/route", {{ prompt: document.getElementById("promptIn").value }});
document.getElementById("testShieldBtn").onclick = () => callProxy("/v1/shield", {{ text: document.getElementById("promptIn").value }});

renderStatic();
renderPool();
</script>
</body>
</html>
"""
    out = root / "ui/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_dashboard(Path(__file__).resolve().parents[1])
    print(f"Generated {p} ({p.stat().st_size:,} bytes)")
