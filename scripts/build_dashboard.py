"""Generate standalone zero-CDN ui/index.html for SovRouter v5 directly from measured reports_v5/*.json."""
from __future__ import annotations

import json
from pathlib import Path


def _read(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_dashboard(root: Path) -> Path:
    r5 = root / "reports_v5"
    payload = {
        "routing_cpu": _read(r5 / "v5_routing_benchmark.json"),
        "routing_gpu": _read(r5 / "v5_gpu_routing_benchmark.json"),
        "coderouter": _read(r5 / "coderouter_ood176_report.json"),
        "domain6": _read(r5 / "domain_6class_expanded_granite_107m_multi_int8_report.json") or _read(r5 / "domain_6class_granite_107m_multi_int8_report.json"),
        "rust_parity": _read(r5 / "rust_parity.json"),
    }
    # Escape </ to prevent premature </script> termination / XSS in embedded JSON
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SovRouter v5 — Sovereign Rust ONNX Router &amp; MCPShield Control Plane</title>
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
  button, select, input, textarea {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:7px 11px; border-radius:8px; font-size:0.84rem; }}
  button {{ cursor:pointer; }} button:hover {{ border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(205px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:15px 17px; margin-bottom:18px; }}
  .kpi-label {{ color:var(--muted); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:1.45rem; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .kpi-sub {{ color:var(--muted); font-size:0.79rem; margin-top:3px; }}
  .good {{ color:var(--good); }} .warn {{ color:var(--warn); }} .bad {{ color:var(--bad); }}
  .section-title {{ font-size:1.05rem; font-weight:600; margin:0 0 10px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.84rem; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:0.75rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .bar-row {{ display:grid; grid-template-columns:250px 1fr 78px; gap:10px; align-items:center; margin:7px 0; font-size:0.83rem; }}
  .bar-track {{ background:var(--panel2); border-radius:6px; height:14px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:6px; }}
  pre {{ background:var(--panel2); border:1px solid var(--border); border-radius:8px; padding:12px; overflow-x:auto; font-size:0.78rem; }}
  .row2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:860px) {{ .row2 {{ grid-template-columns:1fr; }} }}
  footer {{ color:var(--muted); font-size:0.8rem; margin-top:28px; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SovRouter v5 — Sovereign Rust ONNX AI Gateway</h1>
      <div class="sub">Zero-unsafe Rust (<code>ort</code> + <code>tokenizers</code>) + CARROT-Ridge + Selective Thinking + Integrated MCPShield L1–L4 &amp; Guard v2. Zero external CDNs.</div>
    </div>
    <div class="controls">
      <select id="poolSel" aria-label="Benchmark pool"></select>
      <button id="themeBtn" type="button">Light / Dark</button>
    </div>
  </header>

  <div id="kpiGrid" class="grid"></div>

  <div class="card">
    <div class="section-title" id="poolTitle">Multi-Model Routing Benchmark Scorecard (Val-Tuned Lambdas, Evaluated Once on Test)</div>
    <div class="sub" id="poolMeta" style="margin-bottom:10px;"></div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Routing Method</th>
            <th class="num">Mean Model AUC</th>
            <th class="num">Pareto AUACC</th>
            <th class="num">@98% Best-All Perf</th>
            <th class="num">@98% Cost Saved (95% CI)</th>
            <th class="num">@Best-Mid ΔPerf (pp)</th>
            <th class="num">@Best-Mid 95% CI</th>
            <th class="num">@Best-Mid Cost Saved</th>
          </tr>
        </thead>
        <tbody id="poolTable"></tbody>
      </table>
    </div>
  </div>

  <div class="row2">
    <div class="card">
      <div class="section-title">Real Selective Thinking Audit (Qwen3-235B Off vs On)</div>
      <div id="thinkBox"></div>
    </div>
    <div class="card">
      <div class="section-title">5-Fold Cross-Validation Audits (AutoBench 2026 &amp; CodeRouterBench ood176)</div>
      <div id="oodBox"></div>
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
    <pre id="liveOut">Click POST /v1/route or POST /v1/shield while sovrouter-proxy is running locally on :8080.</pre>
  </div>

  <footer>Generated strictly from measured <code>reports_v5/*.json</code> &middot; Zero external CDNs &middot; Apache-2.0</footer>
</div>

<script>
const DATA = {data_json};
const encData = DATA.routing_gpu || DATA.routing_cpu?.granite_107m_multi_int8 || {{}};
const pools = ["flagship_13", "local_8b", "r2_openweight_budget", "wmo_routerbench_9"].filter(p => encData[p]);

const poolSel = document.getElementById("poolSel");
poolSel.innerHTML = pools.map(p => `<option value="${{p}}">${{p}}</option>`).join("");

function fmt(v, d=4) {{ return v == null ? "—" : Number(v).toFixed(d); }}
function pct(v, s=false) {{ return v == null ? "—" : (s && v > 0 ? "+" : "") + Number(v).toFixed(1) + "%"; }}

function render() {{
  const pk = poolSel.value;
  const rep = encData[pk];
  const f13 = encData.flagship_13;
  const d6 = DATA.domain6;
  const rp = DATA.rust_parity;
  const ourF13 = f13?.scorecard?.find(r => r.method.includes("CARROT-Ridge")) || f13?.scorecard?.[0];

  const kpis = [
    ["Flagship-13 Cost Saved", pct(ourF13?.at_98pct_best_all_val_tuned?.cost_saved_vs_best_all_pct), `CARROT-Ridge @98% Best-All (${{f13?.baselines?.always_best_overall?.model || "—"}})`, "good"],
    ["Flagship-13 AUACC", fmt(ourF13?.pareto_auacc, 4), `Mean AUC: ${{fmt(ourF13?.mean_model_auc, 4)}} (deployed Rust head)`, "good"],
    ["Selective Thinking", pct(f13?.selective_thinking_real_tokens?.routed_val_tuned_98pct?.tokens_saved_pct), `USD saved: ${{pct(f13?.selective_thinking_real_tokens?.routed_val_tuned_98pct?.cost_saved_pct)}}`, "good"],
    ["Domain6 Expanded F1", fmt(d6?.test_macro_f1, 4), `Acc: ${{fmt(d6?.test_accuracy, 4)}} · EU probes: ${{(d6?.eu_non_ascii_probe_preds || []).join("/")}}`, "good"],
    ["Rust ort Parity", rp?.all_passed ? "100% PASS" : "Check Parity", rp?.flagship_13 ? `top1=${{rp.flagship_13.top1_matches}}/${{rp.flagship_13.n_rows}} · p50=${{rp.flagship_13.rust_ort_p50_ms}} ms` : "Run sovrouter-cli parity", rp?.all_passed ? "good" : "warn"],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="card" style="margin:0"><div class="kpi-label">${{l}}</div><div class="kpi-val ${{c}}">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
  ).join("");

  if (rep) {{
    document.getElementById("poolTitle").textContent = `Pool: ${{pk}} (${{rep.n_train}} train / ${{rep.n_val}} val / ${{rep.n_test}} test × ${{rep.n_models}} models)`;
    const bm = rep.baselines?.always_best_mid;
    const ba = rep.baselines?.always_best_overall;
    document.getElementById("poolMeta").textContent = `Always-Best-Mid: ${{bm?.model}} (perf=${{bm?.perf}}, $${{bm?.cost_usd}}/q) · Always-Best-Overall: ${{ba?.model}} (perf=${{ba?.perf}}, $${{ba?.cost_usd}}/q) · Test Oracle: perf=${{rep.baselines?.oracle_test?.perf}}`;
    document.getElementById("poolTable").innerHTML = (rep.scorecard || []).map(row => {{
      const isOurs = row.method.includes("SovRouter");
      const a98 = row.at_98pct_best_all_val_tuned || {{}};
      const am = row.at_best_mid_val_tuned || {{}};
      const ci = am.delta_ci95_pp ? `[${{am.delta_ci95_pp[0]}}, ${{am.delta_ci95_pp[1]}}]` : "—";
      const saveCi = a98.cost_saved_ci95_pct ? ` [${{a98.cost_saved_ci95_pct[0]}}%, ${{a98.cost_saved_ci95_pct[1]}}%]` : "";
      return `<tr style="${{isOurs ? "background:rgba(45,212,191,0.08)" : ""}}">
        <td>${{isOurs ? "<b>" + row.method + "</b>" : row.method}}</td>
        <td class="num">${{fmt(row.mean_model_auc, 4)}}</td>
        <td class="num"><b>${{fmt(row.pareto_auacc, 4)}}</b></td>
        <td class="num">${{fmt(a98.perf, 4)}}</td>
        <td class="num good">${{pct(a98.cost_saved_vs_best_all_pct, true)}}${{saveCi}}</td>
        <td class="num">${{am.delta_vs_best_mid_pp > 0 ? "+" : ""}}${{am.delta_vs_best_mid_pp}} pp</td>
        <td class="num">${{ci}}</td>
        <td class="num">${{pct(am.cost_saved_vs_best_mid_pct, true)}}</td>
      </tr>`;
    }}).join("");
  }}

  const th = f13?.selective_thinking_real_tokens;
  document.getElementById("thinkBox").innerHTML = th ? `
    <div class="bar-row"><div>Always Think-On (${{th.always_think_on.mean_completion_tokens}} tok)</div><div class="bar-track"><div class="bar-fill" style="width:100%;background:var(--warn)"></div></div><div class="num">$${{th.always_think_on.cost_usd}}</div></div>
    <div class="bar-row"><div><b>SovRouter v5 Selective</b> (${{th.routed_val_tuned_98pct.mean_completion_tokens}} tok)</div><div class="bar-track"><div class="bar-fill" style="width:${{(th.routed_val_tuned_98pct.mean_completion_tokens / th.always_think_on.mean_completion_tokens * 100).toFixed(1)}}%;background:var(--good)"></div></div><div class="num">$${{th.routed_val_tuned_98pct.cost_usd}}</div></div>
    <div class="bar-row"><div>Always Think-Off (${{th.always_think_off.mean_completion_tokens}} tok)</div><div class="bar-track"><div class="bar-fill" style="width:${{(th.always_think_off.mean_completion_tokens / th.always_think_on.mean_completion_tokens * 100).toFixed(1)}}%;background:var(--accent)"></div></div><div class="num">$${{th.always_think_off.cost_usd}}</div></div>
    <p class="sub">Quality: <b>${{th.routed_val_tuned_98pct.pct_of_think_on}}%</b> of Always-Think-On · Tokens saved: <b>${{th.routed_val_tuned_98pct.tokens_saved_pct}}%</b> · Real USD saved: <b>${{th.routed_val_tuned_98pct.cost_saved_pct}}%</b> · Think-off share: ${{th.routed_val_tuned_98pct.think_off_share_pct}}%</p>
  ` : "<div class='sub'>Selective thinking audit not present.</div>";

  const ab = encData.autobench_2026;
  const crRoot = DATA.coderouter;
  const cr = crRoot?.sovrouter_v5_encoders;
  const crKey = cr ? Object.keys(cr).find(k => k.includes("granite")) || Object.keys(cr)[0] : null;
  const crOp = crKey ? cr[crKey].operating_points?.balanced_92 : null;
  const crBest = crRoot?.best_single_model;
  document.getElementById("oodBox").innerHTML = `
    <p><b>AutoBench 2026 (252 long prompts × 20 models, 5-fold in-domain CV):</b><br>
    Hard-query AUC: <b>${{fmt(ab?.sovrouter_v5_hard_auc, 4)}}</b> vs raw prompt length <code>${{fmt(ab?.raw_len_hard_auc, 4)}}</code> · Pareto AUACC: <b>${{fmt(ab?.pareto_auacc_v5, 4)}}</b> vs length <code>${{fmt(ab?.pareto_auacc_raw_len, 4)}}</code>.</p>
    <p><b>CodeRouterBench ood176 (176 real SWE prompts × 8 models, 5-fold nested CV):</b><br>
    Balanced-92: <b>${{crOp ? crOp.cv_avg_perf_pct + "% @ $" + crOp.cv_total_usd + " (" + pct(crOp.cost_saved_vs_best_single_pct, true) + " vs best single)" : "—"}}</b>${{crBest ? ` · Best single (<code>${{crBest.model}}</code>): <code>${{crBest.avg_perf_pct}}% @ $${{crBest.total_usd}}</code>` : ""}}.</p>
  `;
}}

async function callProxy(path, body) {{
  const base = document.getElementById("proxyUrl").value.replace(/\\/$/, "");
  const out = document.getElementById("liveOut");
  out.textContent = "Calling " + base + path + " ...";
  try {{
    const r = await fetch(base + path, {{ method:"POST", headers:{{"Content-Type":"application/json"}}, body:JSON.stringify(body) }});
    out.textContent = "HTTP " + r.status + "\\n" + JSON.stringify(await r.json(), null, 2);
  }} catch (e) {{
    out.textContent = "Request failed (is sovrouter-proxy running locally?): " + e;
  }}
}}

document.getElementById("testRouteBtn").addEventListener("click", () => callProxy("/v1/route", {{ prompt: document.getElementById("promptIn").value }}));
document.getElementById("testShieldBtn").addEventListener("click", () => callProxy("/v1/shield", {{ text: document.getElementById("promptIn").value }}));
poolSel.addEventListener("change", render);
document.getElementById("themeBtn").addEventListener("click", () => {{
  document.documentElement.dataset.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
}});
render();
</script>
</body>
</html>
"""
    out = root / "ui" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_dashboard(Path(__file__).resolve().parents[1])
    print("WROTE", p, "bytes=", p.stat().st_size)
