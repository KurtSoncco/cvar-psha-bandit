#!/usr/bin/env python3
"""Zero-dependency In-Page Coauthor Review & Annotation Drawer (AGY-REVIEW-BUNDLE v1)
co-designed with Claude Opus (xhigh) for the EQ-JEPA + SeisGNO interactive HTML monograph.

Features:
  - Dedicated hover/focus comment button (with stopPropagation) on every section, equation,
    SVG drawing, Retina figure, and gate ledger row -> zero conflict with Copy-TeX or Lightbox.
  - Each target carries baked data-agy-id, data-agy-kind, and data-agy-src mapping directly
    to exact repository source files + baked commit SHA so Antigravity (agy) executes edits cleanly.
  - Draft annotations persist in namespaced localStorage (try/catch safe on htmlpreview/ITP).
  - One-click 'Submit to GitHub Issue' builds a prefilled coauthor-review issue with an
    AGY-REVIEW-BUNDLE fence (automatically falling back to clipboard copy if encoded URL > 6000 B).
  - Strictly on-click read-only 'Sync GitHub Reviews' fetches public GitHub Issues API
    (zero network requests on page load) and renders strictly via createElement + textContent (XSS-safe).
  - Offline Download .json, Copy Markdown, and Import .json + print-safe CSS + beforeunload guard.
"""
from __future__ import annotations

import json

# Exact map from HTML anchor/element ID -> repository source files for unambiguous agy execution
EQ_SRC_MAP: dict[str, str] = {
    "eqP1": "src/cvar_psha/eq_jepa/model_hjepa.py,scripts/eq_jepa_html_primer.py",
    "eqP2": "src/cvar_psha/eq_jepa/model_hjepa.py,scripts/eq_jepa_html_primer.py",
    "eqP3": "src/cvar_psha/eq_jepa/model_hjepa.py,scripts/run_deep_layer_audit.py",
    "eqP4": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq1": "src/cvar_psha/eq_jepa/model_hjepa.py,src/cvar_psha/eq_jepa/seisgno.py",
    "eq2": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "eq3": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "eq4": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "eq5": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "eq6": "src/cvar_psha/eq_jepa/l2_generator.py",
    "eq7": "src/cvar_psha/eq_jepa/l2_generator.py",
    "eq8": "src/cvar_psha/eq_jepa/l2_generator.py",
    "eq9": "src/cvar_psha/eq_jepa/seisgno.py,src/cvar_psha/eq_jepa/l3_multifidelity.py",
    "eq10": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq11": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq12": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq13": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq14": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq15": "src/cvar_psha/eq_jepa/seisgno.py",
    "eq16": "src/cvar_psha/eq_jepa/l3_multifidelity.py",
    "eq17": "src/cvar_psha/core/scoring.py",
    "eq18": "src/cvar_psha/core/scoring.py,src/cvar_psha/methods/hjepa_pipeline_is.py",
    "eq19": "src/cvar_psha/core/scoring.py,src/cvar_psha/methods/hjepa_pipeline_is.py",
    "eq20": "src/cvar_psha/methods/hjepa_pipeline_is.py,src/cvar_psha/core/psis.py",
    "eq21": "src/cvar_psha/core/psis.py,src/cvar_psha/core/scoring.py",
    "eq22": "src/cvar_psha/methods/hjepa_mpc.py",
    "eq23": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/envs/asset_pomdp.py",
    "eq24": "src/cvar_psha/methods/hjepa_mpc.py",
    "eq25": "src/cvar_psha/eq_jepa/seisgno.py",
}

SVG_SRC_MAP: dict[str, str] = {
    "pp_primer": "scripts/eq_jepa_html_assets.py,src/cvar_psha/eq_jepa/model_hjepa.py",
    "stats_primer": "scripts/eq_jepa_html_assets.py,src/cvar_psha/core/scoring.py,src/cvar_psha/core/psis.py",
    "arch": "scripts/eq_jepa_html_assets.py,src/cvar_psha/eq_jepa/__init__.py",
    "l0": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "l2": "src/cvar_psha/eq_jepa/l2_generator.py",
    "seisgno": "src/cvar_psha/eq_jepa/seisgno.py",
    "l4": "src/cvar_psha/methods/hjepa_pipeline_is.py,src/cvar_psha/core/scoring.py",
    "l5": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/envs/asset_pomdp.py",
}

FIG_SRC_MAP: dict[str, str] = {
    "fig1": "scripts/render_eq_jepa_seisgno_figures.py,src/cvar_psha/eq_jepa/seisgno.py",
    "fig2": "scripts/render_eq_jepa_seisgno_figures.py,src/cvar_psha/eq_jepa/seisgno.py",
    "fig3": "scripts/render_eq_jepa_seisgno_figures.py,src/cvar_psha/core/scoring.py,src/cvar_psha/methods/hjepa_pipeline_is.py",
    "fig4": "scripts/render_eq_jepa_seisgno_figures.py,src/cvar_psha/eq_jepa/l2_generator.py,src/cvar_psha/methods/hjepa_mpc.py",
}

SECTION_SRC_MAP: dict[str, str] = {
    "sec-overview": "README.md,docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html",
    "sec-primer": "scripts/eq_jepa_html_primer.py",
    "sec-pp-basics": "scripts/eq_jepa_html_primer.py,src/cvar_psha/eq_jepa/model_hjepa.py",
    "sec-stats-guide": "scripts/eq_jepa_html_primer.py,src/cvar_psha/core/scoring.py",
    "sec-cheat-sheet": "scripts/eq_jepa_html_primer.py",
    "sec-arch": "src/cvar_psha/eq_jepa/__init__.py",
    "sec-stepper": "scripts/build_eq_jepa_seisgno_html.py",
    "sec-levers": "results/agentic_psha/DEEP_AUDIT_REPORT.md",
    "sec-l0l1": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "sec-janossy": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "sec-additivity": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "sec-l2": "src/cvar_psha/eq_jepa/l2_generator.py",
    "sec-psa-dur": "src/cvar_psha/eq_jepa/l2_generator.py",
    "sec-seisgno": "src/cvar_psha/eq_jepa/seisgno.py,src/cvar_psha/eq_jepa/l3_multifidelity.py",
    "sec-elastic": "src/cvar_psha/eq_jepa/seisgno.py",
    "sec-picnn": "src/cvar_psha/eq_jepa/seisgno.py",
    "sec-eproj": "src/cvar_psha/eq_jepa/seisgno.py",
    "sec-eta": "src/cvar_psha/eq_jepa/seisgno.py,src/cvar_psha/eq_jepa/l3_multifidelity.py",
    "sec-l4": "src/cvar_psha/methods/hjepa_pipeline_is.py,src/cvar_psha/core/scoring.py",
    "sec-fz": "src/cvar_psha/core/scoring.py",
    "sec-mfis-thm": "src/cvar_psha/core/scoring.py,src/cvar_psha/methods/hjepa_pipeline_is.py",
    "sec-dm-amis": "src/cvar_psha/methods/hjepa_pipeline_is.py,src/cvar_psha/core/psis.py",
    "sec-l5": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/envs/asset_pomdp.py",
    "sec-window": "src/cvar_psha/methods/hjepa_mpc.py",
    "sec-voi": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/envs/asset_pomdp.py",
    "sec-danskin": "src/cvar_psha/eq_jepa/seisgno.py",
    "sec-audit": "results/agentic_psha/SEISGNO_AUDIT_REPORT.md,tests/test_seisgno_and_mfis_gates.py",
    "sec-papers": "docs/agentic_psha/COAUTHOR_BRIEFING.md",
}

GATE_SRC_MAP: dict[str, str] = {
    "G01": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G02": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G03": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G04": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G05": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G06": "src/cvar_psha/eq_jepa/l2_generator.py",
    "G07": "src/cvar_psha/eq_jepa/l2_generator.py",
    "G08": "src/cvar_psha/eq_jepa/l2_generator.py",
    "G09": "src/cvar_psha/eq_jepa/l3_multifidelity.py",
    "G10": "src/cvar_psha/methods/hjepa_pipeline_is.py",
    "G11'": "src/cvar_psha/core/psis.py,src/cvar_psha/methods/hjepa_pipeline_is.py",
    "G12": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/envs/asset_pomdp.py",
    "G13": "src/cvar_psha/eq_jepa/l2_generator.py",
    "G14": "src/cvar_psha/eq_jepa/l2_generator.py",
    "G15": "src/cvar_psha/eq_jepa/model_hjepa.py",
    "G16": "src/cvar_psha/eq_jepa/seisgno.py",
    "G17": "src/cvar_psha/eq_jepa/seisgno.py",
    "G18": "src/cvar_psha/eq_jepa/seisgno.py",
    "G19": "src/cvar_psha/eq_jepa/seisgno.py",
    "G20": "src/cvar_psha/eq_jepa/seisgno.py",
    "G21": "src/cvar_psha/eq_jepa/seisgno.py",
    "G22": "src/cvar_psha/core/scoring.py,src/cvar_psha/methods/hjepa_pipeline_is.py,tests/test_seisgno_and_mfis_gates.py",
    "G23": "src/cvar_psha/methods/hjepa_mpc.py,src/cvar_psha/eq_jepa/l3_multifidelity.py",
}


def review_css() -> str:
    return """
/* In-Page Coauthor Review & Annotation Drawer (AGY-REVIEW-BUNDLE v1) */
.agy-pin {
  appearance: none; border: 1px solid var(--border); background: var(--surface);
  color: var(--ink-muted); font-family: var(--sans); font-size: 0.69rem; font-weight: 700;
  padding: 0.14rem 0.46rem; border-radius: 999px; cursor: pointer;
  margin-left: 0.5rem; vertical-align: middle; opacity: 0.55; transition: all 0.15s ease;
  display: inline-flex; align-items: center; gap: 0.24rem; line-height: 1.25;
}
h2:hover .agy-pin, h3:hover .agy-pin, .eq-row:hover .agy-pin,
.svg-card:hover .agy-pin, .fig-card:hover .agy-pin, tr:hover .agy-pin,
.agy-pin:focus, .agy-pin.has-notes { opacity: 1; }
.agy-pin:hover { border-color: var(--purple); color: var(--purple); background: var(--purple-soft); }
.agy-pin.has-notes {
  background: var(--purple); color: #ffffff; border-color: var(--purple);
}
.agy-fab {
  position: fixed; bottom: 1.25rem; right: 1.35rem; z-index: 900;
  appearance: none; border: none; background: var(--purple); color: #ffffff;
  font-family: var(--sans); font-size: 0.84rem; font-weight: 700;
  padding: 0.62rem 1.05rem; border-radius: 999px; cursor: pointer;
  box-shadow: 0 6px 22px rgba(109, 40, 217, 0.38); display: flex; align-items: center; gap: 0.45rem;
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.agy-fab:hover { transform: translateY(-2px); box-shadow: 0 8px 26px rgba(109, 40, 217, 0.48); }
.agy-badge-cnt {
  background: #ffffff; color: var(--purple); font-family: var(--mono);
  font-size: 0.75rem; font-weight: 800; padding: 0.08rem 0.45rem; border-radius: 999px;
}
.agy-drawer {
  position: fixed; top: 0; right: -440px; width: 425px; max-width: 96vw; height: 100vh;
  z-index: 1500; background: var(--surface); border-left: 1.5px solid var(--border);
  box-shadow: -8px 0 32px rgba(15, 23, 42, 0.22); display: flex; flex-direction: column;
  transition: right 0.22s ease;
}
.agy-drawer.open { right: 0; }
.agy-drawer-head {
  padding: 0.88rem 1.05rem; background: var(--surface-alt); border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between; gap: 0.5rem;
}
.agy-drawer-head h3 { margin: 0; font-family: var(--sans); font-size: 0.96rem; color: var(--purple); }
.agy-drawer-sub {
  padding: 0.52rem 1.05rem; background: var(--purple-soft); color: var(--ink);
  font-size: 0.77rem; line-height: 1.4; border-bottom: 1px solid var(--border);
}
.agy-notice {
  margin: 0.55rem 0.95rem 0; padding: 0.48rem 0.72rem; border-radius: 6px; font-size: 0.77rem;
  background: var(--amber-soft); color: var(--amber); border: 1px solid color-mix(in srgb, var(--amber) 35%, transparent);
  display: none;
}
.agy-notice.ok { background: var(--green-soft); color: var(--green); border-color: color-mix(in srgb, var(--green) 35%, transparent); }
.agy-notice.show { display: block; }
.agy-composer {
  padding: 0.8rem 1rem; border-bottom: 1px solid var(--border); display: grid; gap: 0.48rem;
  background: var(--surface);
}
.agy-composer-row { display: grid; grid-template-columns: 1fr 1fr; gap: 0.45rem; }
.agy-input, .agy-select, .agy-textarea {
  width: 100%; border: 1px solid var(--border); border-radius: 6px;
  background: var(--surface-alt); color: var(--ink); font-family: var(--sans);
  font-size: 0.81rem; padding: 0.4rem 0.55rem;
}
.agy-textarea { min-height: 68px; resize: vertical; line-height: 1.42; }
.agy-target-pill {
  font-family: var(--mono); font-size: 0.74rem; font-weight: 700; color: var(--accent);
  background: var(--accent-soft); padding: 0.25rem 0.55rem; border-radius: 5px;
  display: flex; align-items: center; justify-content: space-between; gap: 0.4rem;
}
.agy-btn-row { display: flex; flex-wrap: wrap; gap: 0.38rem; }
.agy-btn-primary {
  appearance: none; border: none; background: var(--purple); color: #ffffff;
  font-size: 0.78rem; font-weight: 700; padding: 0.42rem 0.78rem; border-radius: 6px; cursor: pointer;
}
.agy-btn-primary:hover { filter: brightness(1.08); }
.agy-btn-gh {
  appearance: none; border: none; background: var(--green); color: #ffffff;
  font-size: 0.78rem; font-weight: 700; padding: 0.42rem 0.78rem; border-radius: 6px; cursor: pointer;
}
.agy-btn-gh:hover { filter: brightness(1.08); }
.agy-list {
  flex: 1 1 auto; overflow-y: auto; padding: 0.75rem 0.95rem; display: flex; flex-direction: column; gap: 0.55rem;
}
.agy-item {
  border: 1px solid var(--border); border-radius: 8px; padding: 0.62rem 0.74rem;
  background: var(--surface-alt); font-size: 0.81rem; line-height: 1.44;
}
.agy-item.remote { border-left: 3.5px solid var(--green); }
.agy-item.local { border-left: 3.5px solid var(--purple); }
.agy-item-top {
  display: flex; align-items: center; justify-content: space-between; gap: 0.4rem; margin-bottom: 0.3rem; flex-wrap: wrap;
}
.agy-cat {
  font-family: var(--mono); font-size: 0.67rem; font-weight: 800; text-transform: uppercase;
  padding: 0.1rem 0.4rem; border-radius: 4px; background: var(--accent-soft); color: var(--accent);
}
.agy-cat.code-change { background: var(--burgundy-soft); color: var(--burgundy); }
.agy-cat.math-check { background: var(--amber-soft); color: var(--amber); }
.agy-cat.approve { background: var(--green-soft); color: var(--green); }
.agy-item-text { white-space: pre-wrap; word-break: break-word; color: var(--ink); margin: 0.25rem 0; }
.agy-item-meta { font-size: 0.71rem; color: var(--ink-muted); font-family: var(--mono); }
.agy-drawer-foot {
  padding: 0.72rem 0.95rem; background: var(--surface-alt); border-top: 1px solid var(--border);
  display: grid; gap: 0.45rem;
}
@media print {
  .agy-drawer, .agy-fab, .agy-pin { display: none !important; }
}
"""


def review_html_shell() -> str:
    return """
<!-- Floating Coauthor Review Button & Slide-Over Drawer -->
<button type="button" class="agy-fab" id="agy-fab" onclick="toggleReviewDrawer()" title="Open Coauthor Review &amp; Annotation Drawer">
  &#x1F4AC; Coauthor Review <span class="agy-badge-cnt" id="agy-total-cnt">0</span>
</button>

<aside class="agy-drawer" id="agy-drawer" aria-label="Coauthor Review Drawer">
  <div class="agy-drawer-head">
    <h3>&#x1F4AC; Coauthor Review &rarr; Antigravity</h3>
    <button type="button" class="btn" onclick="toggleReviewDrawer()">&#x2715; Close</button>
  </div>
  <div class="agy-drawer-sub">
    Click <strong>&#x1F4AC;</strong> next to any section, equation, drawing, figure, or gate row to attach comments. Submit directly to GitHub (<code>coauthor-review</code>) or export JSON so Antigravity can execute every edit on branch <code>filippo</code>.
  </div>
  <div class="agy-notice" id="agy-notice"></div>

  <div class="agy-composer">
    <div class="agy-target-pill">
      <span id="agy-cur-target">Target: General Document (sec-overview)</span>
      <button type="button" class="btn" style="padding:0.12rem 0.42rem;font-size:0.68rem;" onclick="setReviewTarget('sec-overview','section','Executive Summary')">Reset</button>
    </div>
    <div class="agy-composer-row">
      <input type="text" id="agy-author" class="agy-input" placeholder="Your name / initials (e.g. Kurt)" maxlength="32">
      <select id="agy-cat" class="agy-select" aria-label="Comment category">
        <option value="math-check">math-check (Equation / Proof)</option>
        <option value="code-change">code-change (Modify Repo)</option>
        <option value="question">question (Clarification)</option>
        <option value="approve">approve (Looks Good)</option>
      </select>
    </div>
    <textarea id="agy-text" class="agy-textarea" placeholder="Write your comment, requested derivation check, or code change..."></textarea>
    <div class="agy-btn-row">
      <button type="button" class="agy-btn-primary" onclick="addLocalComment()">+ Add Draft Comment</button>
      <button type="button" class="btn" onclick="syncGithubReviews()" title="Read-only fetch of existing coauthor-review GitHub Issues (on click only)">&#x1F504; Sync GitHub</button>
      <button type="button" class="btn" onclick="document.getElementById('agy-import-file').click()" title="Import exported review.json">&#x1F4E5; Import</button>
      <input type="file" id="agy-import-file" accept=".json,application/json" style="display:none" onchange="importReviewJson(event)">
    </div>
  </div>

  <div class="agy-list" id="agy-list"></div>

  <div class="agy-drawer-foot">
    <div class="agy-btn-row">
      <button type="button" class="agy-btn-gh" onclick="submitBundleToGithub()">&#x1F680; Submit All to GitHub</button>
      <button type="button" class="btn" onclick="copyBundleMarkdown()">&#x1F4CB; Copy for agy</button>
      <button type="button" class="btn" onclick="downloadBundleJson()">&#x2B07; .json</button>
      <button type="button" class="btn" onclick="clearLocalDrafts()" title="Clear local draft comments">Clear</button>
    </div>
    <div style="font-size:0.71rem;color:var(--ink-muted);">
      Inside Antigravity: say <em>&ldquo;fetch coauthor-review issues and execute them on branch filippo&rdquo;</em>.
    </div>
  </div>
</aside>
"""


def review_js(doc_sha: str) -> str:
    sec_map_json = json.dumps(SECTION_SRC_MAP)
    gate_map_json = json.dumps(GATE_SRC_MAP)
    return f"""
// 9. Zero-Dependency In-Page Coauthor Review System (AGY-REVIEW-BUNDLE v1)
const AGY_REPO = 'KurtSoncco/cvar-psha-bandit';
const AGY_BRANCH = 'filippo';
const AGY_DOC = 'docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html';
const AGY_SHA = {json.dumps(doc_sha)};
const AGY_STORAGE_KEY = 'agy:' + AGY_REPO + ':' + AGY_BRANCH + ':eq_jepa_seisgno:v1';
const AGY_SEC_SRC = {sec_map_json};
const AGY_GATE_SRC = {gate_map_json};

let agyStorageOk = true;
let agyLocal = [];
let agyRemote = [];
let agyTarget = {{ id: 'sec-overview', kind: 'section', label: 'Executive Summary', src: AGY_SEC_SRC['sec-overview'] || '' }};

function agyNotice(msg, isOk) {{
  const el = document.getElementById('agy-notice');
  if (!el) return;
  el.textContent = msg;
  el.className = 'agy-notice show' + (isOk ? ' ok' : '');
}}

function agyHashStr(str) {{
  // Fast deterministic FNV-1a 32-bit fingerprint for drift detection (zero WebCrypto async needed)
  let h = 0x811c9dc5;
  const s = String(str || '').slice(0, 400);
  for (let i = 0; i < s.length; i++) {{
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }}
  return 'fnv1a:' + (h >>> 0).toString(16).padStart(8, '0');
}}

function agyLoadDrafts() {{
  try {{
    const raw = window.localStorage.getItem(AGY_STORAGE_KEY);
    if (raw) {{
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.items)) agyLocal = parsed.items;
      if (parsed.author) document.getElementById('agy-author').value = parsed.author;
    }}
  }} catch (e) {{
    agyStorageOk = false;
    agyNotice('Browser storage blocked (e.g. sandboxed preview) — drafts stay in RAM; export or submit before closing!', false);
  }}
}}

function agySaveDrafts() {{
  if (!agyStorageOk) return;
  try {{
    const author = (document.getElementById('agy-author').value || '').trim();
    window.localStorage.setItem(AGY_STORAGE_KEY, JSON.stringify({{ author: author, items: agyLocal }}));
  }} catch (e) {{
    agyStorageOk = false;
    agyNotice('Could not persist drafts to localStorage — click Download .json or Submit to GitHub.', false);
  }}
}}

function toggleReviewDrawer(forceOpen) {{
  const d = document.getElementById('agy-drawer');
  if (!d) return;
  if (typeof forceOpen === 'boolean') d.classList.toggle('open', forceOpen);
  else d.classList.toggle('open');
}}

function setReviewTarget(id, kind, label, src) {{
  agyTarget = {{
    id: id,
    kind: kind,
    label: label || id,
    src: src || AGY_SEC_SRC[id] || AGY_GATE_SRC[id] || 'docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html'
  }};
  document.getElementById('agy-cur-target').textContent = 'Target [' + kind + ']: ' + agyTarget.label;
  toggleReviewDrawer(true);
  const ta = document.getElementById('agy-text');
  if (ta) ta.focus();
}}

function agyInjectPins() {{
  // 1. Sections (h2, h3 with id)
  document.querySelectorAll('.paper h2[id], .paper h3[id]').forEach(h => {{
    const id = h.id;
    const src = AGY_SEC_SRC[id] || 'scripts/build_eq_jepa_seisgno_html.py';
    h.setAttribute('data-agy-id', id);
    h.setAttribute('data-agy-kind', 'section');
    h.setAttribute('data-agy-src', src);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'agy-pin';
    btn.setAttribute('data-pin-id', id);
    btn.title = 'Comment on this section';
    btn.textContent = '\\uD83D\\uDCAC';
    btn.addEventListener('click', ev => {{
      ev.stopPropagation();
      setReviewTarget(id, 'section', h.textContent.replace(/\\uD83D\\uDCAC.*/, '').trim().slice(0, 64), src);
    }});
    h.appendChild(btn);
  }});

  // 2. Equations (.eq-row)
  document.querySelectorAll('.eq-row[id]').forEach(row => {{
    const id = row.id;
    const src = row.getAttribute('data-agy-src') || 'src/cvar_psha/';
    const meta = row.querySelector('.eq-meta');
    const tag = row.querySelector('.eq-tag');
    if (!meta) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'agy-pin';
    btn.style.marginLeft = '0';
    btn.setAttribute('data-pin-id', id);
    btn.title = 'Comment on equation ' + (tag ? tag.textContent : id);
    btn.textContent = '\\uD83D\\uDCAC';
    btn.addEventListener('click', ev => {{
      ev.stopPropagation();
      setReviewTarget(id, 'eq', 'Equation ' + (tag ? tag.textContent : id), src);
    }});
    meta.appendChild(btn);
  }});

  // 3. SVG Drawings & Figures (placed in figcaption so Lightbox click on .fig-frame is untouched!)
  document.querySelectorAll('.svg-card, .fig-card').forEach((card, idx) => {{
    const cap = card.querySelector('figcaption');
    if (!cap) return;
    const isSvg = card.classList.contains('svg-card');
    const id = card.getAttribute('data-agy-id') || ((isSvg ? 'svg-' : 'fig-') + (idx + 1));
    const src = card.getAttribute('data-agy-src') || 'scripts/eq_jepa_html_assets.py';
    const strong = cap.querySelector('strong');
    const lbl = strong ? strong.textContent.replace(/:$/, '') : id;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'agy-pin';
    btn.setAttribute('data-pin-id', id);
    btn.title = 'Comment on ' + lbl;
    btn.textContent = '\\uD83D\\uDCAC Comment';
    btn.addEventListener('click', ev => {{
      ev.stopPropagation();
      setReviewTarget(id, isSvg ? 'svg' : 'fig', lbl, src);
    }});
    cap.appendChild(btn);
  }});

  // 4. Master 23-Gate Ledger rows
  document.querySelectorAll('#gate-table tbody tr').forEach(tr => {{
    const firstTd = tr.querySelector('td');
    if (!firstTd) return;
    const gid = firstTd.textContent.trim();
    const id = 'gate-' + gid.replace(/[^a-zA-Z0-9]/g, '_');
    const src = AGY_GATE_SRC[gid] || 'tests/test_seisgno_and_mfis_gates.py';
    tr.setAttribute('data-agy-id', id);
    tr.setAttribute('data-agy-kind', 'gate');
    tr.setAttribute('data-agy-src', src);
    const lastTd = tr.lastElementChild;
    if (!lastTd) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'agy-pin';
    btn.setAttribute('data-pin-id', id);
    btn.title = 'Comment on Gate ' + gid;
    btn.textContent = '\\uD83D\\uDCAC';
    btn.addEventListener('click', ev => {{
      ev.stopPropagation();
      setReviewTarget(id, 'gate', 'Gate ' + gid, src);
    }});
    lastTd.appendChild(btn);
  }});
}}

function agyBuildBundle() {{
  return {{
    kind: 'AGY-REVIEW-BUNDLE',
    v: 1,
    repo: AGY_REPO,
    branch: AGY_BRANCH,
    doc: AGY_DOC,
    docSha: AGY_SHA,
    items: agyLocal
  }};
}}

function agyBuildMarkdown() {{
  const bundle = agyBuildBundle();
  const lines = [
    '## Coauthor Review Notes (EQ-JEPA + SeisGNO — branch `' + AGY_BRANCH + '`)',
    '',
    'Submitted from interactive monograph (`' + AGY_DOC + '` @ `' + AGY_SHA + '`).',
    ''
  ];
  agyLocal.forEach((it, idx) => {{
    lines.push((idx + 1) + '. **[' + it.category.toUpperCase() + ']** `' + it.id + '` (' + it.label + ') — *' + it.author + '*');
    lines.push('   - Files: `' + (it.targets || []).join(', ') + '`');
    lines.push('   - Comment: ' + it.text.replace(/\\n/g, ' '));
  }});
  lines.push('', '```agy-review-bundle', JSON.stringify(bundle, null, 2), '```');
  return lines.join('\\n');
}}

function addLocalComment() {{
  const ta = document.getElementById('agy-text');
  const text = (ta.value || '').trim();
  if (!text) {{ agyNotice('Please enter a comment before adding.', false); return; }}
  const author = (document.getElementById('agy-author').value || 'Coauthor').trim().slice(0, 32);
  const category = document.getElementById('agy-cat').value;
  const targetEl = document.querySelector('[data-agy-id="' + agyTarget.id + '"]') || document.getElementById(agyTarget.id);
  const anchorHash = agyHashStr(targetEl ? targetEl.textContent : agyTarget.label);
  agyLocal.push({{
    id: agyTarget.id,
    kind: agyTarget.kind,
    label: agyTarget.label,
    author: author,
    category: category,
    text: text.slice(0, 3500),
    anchorHash: anchorHash,
    targets: (agyTarget.src || '').split(',').map(s => s.trim()).filter(Boolean),
    ts: new Date().toISOString()
  }});
  ta.value = '';
  agySaveDrafts();
  agyRenderAll();
  agyNotice('Added draft comment on ' + agyTarget.label + '. Click "Submit All to GitHub" when ready!', true);
}}

function deleteLocalComment(idx) {{
  agyLocal.splice(idx, 1);
  agySaveDrafts();
  agyRenderAll();
}}

function clearLocalDrafts() {{
  if (!agyLocal.length) return;
  if (!window.confirm('Clear all ' + agyLocal.length + ' local draft comment(s)?')) return;
  agyLocal = [];
  agySaveDrafts();
  agyRenderAll();
}}

function agyRenderAll() {{
  const list = document.getElementById('agy-list');
  if (!list) return;
  // Clear child nodes safely via DOM API
  while (list.firstChild) list.removeChild(list.firstChild);

  const countsById = {{}};
  agyLocal.forEach(it => {{ countsById[it.id] = (countsById[it.id] || 0) + 1; }});
  agyRemote.forEach(it => {{ countsById[it.id] = (countsById[it.id] || 0) + 1; }});

  document.querySelectorAll('.agy-pin').forEach(btn => {{
    const pid = btn.getAttribute('data-pin-id');
    const c = countsById[pid] || 0;
    btn.classList.toggle('has-notes', c > 0);
    const base = btn.textContent.includes('Comment') ? '\\uD83D\\uDCAC Comment' : '\\uD83D\\uDCAC';
    btn.textContent = c > 0 ? '\\uD83D\\uDCAC ' + c : base;
  }});

  const total = agyLocal.length + agyRemote.length;
  const fabCnt = document.getElementById('agy-total-cnt');
  if (fabCnt) fabCnt.textContent = String(total);

  if (total === 0) {{
    const empty = document.createElement('div');
    empty.style.cssText = 'color:var(--ink-muted);font-size:0.82rem;padding:0.6rem 0.2rem;';
    empty.textContent = 'No annotations yet. Click any \\uD83D\\uDCAC icon on the page to add a comment, or click "Sync GitHub" to load existing coauthor reviews.';
    list.appendChild(empty);
    return;
  }}

  function appendCard(it, isRemote, localIdx) {{
    const card = document.createElement('div');
    card.className = 'agy-item ' + (isRemote ? 'remote' : 'local');

    const top = document.createElement('div');
    top.className = 'agy-item-top';

    const cat = document.createElement('span');
    cat.className = 'agy-cat ' + (it.category || 'question');
    cat.textContent = (isRemote ? '[GH] ' : '[DRAFT] ') + (it.category || 'note');
    top.appendChild(cat);

    const tgtBtn = document.createElement('button');
    tgtBtn.type = 'button';
    tgtBtn.className = 'btn';
    tgtBtn.style.cssText = 'padding:0.1rem 0.4rem;font-size:0.7rem;';
    tgtBtn.textContent = (it.label || it.id).slice(0, 32);
    tgtBtn.addEventListener('click', () => {{
      const el = document.querySelector('[data-agy-id="' + it.id + '"]') || document.getElementById(it.id);
      if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
    }});
    top.appendChild(tgtBtn);

    if (!isRemote) {{
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'btn';
      del.style.cssText = 'padding:0.08rem 0.36rem;font-size:0.68rem;';
      del.textContent = '\\u2715';
      del.title = 'Delete draft';
      del.addEventListener('click', () => deleteLocalComment(localIdx));
      top.appendChild(del);
    }}

    const body = document.createElement('div');
    body.className = 'agy-item-text';
    body.textContent = it.text || '';

    const meta = document.createElement('div');
    meta.className = 'agy-item-meta';
    const who = (it.author || 'Coauthor') + (it.issueNum ? (' · Issue #' + it.issueNum) : '');
    const files = Array.isArray(it.targets) && it.targets.length ? (' · ' + it.targets[0]) : '';
    meta.textContent = who + files;

    card.appendChild(top);
    card.appendChild(body);
    card.appendChild(meta);
    list.appendChild(card);
  }}

  agyLocal.forEach((it, idx) => appendCard(it, false, idx));
  agyRemote.forEach(it => appendCard(it, true, -1));
}}

function submitBundleToGithub() {{
  if (!agyLocal.length) {{
    agyNotice('Add at least one draft comment first, then click Submit All to GitHub.', false);
    return;
  }}
  const md = agyBuildMarkdown();
  const authors = Array.from(new Set(agyLocal.map(x => x.author))).join(', ');
  const title = '[Coauthor Review] EQ-JEPA + SeisGNO (' + agyLocal.length + ' note' + (agyLocal.length > 1 ? 's' : '') + ' by ' + authors + ')';
  const base = 'https://github.com/' + AGY_REPO + '/issues/new';
  const fullUrl = base + '?labels=coauthor-review&title=' + encodeURIComponent(title) + '&body=' + encodeURIComponent(md);
  if (fullUrl.length <= 6000) {{
    window.open(fullUrl, '_blank', 'noopener,noreferrer');
    agyNotice('Opened pre-filled GitHub Issue! Click "Submit new issue" on GitHub so agy can fetch it.', true);
  }} else {{
    if (navigator.clipboard) navigator.clipboard.writeText(md);
    const shortBody = 'Review bundle exceeded 6 KB URL limit and was copied to your clipboard — please press Ctrl+V / Cmd+V below and click Submit new issue.\\n\\n(Or attach the downloaded JSON via Download .json.)';
    const shortUrl = base + '?labels=coauthor-review&title=' + encodeURIComponent(title) + '&body=' + encodeURIComponent(shortBody);
    window.open(shortUrl, '_blank', 'noopener,noreferrer');
    agyNotice('Bundle >6 KB: copied full AGY-REVIEW-BUNDLE to clipboard! Paste into the GitHub Issue box.', true);
  }}
}}

function copyBundleMarkdown() {{
  if (!agyLocal.length) {{ agyNotice('No local draft comments to copy.', false); return; }}
  const md = agyBuildMarkdown();
  if (navigator.clipboard) {{
    navigator.clipboard.writeText(md);
  }} else {{
    const ta = document.createElement('textarea');
    ta.value = md; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }}
  agyNotice('Copied structured AGY-REVIEW-BUNDLE Markdown to clipboard — paste straight into Antigravity!', true);
}}

function downloadBundleJson() {{
  if (!agyLocal.length) {{ agyNotice('No local draft comments to download.', false); return; }}
  const blob = new Blob([JSON.stringify(agyBuildBundle(), null, 2)], {{ type: 'application/json' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'eq_jepa_coauthor_review_' + new Date().toISOString().slice(0, 10) + '.json';
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  agyNotice('Downloaded AGY-REVIEW-BUNDLE .json file.', true);
}}

function importReviewJson(ev) {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const parsed = JSON.parse(String(reader.result || ''));
      if (!parsed || parsed.kind !== 'AGY-REVIEW-BUNDLE' || !Array.isArray(parsed.items)) {{
        agyNotice('Invalid file: expected AGY-REVIEW-BUNDLE JSON.', false); return;
      }}
      let added = 0;
      parsed.items.slice(0, 200).forEach(it => {{
        if (it && typeof it.text === 'string' && typeof it.id === 'string') {{
          agyLocal.push({{
            id: String(it.id).slice(0, 80),
            kind: String(it.kind || 'section').slice(0, 20),
            label: String(it.label || it.id).slice(0, 80),
            author: String(it.author || 'Coauthor').slice(0, 32),
            category: ['math-check','code-change','question','approve'].includes(it.category) ? it.category : 'question',
            text: String(it.text).slice(0, 3500),
            anchorHash: String(it.anchorHash || ''),
            targets: Array.isArray(it.targets) ? it.targets.map(String).slice(0, 6) : [],
            ts: String(it.ts || new Date().toISOString())
          }});
          added++;
        }}
      }});
      agySaveDrafts();
      agyRenderAll();
      agyNotice('Imported ' + added + ' annotation(s) from JSON.', true);
    }} catch (e) {{
      agyNotice('Could not parse JSON file.', false);
    }}
  }};
  reader.readAsText(file);
  ev.target.value = '';
}}

async function syncGithubReviews() {{
  if (window.location.protocol === 'file:') {{
    agyNotice('Opened via file:// — browser may block GitHub API fetch; use GitHub Pages or htmlpreview.github.io for live sync (offline Export/Import still works!).', false);
  }}
  agyNotice('Syncing coauthor-review issues from GitHub...', true);
  try {{
    const resp = await fetch('https://api.github.com/repos/' + AGY_REPO + '/issues?labels=coauthor-review&state=all&per_page=100', {{ cache: 'no-store' }});
    if (resp.status === 403) {{
      agyNotice('GitHub unauthenticated API rate limit (60 req/hr) hit — try again shortly or use Import .json.', false);
      return;
    }}
    if (!resp.ok) {{
      agyNotice('GitHub sync failed (HTTP ' + resp.status + ').', false);
      return;
    }}
    const issues = await resp.json();
    const collected = [];
    const fenceRe = /```agy-review-bundle\\s*([\\s\\S]*?)```/g;
    for (const iss of issues) {{
      if (!iss || typeof iss.body !== 'string') continue;
      let m;
      let matched = false;
      while ((m = fenceRe.exec(iss.body)) !== null) {{
        try {{
          const obj = JSON.parse(m[1]);
          if (obj && obj.kind === 'AGY-REVIEW-BUNDLE' && Array.isArray(obj.items)) {{
            matched = true;
            for (const it of obj.items) {{
              if (collected.length >= 200) break;
              if (it && typeof it.text === 'string' && typeof it.id === 'string') {{
                collected.push({{
                  id: String(it.id).slice(0, 80),
                  kind: String(it.kind || 'section').slice(0, 20),
                  label: String(it.label || it.id).slice(0, 80),
                  author: String(it.author || (iss.user && iss.user.login) || 'GitHub').slice(0, 32),
                  category: ['math-check','code-change','question','approve'].includes(it.category) ? it.category : 'question',
                  text: String(it.text).slice(0, 4000),
                  targets: Array.isArray(it.targets) ? it.targets.map(String).slice(0, 6) : [],
                  issueNum: iss.number
                }});
              }}
            }}
          }}
        }} catch (e) {{ /* skip malformed fence */ }}
      }}
      if (!matched && iss.body.trim()) {{
        collected.push({{
          id: 'sec-overview',
          kind: 'section',
          label: String(iss.title || ('Issue #' + iss.number)).slice(0, 64),
          author: String((iss.user && iss.user.login) || 'GitHub').slice(0, 32),
          category: 'question',
          text: iss.body.trim().slice(0, 4000),
          targets: [],
          issueNum: iss.number
        }});
      }}
    }}
    agyRemote = collected;
    agyRenderAll();
    agyNotice('Synced ' + collected.length + ' review note(s) from ' + issues.length + ' GitHub issue(s).', true);
  }} catch (e) {{
    agyNotice('Offline or blocked by browser CORS — local drafts and Import/Export .json still work fully.', false);
  }}
}}

window.addEventListener('beforeunload', ev => {{
  const ta = document.getElementById('agy-text');
  if (ta && ta.value.trim().length > 0) {{
    ev.preventDefault();
    ev.returnValue = '';
  }}
}});

agyInjectPins();
agyLoadDrafts();
agyRenderAll();
"""
