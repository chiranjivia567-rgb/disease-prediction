// Disease Risk Predictor — front end.
// Everything (tabs, form fields, ranges, examples) is generated from the API's
// schema endpoints, so new diseases need no front-end changes.
"use strict";

const API = "/api/v1";
const $ = (sel, root = document) => root.querySelector(sel);

const state = { diseases: [], schema: null, busy: false };

const RISK_ICON = {
  low: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="m5 8.2 2 2 4-4.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  moderate: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M8 4.6v4.2M8 11.2v.01" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  high: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8 15 14H1L8 1.8Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.4v3.4M8 11.8v.01" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
};
const RISK_TEXT = { low: "Low risk", moderate: "Moderate risk", high: "High risk" };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v; // only used with trusted, static strings
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) {
    if (child == null) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const pct = (x, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const fmtProb = (p) => (p < 0.01 ? "<1%" : p > 0.99 ? ">99%" : pct(p));

async function getJSON(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(`HTTP ${res.status}`);
    err.status = res.status;
    err.body = body;
    throw err;
  }
  return body;
}

// ------------------------------------------------------------------ tabs
function renderTabs() {
  const tabs = $("#tabs");
  tabs.replaceChildren(
    ...state.diseases.map((d) =>
      el(
        "button",
        { class: "tab", role: "tab", type: "button", id: `tab-${d.id}`, "data-id": d.id, "aria-selected": "false" },
        el("span", { class: "tab-name", text: d.name }),
        el(
          "span",
          { class: "tab-meta" },
          el("span", { class: "tab-model", text: `${d.model} · ` }),
          `ROC-AUC ${d.metrics.roc_auc.toFixed(3)}`,
        ),
      ),
    ),
  );
  tabs.addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (btn) selectDisease(btn.dataset.id);
  });
  tabs.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const ids = state.diseases.map((d) => d.id);
    const i = ids.indexOf(state.schema?.id);
    const next = ids[(i + (e.key === "ArrowRight" ? 1 : -1) + ids.length) % ids.length];
    selectDisease(next).then(() => $(`#tab-${next}`).focus());
  });
}

// ------------------------------------------------------------------ form
function fieldControl(f) {
  const id = `f-${f.name}`;
  const describedBy = [];
  let control;
  if (f.options) {
    control = el(
      "select",
      { id, name: f.name, required: f.required },
      f.required ? null : el("option", { value: "", text: "Not measured" }),
      f.options.map((o) => el("option", { value: o.value, text: o.label })),
    );
  } else {
    control = el("input", {
      id,
      name: f.name,
      type: "number",
      inputmode: "decimal",
      min: f.min,
      max: f.max,
      step: f.step ?? "any",
      required: f.required,
      placeholder: f.required ? "" : "Not measured",
      class: f.unit && f.unit !== "count" ? "has-unit" : null,
    });
  }
  const help = f.description ? el("span", { class: "help", id: `${id}-help`, text: f.description }) : null;
  if (help) describedBy.push(help.id);
  const errorSlot = el("span", { class: "field-error", id: `${id}-err`, hidden: true });
  describedBy.push(errorSlot.id);
  control.setAttribute("aria-describedby", describedBy.join(" "));

  const range = !f.options ? ` (${f.min}–${f.max})` : "";
  return el(
    "div",
    { class: "field", "data-field": f.name },
    el("label", { for: id }, f.label, f.required ? null : el("span", { class: "opt", text: "optional" })),
    el(
      "div",
      { class: "control", title: f.options ? "" : `Allowed range${range}` },
      control,
      f.unit && f.unit !== "count" && !f.options ? el("span", { class: "unit", text: f.unit }) : null,
    ),
    help,
    errorSlot,
  );
}

function renderForm(schema) {
  $("#form-title").textContent = `${schema.name} risk`;
  $("#form-desc").textContent = schema.description;
  $("#toolbar").hidden = false;
  for (const btn of document.querySelectorAll("[data-fill]")) {
    const kind = btn.dataset.fill;
    btn.hidden = kind !== "typical" && !schema.examples?.[kind];
  }

  const groups = new Map();
  for (const f of schema.features) {
    if (!groups.has(f.group)) groups.set(f.group, []);
    groups.get(f.group).push(f);
  }
  const many = schema.features.length > 16;
  const sections = [...groups.entries()].map(([name, feats], i) =>
    el(
      "details",
      { class: "group", open: !many || i === 0 },
      el("summary", {}, name, el("span", { class: "group-count", text: `· ${feats.length}` })),
      el("div", { class: "grid" }, feats.map(fieldControl)),
    ),
  );
  $("#fields").replaceChildren(...sections);
  fill(defaults(schema));
}

function defaults(schema) {
  return Object.fromEntries(schema.features.map((f) => [f.name, f.default]));
}

function fill(values) {
  for (const f of state.schema.features) {
    const input = $(`#f-${f.name}`);
    const v = values[f.name];
    input.value = v === null || v === undefined ? "" : String(v);
  }
  clearErrors();
}

function readForm() {
  const record = {};
  for (const f of state.schema.features) {
    const raw = $(`#f-${f.name}`).value.trim();
    record[f.name] = raw === "" ? null : Number(raw);
  }
  return record;
}

function clearErrors() {
  $("#form-errors").hidden = true;
  for (const node of document.querySelectorAll(".field-error")) {
    node.hidden = true;
    node.textContent = "";
  }
  for (const node of document.querySelectorAll("[aria-invalid]")) node.removeAttribute("aria-invalid");
}

function showErrors(detail) {
  clearErrors();
  const general = [];
  const items = Array.isArray(detail) ? detail : [String(detail)];
  for (const item of items) {
    // FastAPI/pydantic errors: {loc: ["body", field], msg}; ours: "'field' must be …"
    const field = typeof item === "object" ? item.loc?.[item.loc.length - 1] : (item.match(/^'([a-z_]+)'/) || [])[1];
    const msg = typeof item === "object" ? item.msg : item;
    const slot = field && $(`#f-${field}-err`);
    if (slot) {
      // "'age' must be between…" -> "Must be between…" (the field is already labelled)
      const local = msg.replace(/^'[a-z_]+' /, "");
      slot.textContent = local.charAt(0).toUpperCase() + local.slice(1);
      slot.hidden = false;
      $(`#f-${field}`).setAttribute("aria-invalid", "true");
      slot.closest("details")?.setAttribute("open", "");
    } else {
      general.push(msg);
    }
  }
  const box = $("#form-errors");
  box.replaceChildren(el("strong", { text: "Please check the highlighted fields." }));
  if (general.length) box.append(el("ul", {}, general.map((m) => el("li", { text: m }))));
  box.hidden = false;
  document.querySelector("[aria-invalid]")?.focus();
}

// ------------------------------------------------------------------ results
function renderModelInfo(schema) {
  const tpl = $("#empty-result").content.cloneNode(true);
  $(".model-name", tpl).textContent = schema.model;
  const m = schema.metrics;
  const ci = m.roc_auc_95ci ? ` (95% CI ${m.roc_auc_95ci[0].toFixed(2)}–${m.roc_auc_95ci[1].toFixed(2)})` : "";
  $(".model-meta", tpl).textContent =
    `Held-out test set of ${m.test_rows} patients${ci}. Decision threshold ${pct(schema.threshold)}.`;
  $('[data-stat="roc_auc"]', tpl).textContent = m.roc_auc.toFixed(3);
  $('[data-stat="recall"]', tpl).textContent = pct(m.recall);
  $('[data-stat="specificity"]', tpl).textContent = pct(m.specificity);
  $("#result-body").replaceChildren(tpl);
}

function renderResult(r) {
  const schema = state.schema;
  const level = r.risk_level;
  const positive = r.prediction === 1;

  const hero = el(
    "div",
    { class: "hero" },
    el(
      "div",
      {},
      el("p", { class: "eyebrow", text: `${schema.name} probability` }),
      el("div", { class: "hero-value", text: fmtProb(r.probability) }),
    ),
    el("span", { class: `risk ${level}`, html: RISK_ICON[level] }, RISK_TEXT[level]),
  );

  const meter = el(
    "div",
    { class: "meter", role: "img", "aria-label": `Probability ${pct(r.probability)}; decision threshold ${pct(r.threshold)}` },
    el(
      "div",
      { class: "meter-track" },
      el("div", { class: `meter-fill ${level}`, style: "width:0%" }),
      el("div", { class: "meter-threshold", style: `left:${r.threshold * 100}%` }),
    ),
    el("div", { class: "meter-scale" }, el("span", { text: "0%" }), el("span", { text: "50%" }), el("span", { text: "100%" })),
    el("div", { class: "meter-legend" }, el("i"), `Decision threshold ${pct(r.threshold)}`),
  );

  const verdict = el(
    "div",
    { class: "verdict" },
    el("strong", { text: r.label }),
    positive
      ? "Above the screening threshold — in a real setting this would warrant clinical follow-up."
      : "Below the screening threshold — this does not rule the condition out.",
  );

  const factors = r.factors || [];
  const maxImpact = Math.max(0.05, ...factors.map((f) => Math.abs(f.impact)));
  const weak = factors.every((f) => Math.abs(f.impact) < 0.02);
  const list = el(
    "ul",
    { class: "factors" },
    factors.map((f) => {
      const pts = Math.abs(f.impact * 100);
      const sign = f.impact > 0 ? "+" : "−";
      return el(
        "li",
        {},
        el(
          "div",
          { class: "factor-head" },
          el("span", { class: "factor-label", text: f.label }),
          el("span", { class: "factor-impact", text: `${sign}${pts < 1 ? pts.toFixed(1) : pts.toFixed(0)} pts` }),
        ),
        el("div", { class: "factor-value", text: `${f.display_value} · typical ${f.typical_value}` }),
        el(
          "div",
          { class: "factor-bar", "aria-hidden": "true" },
          el("span", { class: f.direction, style: `width:${(Math.abs(f.impact) / maxImpact) * 50}%` }),
        ),
      );
    }),
  );

  const explanation = factors.length
    ? [
        el("h3", { class: "factors-title", text: "What drove this result" }),
        el("p", {
          class: "factors-sub",
          text: weak
            ? "No single value moves this prediction much on its own — it rests on many measurements together."
            : "Change in probability from each value compared with a typical patient.",
        }),
        list,
        el(
          "div",
          { class: "factor-key" },
          el("span", {}, el("i", { style: "background:var(--increase)" }), "Raises risk"),
          el("span", {}, el("i", { style: "background:var(--decrease)" }), "Lowers risk"),
        ),
      ]
    : [];

  const foot = el("p", {
    class: "result-foot",
    text: `${schema.model} · test ROC-AUC ${schema.metrics.roc_auc.toFixed(3)} · A statistical estimate, not a diagnosis.`,
  });

  $("#result-body").replaceChildren(hero, meter, verdict, ...explanation, foot);
  const fillBar = $(".meter-fill");
  void fillBar.offsetWidth; // commit the 0% width so the change below animates
  fillBar.style.width = `${Math.max(1, r.probability * 100)}%`;
}

// ------------------------------------------------------------------ flow
async function selectDisease(id) {
  if (state.schema?.id === id) return;
  for (const t of document.querySelectorAll(".tab")) {
    const on = t.dataset.id === id;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
  }
  const schema = await getJSON(`${API}/diseases/${encodeURIComponent(id)}`);
  state.schema = schema;
  history.replaceState(null, "", `#${id}`);
  renderForm(schema);
  renderModelInfo(schema);
  $("#footer-disclaimer").textContent = schema.disclaimer;
}

async function predict(event) {
  event.preventDefault();
  if (state.busy || !state.schema) return;
  state.busy = true;
  const button = $("#submit");
  button.disabled = true;
  button.textContent = "Predicting…";
  $("#result").classList.add("loading");
  try {
    const record = readForm();
    const missing = state.schema.features.filter((f) => f.required && record[f.name] === null);
    if (missing.length) {
      showErrors(missing.map((f) => ({ loc: [f.name], msg: "This field is required." })));
      return;
    }
    const result = await getJSON(`${API}/diseases/${state.schema.id}/predict?top_k=6`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(record),
    });
    clearErrors();
    renderResult(result);
    if (window.matchMedia("(max-width: 900px)").matches) $("#result").scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    if (err.status === 422) showErrors(err.body.detail);
    else showErrors([`Something went wrong (${err.message}). Is the server running?`]);
  } finally {
    state.busy = false;
    button.disabled = false;
    button.textContent = "Predict risk";
    $("#result").classList.remove("loading");
  }
}

async function init() {
  $("#form").addEventListener("submit", predict);
  $("#toolbar").addEventListener("click", (e) => {
    const kind = e.target.closest("[data-fill]")?.dataset.fill;
    if (!kind || !state.schema) return;
    fill(kind === "typical" ? defaults(state.schema) : state.schema.examples[kind]);
  });
  try {
    state.diseases = await getJSON(`${API}/diseases`);
  } catch {
    $("#form-title").textContent = "Could not reach the API";
    $("#result-body").replaceChildren(el("p", { class: "muted", text: "Start the server with `disease-prediction serve`." }));
    return;
  }
  if (!state.diseases.length) {
    $("#form-title").textContent = "No trained models yet";
    $("#result-body").replaceChildren(
      el("p", { class: "muted", text: "Run `disease-prediction train --all`, then restart the server." }),
    );
    return;
  }
  renderTabs();
  const fromHash = location.hash.slice(1);
  const first = state.diseases.some((d) => d.id === fromHash) ? fromHash : state.diseases[0].id;
  await selectDisease(first);
  $("#submit").disabled = false;

  // Shareable demo links: /?example=positive#heart_disease fills and predicts.
  const example = new URLSearchParams(location.search).get("example");
  if (example && state.schema.examples?.[example]) {
    fill(state.schema.examples[example]);
    $("#form").requestSubmit();
  }
}

init();
