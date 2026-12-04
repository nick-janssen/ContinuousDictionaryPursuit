// Interactive sections of the project page.
const ATOM_COLORS = ["#4f6bed", "#e8912d", "#0f9d8a", "#c4458f", "#8a5cf6",
                     "#d64545", "#2a9bd8", "#7a9a01", "#b07c2a", "#6b7884"];
const C = () => ({
  cdp: cssVar("--cdp"), omp: cssVar("--omp"), truth: cssVar("--truth"), ink: cssVar("--ink"),
  mute: cssVar("--mute"), band: cssVar("--test-band"), good: cssVar("--good"), bad: cssVar("--bad"),
});
const $ = (sel, root = document) => root.querySelector(sel);
const range = (a, b) => Array.from({ length: b - a }, (_, i) => a + i);

// Plots are drawn at the container's pixel width, so they are redrawn on resize and theme change.
const redraws = [];
function onRedraw(fn) { redraws.push(fn); }
let resizeTimer = null;
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (window.innerWidth === lastWidth) return;
  lastWidth = window.innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => redraws.forEach(fn => fn()), 150);
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redraws.forEach(fn => fn()));

const cache = {};
async function loadDataset(name) {
  if (!cache[name]) cache[name] = fetch(`static/data/${name}.json`).then(r => r.json());
  return cache[name];
}

/** Model output at sample indices `idx`, using only the atoms in `active` (indices). */
function reconstruct(d, idx, active) {
  const fns = active.map(k => [atomFn(d.atoms[k]), d.atoms[k].params.bias]);
  return idx.map(i => {
    const t = i / d.fs;
    let s = 0;
    for (const [f, b] of fns) s += f(t) + b;
    return d.mean + d.std * s;
  });
}

function viewOf(d, view) {
  if (view === "zoom") {
    const idx = range(d.zoom.start, d.zoom.start + d.zoom.ground_truth.length);
    return { idx, gt: d.zoom.ground_truth, omp: d.zoom.omp };
  }
  return { idx: d.overview.index, gt: d.overview.ground_truth, omp: d.overview.omp };
}

const toDays = (d, i) => i * d.interval_minutes / 1440;

function nearest(xs, v) {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] < v) lo = mid; else hi = mid; }
  return Math.abs(xs[lo] - v) < Math.abs(xs[hi] - v) ? lo : hi;
}

const fmtVal = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(3));

// ======================================================================================
// Teaser: greedy pursuit on PEMS04, one atom at a time
// ======================================================================================
async function initTeaser() {
  const box = $("#teaser-plot");
  if (!box) return;
  const d = await loadDataset("pems04");
  const { idx, gt } = viewOf(d, "zoom");
  const x = idx.map(i => toDays(d, i));
  const chips = $("#teaser-chips");
  chips.innerHTML = "";
  d.atoms.forEach((a, k) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.textContent = `${ATOM_NAMES[a.type]} · ${atomScale(a, d.interval_minutes, d.fs)}`;
    chips.appendChild(c);
  });
  const x0 = toDays(d, d.n_train);
  let k = 0;
  const draw = () => {
    const col = C();
    const rec = reconstruct(d, idx, range(0, k));
    linePlot(box, {
      height: 260, x: [x[0], x[x.length - 1]], y: [Math.min(...gt) - 15, Math.max(...gt) + 15],
      margin: { l: 44, b: 30 }, xFormat: v => `day ${v.toFixed(0)}`, label: "PEMS04 traffic flow and CDP reconstruction",
      bands: [{ x0, x1: x[x.length - 1], fill: col.band, label: "forecast" }],
      series: [{ x, y: gt, color: col.truth, width: 1.1 }, { x, y: rec, color: col.cdp, width: 2 }],
    });
    [...chips.children].forEach((c, j) => {
      c.classList.toggle("on", j < k);
      c.style.background = j < k ? ATOM_COLORS[j] : "";
    });
    $("#teaser-step").textContent = k === 0 ? "mean only" : `${k} / ${d.atoms.length} atoms`;
  };
  draw();
  onRedraw(draw);
  let timer = setInterval(() => { k = (k + 1) % (d.atoms.length + 2); if (k <= d.atoms.length) draw(); }, 1100);
  new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) { clearInterval(timer); timer = null; }
    else if (!timer) timer = setInterval(() => { k = (k + 1) % (d.atoms.length + 2); if (k <= d.atoms.length) draw(); }, 1100);
  }).observe(box);
}

// ======================================================================================
// Grid mismatch demo: fixed Fourier grid vs. one continuous atom
// ======================================================================================
function initGridDemo() {
  const N = 128, PHASE = 0.3, T_END = 1.5;
  const tObs = range(0, N).map(n => n / N);
  const tPlot = range(0, 601).map(i => i * T_END / 600);
  const fIn = $("#gd-f"), kIn = $("#gd-k");

  const dft = y => {
    const out = [];
    for (let k = 0; k <= N / 2; k++) {
      let a = 0, b = 0;
      for (let n = 0; n < N; n++) { a += y[n] * Math.cos(TAU * k * n / N); b += y[n] * Math.sin(TAU * k * n / N); }
      const s = k === 0 || k === N / 2 ? 1 / N : 2 / N;
      out.push({ k, a: a * s, b: b * s, e: (a * s) ** 2 + (b * s) ** 2 });
    }
    return out;
  };
  const gridEval = (coeffs, t) => coeffs.reduce((s, c) => s + c.a * Math.cos(TAU * c.k * t) + c.b * Math.sin(TAU * c.k * t), 0);

  // Least squares for y ≈ a cos + b sin + c at frequency f.
  const lsFit = (y, f) => {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r = [0, 0, 0];
    for (let n = 0; n < N; n++) {
      const v = [Math.cos(TAU * f * tObs[n]), Math.sin(TAU * f * tObs[n]), 1];
      for (let i = 0; i < 3; i++) { r[i] += v[i] * y[n]; for (let j = 0; j < 3; j++) M[i][j] += v[i] * v[j]; }
    }
    const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
      + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M);
    const sol = [0, 1, 2].map(c => det(M.map((row, i) => row.map((v, j) => (j === c ? r[i] : v)))) / D);
    let sse = 0;
    for (let n = 0; n < N; n++) {
      const e = y[n] - (sol[0] * Math.cos(TAU * f * tObs[n]) + sol[1] * Math.sin(TAU * f * tObs[n]) + sol[2]);
      sse += e * e;
    }
    return { a: sol[0], b: sol[1], c: sol[2], mse: sse / N };
  };
  // Continuous refinement of the frequency around the best grid bin (golden section).
  const continuousFit = (y, k0) => {
    const g = (Math.sqrt(5) - 1) / 2;
    let lo = Math.max(0.05, k0 - 1), hi = k0 + 1;
    let c = hi - g * (hi - lo), d = lo + g * (hi - lo);
    let fc = lsFit(y, c).mse, fd = lsFit(y, d).mse;
    for (let i = 0; i < 70; i++) {
      if (fc < fd) { hi = d; d = c; fd = fc; c = hi - g * (hi - lo); fc = lsFit(y, c).mse; }
      else { lo = c; c = d; fc = fd; d = lo + g * (hi - lo); fd = lsFit(y, d).mse; }
    }
    const f = (lo + hi) / 2;
    return { f, ...lsFit(y, f) };
  };

  const update = () => {
    const col = C();
    const f = +fIn.value, K = +kIn.value;
    $("#gd-f-out").textContent = f.toFixed(2);
    $("#gd-k-out").textContent = K;
    const truth = t => Math.sin(TAU * f * t + PHASE);
    const y = tObs.map(truth);
    const spec = dft(y);
    const ranked = [...spec].sort((p, q) => q.e - p.e);
    const chosen = ranked.slice(0, K);
    const gridMse = y.reduce((s, v, n) => s + (v - gridEval(chosen, tObs[n])) ** 2, 0) / N;
    const power = y.reduce((s, v) => s + v * v, 0) / N;
    let need = 1;
    while (need < ranked.length) {
      const sub = ranked.slice(0, need);
      const m = y.reduce((s, v, n) => s + (v - gridEval(sub, tObs[n])) ** 2, 0) / N;
      if (m / power < 0.01) break;
      need++;
    }
    const cont = continuousFit(y, ranked[0].k || 1);
    const contEval = t => cont.a * Math.cos(TAU * cont.f * t) + cont.b * Math.sin(TAU * cont.f * t) + cont.c;

    linePlot($("#gd-time"), {
      height: 280, x: [0, T_END], y: [-1.9, 1.9], margin: { l: 34 },
      xTitle: "t", label: "Signal, grid reconstruction and continuous atom",
      bands: [{ x0: 1, x1: T_END, fill: col.band, label: "beyond the observed window" }],
      series: [
        { x: tPlot, y: tPlot.map(truth), color: col.truth, width: 4, opacity: 0.55 },
        { x: tPlot, y: tPlot.map(t => gridEval(chosen, t)), color: col.omp, width: 1.8 },
        { x: tPlot, y: tPlot.map(contEval), color: col.cdp, width: 1.8, dash: "6 4" },
      ],
    });
    const chosenK = new Set(chosen.map(c => c.k));
    const kmax = Math.min(N / 2, Math.ceil(f) + 9);
    linePlot($("#gd-spec"), {
      height: 280, x: [-0.5, kmax + 0.5], y: [0, 1.08], margin: { l: 34 },
      xTitle: "frequency (cycles per window)", yFormat: v => v.toFixed(1), label: "Grid spectrum",
      series: [],
      stems: spec.filter(s => s.k <= kmax).map(s => ({ x: s.k, y: Math.sqrt(s.e), color: col.omp, opacity: chosenK.has(s.k) ? 1 : 0.3 })),
      vlines: [{ x: f, color: col.ink, dash: "4 3", width: 1.2 }],
      dots: [{ x: cont.f, y: Math.hypot(cont.a, cont.b), color: col.cdp, r: 5, stroke: cssVar("--bg-card") }],
    });
    $("#gd-grid-v").textContent = gridMse < 1e-6 ? "≈ 0" : gridMse.toExponential(1);
    $("#gd-grid-s").textContent = `MSE with ${K} grid atom${K > 1 ? "s" : ""}; ${need} needed for < 1% error`;
    $("#gd-cdp-v").textContent = cont.mse < 1e-10 ? "< 1e-10" : cont.mse.toExponential(1);
    $("#gd-cdp-s").textContent = `MSE with 1 atom; f̂ = ${cont.f.toFixed(4)} (true ${f.toFixed(4)})`;
  };
  fIn.addEventListener("input", update);
  kIn.addEventListener("input", update);
  update();
  onRedraw(update);
}

// ======================================================================================
// Atom library: each family with live parameters
// ======================================================================================
const LIBRARY = [
  { id: "sine", name: "Sine", fam: "periodic", tex: "A\\sin(2\\pi f t+\\varphi)",
    sliders: [["f", 0.5, 6, 0.05, 2.5], ["φ", -3.14, 3.14, 0.01, 0]],
    fn: ([f, ph]) => t => Math.sin(TAU * f * t + ph) },
  { id: "square", name: "Square", fam: "periodic · soft", tex: "A\\tanh\\!\\big(\\tfrac{\\kappa}{2}(\\sin(2\\pi f t+\\varphi)-\\cos\\pi D)\\big)",
    sliders: [["D", 0.1, 0.9, 0.01, 0.5], ["κ", 0.5, 50, 0.5, 4]],
    fn: ([D, k]) => SOFT_FORMS.square({ amplitude: 1, frequency: 2.5, phase: 0, duty_cycle: D }, k) },
  { id: "sawtooth", name: "Sawtooth", fam: "periodic", tex: "2A\\big(u-\\lfloor u+\\tfrac12\\rfloor\\big),\\ u=ft+\\tfrac{\\varphi}{2\\pi}",
    sliders: [["f", 0.5, 6, 0.05, 2.5], ["φ", -3.14, 3.14, 0.01, 0]],
    fn: ([f, ph]) => ATOM_FORMS.sawtooth({ amplitude: 1, frequency: f, phase: ph }) },
  { id: "step", name: "Step", fam: "transient · soft", tex: "A\\,\\sigma\\!\\big(\\tfrac{8\\kappa}{T}(t-\\tau)\\big)",
    sliders: [["τ", 0.05, 0.95, 0.01, 0.5], ["κ", 0.1, 50, 0.1, 1]],
    fn: ([tau, k]) => SOFT_FORMS.step({ amplitude: 1, step_time: tau, T: 1 }, k), y: [-0.15, 1.15] },
  { id: "linear", name: "Linear", fam: "trend", tex: "s\\,t",
    sliders: [["s", -1, 1, 0.01, 0.8]], fn: ([s]) => t => s * t, y: [-1.1, 1.1] },
  { id: "exponential", name: "Exponential", fam: "trend", tex: "c\\,e^{r(t-t_0)}",
    sliders: [["r", -8, 8, 0.1, -4]], fn: ([r]) => ATOM_FORMS.exponential({ scale: 1, rate: r, T: 1 }), y: [-0.1, 1.1] },
  { id: "gaussian", name: "Gaussian", fam: "transient", tex: "A\\,e^{-(t-\\mu)^2/2w^2}",
    sliders: [["μ", 0, 1, 0.01, 0.5], ["w", 0.01, 0.3, 0.005, 0.08]],
    fn: ([mu, w]) => t => Math.exp(-0.5 * ((t - mu) / w) ** 2), y: [-0.1, 1.1] },
  { id: "modulated", name: "Modulated", fam: "product", tex: "\\psi_{\\text{carrier}}(t)\\cdot\\psi_{\\text{mod}}(t)",
    sliders: [["f", 1, 8, 0.05, 5], ["r", -6, 0, 0.1, -2.5]],
    fn: ([f, r]) => t => Math.sin(TAU * f * t) * Math.exp(r * t) },
];

function initLibrary() {
  const host = $("#atom-lib");
  const t = range(0, 401).map(i => i / 400);
  for (const spec of LIBRARY) {
    const card = document.createElement("div");
    card.className = "card atom-card";
    card.innerHTML = `<h4>${spec.name}<span class="fam">${spec.fam}</span></h4><div class="eq"></div><div class="ap"></div>`;
    tex($(".eq", card), spec.tex);
    const inputs = spec.sliders.map(([sym, lo, hi, step, val]) => {
      const lab = document.createElement("label");
      lab.className = "slider";
      lab.innerHTML = `<span>${sym}</span><input type="range" min="${lo}" max="${hi}" step="${step}" value="${val}"
        aria-label="${spec.name} ${sym}"><output>${val}</output>`;
      card.appendChild(lab);
      return lab;
    });
    const draw = () => {
      const col = C();
      const vals = inputs.map(l => +$("input", l).value);
      inputs.forEach((l, i) => { $("output", l).textContent = vals[i]; });
      const f = spec.fn(vals);
      const series = [{ x: t, y: t.map(f), color: col.cdp, width: 2 }];
      if (spec.id === "square") series.unshift({ x: t, y: t.map(ATOM_FORMS.square({ amplitude: 1, frequency: 2.5, phase: 0, duty_cycle: vals[0] })), color: col.truth, width: 1, dash: "3 3" });
      if (spec.id === "step") series.unshift({ x: t, y: t.map(ATOM_FORMS.step({ amplitude: 1, step_time: vals[0] })), color: col.truth, width: 1, dash: "3 3" });
      if (spec.id === "modulated") series.unshift({ x: t, y: t.map(v => Math.exp(vals[1] * v)), color: col.truth, width: 1, dash: "3 3" });
      linePlot($(".ap", card), { width: 260, height: 120, x: [0, 1], y: spec.y || [-1.2, 1.2], margin: { l: 4, r: 4, t: 6, b: 6 },
                                  xTicks: 0, yTicks: 0, series, label: `${spec.name} atom` });
    };
    inputs.forEach(l => $("input", l).addEventListener("input", draw));
    host.appendChild(card);
    draw();
    onRedraw(draw);
  }
}

// ======================================================================================
// Decomposition explorer
// ======================================================================================
const explorer = { name: "pems04", view: "zoom", active: [], hl: null, showOmp: true, timer: null, d: null };

async function initExplorer() {
  const index = await (await fetch("static/data/index.json")).json();
  const pills = $("#ex-datasets");
  for (const ds of index) {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = ds.label;
    b.dataset.name = ds.name;
    b.addEventListener("click", () => selectDataset(ds.name));
    pills.appendChild(b);
  }
  document.querySelectorAll("#ex-view button").forEach(b => b.addEventListener("click", () => {
    explorer.view = b.dataset.view;
    document.querySelectorAll("#ex-view button").forEach(x => x.classList.toggle("on", x === b));
    drawExplorer();
  }));
  $("#ex-omp").addEventListener("change", e => { explorer.showOmp = e.target.checked; drawExplorer(); });
  $("#ex-all").addEventListener("click", () => { stopPlay(); explorer.active = range(0, explorer.d.atoms.length); drawExplorer(); });
  $("#ex-play").addEventListener("click", () => {
    if (explorer.timer) return stopPlay();
    let k = 0;
    explorer.active = [];
    $("#ex-play").textContent = "■ Stop";
    drawExplorer();
    explorer.timer = setInterval(() => {
      k++;
      explorer.active = range(0, k);
      drawExplorer();
      if (k >= explorer.d.atoms.length) stopPlay();
    }, 750);
  });
  onRedraw(drawExplorer);
  await selectDataset(explorer.name);
}

function stopPlay() {
  clearInterval(explorer.timer);
  explorer.timer = null;
  $("#ex-play").textContent = "▶ Add atoms one by one";
}

async function selectDataset(name) {
  stopPlay();
  explorer.name = name;
  document.querySelectorAll("#ex-datasets .pill").forEach(p => p.classList.toggle("on", p.dataset.name === name));
  const d = await loadDataset(name);
  if (explorer.name !== name) return;
  explorer.d = d;
  explorer.active = range(0, d.atoms.length);
  explorer.hl = null;
  const m = d.metrics;
  $("#ex-metrics").innerHTML = `
    <div class="metric"><div class="k">Train MSE · CDP</div><div class="v" style="color:var(--cdp)">${m.cdp_train_mse.toFixed(3)}</div></div>
    <div class="metric"><div class="k">Train MSE · OMP</div><div class="v" style="color:var(--omp)">${m.omp_train_mse.toFixed(3)}</div></div>
    <div class="metric"><div class="k">Forecast MSE · CDP</div><div class="v">${m.cdp_test_mse.toFixed(3)}</div></div>`;
  $("#ex-meta").textContent = `${d.label}, variate “${d.variate}”, ${d.n_samples.toLocaleString("en")} samples ` +
    `at ${fmtDuration(d.interval_minutes)} resolution. CDP model: ${m.cdp_params} parameters.`;
  buildAtomList();
  drawExplorer();
}

function buildAtomList() {
  const d = explorer.d;
  const list = $("#ex-atoms");
  list.innerHTML = "";
  d.atoms.forEach((a, k) => {
    const row = document.createElement("div");
    row.className = "atom-row";
    row.style.setProperty("--c", ATOM_COLORS[k]);
    row.innerHTML = `<div class="box">${k + 1}</div>
      <div><div class="t">${ATOM_NAMES[a.type]}<span class="per">${atomScale(a, d.interval_minutes, d.fs)}</span></div>
      <div class="eq"></div></div><svg aria-hidden="true"></svg>`;
    tex($(".eq", row), atomTex(a, d.interval_minutes, d.fs));
    row.addEventListener("click", () => {
      stopPlay();
      const i = explorer.active.indexOf(k);
      if (i >= 0) explorer.active.splice(i, 1); else explorer.active.push(k);
      explorer.active.sort((p, q) => p - q);
      drawExplorer();
    });
    row.addEventListener("mouseenter", () => { explorer.hl = k; drawComponents(); markRows(); });
    row.addEventListener("mouseleave", () => { explorer.hl = null; drawComponents(); markRows(); });
    list.appendChild(row);
  });
}

function markRows() {
  [...$("#ex-atoms").children].forEach((row, k) => {
    row.classList.toggle("off", !explorer.active.includes(k));
    row.classList.toggle("hl", explorer.hl === k);
  });
}

function drawExplorer() {
  const d = explorer.d;
  if (!d) return;
  const col = C();
  const { idx, gt, omp } = viewOf(d, explorer.view);
  const x = idx.map(i => toDays(d, i));
  const rec = reconstruct(d, idx, explorer.active);
  const ompX = x.slice(0, omp.length);
  const years = x[x.length - 1] - x[0] > 1500;
  const xFormat = years ? v => `${(v / 365.25).toFixed(0)} y` : v => `${v.toFixed(0)} d`;
  const series = [{ x, y: gt, color: col.truth, width: 1.1 }];
  if (explorer.showOmp) series.push({ x: ompX, y: omp, color: col.omp, width: 1.4, dash: "5 3" });
  series.push({ x, y: rec, color: col.cdp, width: 1.9 });
  linePlot($("#ex-plot"), {
    height: 320, x: [x[0], x[x.length - 1]], y: extent([gt]), margin: { l: 52 },
    xFormat, xTitle: years ? "time since start" : "days since start", label: `${d.label} signal and reconstruction`,
    bands: [{ x0: toDays(d, d.n_train), x1: x[x.length - 1], fill: col.band, label: "forecast (unseen)" }],
    series,
    hover: xv => {
      const i = nearest(x, xv);
      const rows = [[col.truth, "signal", gt[i]], [col.cdp, `CDP (${explorer.active.length} atoms)`, rec[i]]];
      if (explorer.showOmp && i < omp.length) rows.push([col.omp, "OMP (10 atoms)", omp[i]]);
      return `<b>${years ? (x[i] / 365.25).toFixed(2) + " y" : "day " + x[i].toFixed(2)}</b><br>` +
        rows.map(([c, n, v]) => `<span class="sw" style="background:${c}"></span>${n}: ${fmtVal(v)}`).join("<br>");
    },
  });
  drawComponents();
  // Sparklines show each atom over the current view.
  const step = Math.max(1, Math.floor(idx.length / 160));
  const sub = idx.filter((_, i) => i % step === 0);
  [...$("#ex-atoms").children].forEach((row, k) => {
    const f = atomFn(d.atoms[k]);
    sparkline($("svg", row), sub.map(i => f(i / d.fs)), ATOM_COLORS[k]);
  });
  markRows();
}

function drawComponents() {
  const d = explorer.d;
  const { idx } = viewOf(d, explorer.view);
  const x = idx.map(i => toDays(d, i));
  const years = x[x.length - 1] - x[0] > 1500;
  const series = explorer.active.map(k => {
    const f = atomFn(d.atoms[k]);
    const on = explorer.hl === null || explorer.hl === k;
    return { x, y: idx.map(i => d.std * f(i / d.fs)), color: ATOM_COLORS[k], width: explorer.hl === k ? 2.4 : 1.2, opacity: on ? 0.95 : 0.15 };
  });
  if (explorer.hl !== null && !explorer.active.includes(explorer.hl)) {
    const f = atomFn(d.atoms[explorer.hl]);
    series.push({ x, y: idx.map(i => d.std * f(i / d.fs)), color: ATOM_COLORS[explorer.hl], width: 2.4, dash: "4 3" });
  }
  linePlot($("#ex-comp"), {
    height: 170, x: [x[0], x[x.length - 1]],
    y: series.length ? extent(series.map(s => s.y)) : [-1, 1], margin: { l: 52 },
    xFormat: years ? v => `${(v / 365.25).toFixed(0)} y` : v => `${v.toFixed(0)} d`,
    yTicks: 3, series, label: "Individual atoms",
    bands: [{ x0: toDays(d, d.n_train), x1: x[x.length - 1], fill: C().band }],
  });
}

// ======================================================================================
// Results: Table 1 (K=5 reconstruction) and Table 2 (curriculum)
// ======================================================================================
const RECON_K5 = {
  cols: ["NOMP", "SFW", "MCA", "AK-SVD", "CDP-sine", "CDP"],
  rows: [
    ["Electricity", 0.562, 0.567, 0.622, 0.007, 0.593, 0.514], ["ETTh1", 0.418, 0.421, 0.594, 0.005, 0.486, 0.427],
    ["ETTh2", 0.539, 0.545, 0.760, 0.004, 0.692, 0.545], ["ETTm1", 0.420, 0.422, 0.575, 0.002, 0.488, 0.426],
    ["ETTm2", 0.537, 0.542, 0.740, 0.002, 0.691, 0.491], ["Exchange", 0.055, 0.060, 0.135, 0.000, 0.145, 0.066],
    ["PEMS03", 0.196, 0.196, 0.384, 0.001, 0.196, 0.201], ["PEMS04", 0.250, 0.250, 0.475, 0.002, 0.253, 0.238],
    ["PEMS07", 0.429, 0.429, 0.590, 0.002, 0.436, 0.313], ["PEMS08", 0.138, 0.138, 0.490, 0.001, 0.138, 0.157],
    ["Solar", 0.161, 0.167, 0.187, 0.001, 0.167, 0.182], ["Traffic", 0.550, 0.550, 0.712, 0.003, 0.550, 0.579],
    ["Weather", 0.589, 0.595, 0.791, 0.000, 0.599, 0.496],
  ],
};

const CURRICULUM = {
  cols: ["CDP", "CDP (rev.)", "SSA", "MSTL", "OMP", "Prophet", "NOMP", "SFW", "Smooth.", "Standard"],
  rows: [
    ["Electricity", 1.281, 1.277, 1.286, 1.295, 1.269, 1.273, 1.254, 1.269, 1.261, 1.270],
    ["ETTh1", 2.128, 2.244, 2.272, 2.285, 2.216, 2.199, 2.222, 2.241, 2.283, 2.345],
    ["ETTh2", 1.409, 1.675, 1.566, 1.449, 1.503, 1.496, 1.497, 1.397, 1.492, 1.593],
    ["ETTm1", 2.006, 2.105, 2.162, 2.158, 2.100, 2.177, 2.065, 2.136, 2.183, 2.052],
    ["ETTm2", 1.233, 1.272, 1.233, 1.218, 1.227, 1.254, 1.220, 1.285, 1.236, 1.228],
    ["Exchange", 2.488, 2.340, 2.265, 2.260, 2.062, 2.335, 2.323, 9.8e4, 1.824, 2.248],
    ["PEMS03", 0.210, 0.251, 0.298, 0.235, 0.310, 0.292, 0.291, 0.296, 0.453, 0.288],
    ["PEMS04", 0.232, 0.264, 0.298, 0.583, 0.247, 0.314, 0.286, 0.293, 0.348, 0.324],
    ["PEMS07", 0.236, 0.248, 0.489, 0.401, 0.379, 0.481, 0.418, 0.446, 0.645, 0.278],
    ["PEMS08", 0.175, 0.304, 0.301, 0.276, 0.269, 0.266, 0.244, 0.261, 0.402, 0.236],
    ["Solar", 0.667, 0.678, 0.768, 0.750, 0.694, 0.699, 0.724, 6.451, 0.799, 0.700],
    ["Traffic", 1.413, 1.574, 1.434, 1.582, 1.495, 1.463, 1.428, 1.443, 1.610, 1.446],
    ["Weather", 1.547, 1.647, 1.566, 1.554, 1.322, 1.501, 1.456, 1.500, 1.414, 1.610],
  ],
};

function initReconTable() {
  const t = $("#recon-table");
  const head = `<thead><tr><th>Dataset</th>${RECON_K5.cols.map(c => `<th class="${c === "CDP" ? "ours" : ""}">${c}</th>`).join("")}</tr></thead>`;
  const body = RECON_K5.rows.map(([name, ...v]) => {
    const best = Math.min(...v.filter((_, i) => RECON_K5.cols[i] !== "AK-SVD"));
    return `<tr><td>${name}</td>${v.map((x, i) => {
      const c = RECON_K5.cols[i];
      const cls = [c === "AK-SVD" ? "dim" : x === best ? "best" : "", c === "CDP" ? "ours" : ""].join(" ");
      return `<td class="${cls}">${x.toFixed(3)}</td>`;
    }).join("")}</tr>`;
  }).join("");
  t.innerHTML = head + `<tbody>${body}</tbody>`;
}

function initCurriculum() {
  const seg = $("#cur-methods");
  let method = "CDP";
  CURRICULUM.cols.filter(c => c !== "Standard").forEach(c => {
    const b = document.createElement("button");
    b.textContent = c;
    b.classList.toggle("on", c === method);
    b.addEventListener("click", () => { method = c; [...seg.children].forEach(x => x.classList.toggle("on", x === b)); draw(); });
    seg.appendChild(b);
  });
  const draw = () => {
    const col = C();
    const mi = CURRICULUM.cols.indexOf(method), si = CURRICULUM.cols.indexOf("Standard");
    const items = CURRICULUM.rows.map(r => ({ name: r[0], rel: (r[mi + 1] - r[si + 1]) / r[si + 1] * 100, best: r[mi + 1] === Math.min(...r.slice(1)) }))
      .sort((a, b) => a.rel - b.rel);
    const better = items.filter(i => i.rel < 0).length;
    const nBest = items.filter(i => i.best).length;
    $("#cur-summary").innerHTML = `<b>${method}</b> beats standard training on <b>${better} of 13</b> datasets` +
      ` and is the best curriculum on <b>${nBest}</b>.`;
    const W = 760, rowH = 26, m = { l: 96, r: 70, t: 24, b: 8 }, H = m.t + m.b + rowH * items.length;
    const lo = -40, hi = 60;
    const sx = v => m.l + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (W - m.l - m.r);
    const host = $("#cur-plot");
    host.innerHTML = "";
    host.classList.add("plot");
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Relative forecast error versus standard training" }, host);
    const ax = el("g", { class: "axis" }, svg);
    for (const v of [-40, -20, 0, 20, 40, 60]) {
      el("line", { class: "gridline", x1: sx(v), x2: sx(v), y1: m.t - 6, y2: H - m.b }, ax);
      const t = el("text", { x: sx(v), y: m.t - 10, "text-anchor": "middle" }, ax);
      t.textContent = `${v > 0 ? "+" : ""}${v}%`;
    }
    el("line", { x1: sx(0), x2: sx(0), y1: m.t - 6, y2: H - m.b, stroke: col.mute, "stroke-width": 1.2 }, svg);
    items.forEach((it, i) => {
      const y = m.t + i * rowH + 4;
      const label = el("text", { x: m.l - 10, y: y + 13, "text-anchor": "end", fill: col.ink, "font-size": 13 }, svg);
      label.textContent = it.name;
      const x0 = sx(Math.min(0, it.rel)), x1 = sx(Math.max(0, it.rel));
      el("rect", { x: x0, y, width: Math.max(1, x1 - x0), height: rowH - 9, rx: 3, fill: it.rel < 0 ? col.good : col.bad, opacity: 0.85 }, svg);
      const clipped = it.rel > hi;
      const v = el("text", { x: (it.rel < 0 ? x0 - 6 : x1 + 6), y: y + 13, "text-anchor": it.rel < 0 ? "end" : "start",
                             fill: col.mute, "font-size": 12 }, svg);
      v.textContent = clipped ? (it.rel > 1e4 ? "diverged" : `+${it.rel.toFixed(0)}% ▸`) : `${it.rel > 0 ? "+" : ""}${it.rel.toFixed(1)}%`;
      if (it.rel < 0 && sx(it.rel) - 6 < m.l + 30) { v.setAttribute("x", x1 + 6); v.setAttribute("text-anchor", "start"); }
    });
  };
  draw();
  onRedraw(draw);
}

function initTabs() {
  document.querySelectorAll("[data-tabs]").forEach(group => {
    const img = $(group.dataset.tabs);
    const cap = $(group.dataset.caption);
    group.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
      group.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
      img.src = b.dataset.src;
      img.alt = b.dataset.alt;
      cap.textContent = b.dataset.cap;
    }));
  });
}

function initCopy() {
  document.querySelectorAll(".copy").forEach(btn => btn.addEventListener("click", async () => {
    const text = $(btn.dataset.target).innerText;
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select & copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  }));
}

document.addEventListener("DOMContentLoaded", () => {
  if (window.renderMathInElement) {
    renderMathInElement(document.body, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }], throwOnError: false });
  }
  initGridDemo();
  initLibrary();
  initReconTable();
  initCurriculum();
  initTabs();
  initCopy();
  initTeaser();
  initExplorer();
});
