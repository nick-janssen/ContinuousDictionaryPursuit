// Minimal SVG line plots: no dependencies, responsive through the viewBox.
const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

function extent(arrays, pad = 0.06) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrays) for (const v of a) if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!Number.isFinite(lo)) return [0, 1];
  const p = (hi - lo || 1) * pad;
  return [lo - p, hi + p];
}

function fmtTick(v) {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e4 || a < 1e-2) return v.toExponential(0);
  return String(+v.toFixed(a < 100 ? 2 : 0));
}

/**
 * Draws a line plot into `container` (replacing its content).
 * opts: width (defaults to the container's width, so text keeps its pixel size), height, margin, x:[lo,hi], y:[lo,hi]|undefined, series:[{x,y,color,width,dash,opacity}],
 *       bands:[{x0,x1,fill,label}], vlines:[{x,color,dash}], stems:[{x,y,color}], dots:[{x,y,color,r}],
 *       xTitle, yTitle, xFormat, yFormat, hover(xValue) -> html | null, yTicks, xTicks
 */
function linePlot(container, opts) {
  const W = opts.width || Math.round(container.clientWidth) || 900, H = opts.height || 300;
  const m = Object.assign({ t: 10, r: 12, b: 34, l: 48 }, opts.margin || {});
  const xr = opts.x;
  const yr = opts.y || extent(opts.series.map(s => s.y));
  const sx = v => m.l + (v - xr[0]) / (xr[1] - xr[0]) * (W - m.l - m.r);
  const sy = v => H - m.b - (v - yr[0]) / (yr[1] - yr[0]) * (H - m.t - m.b);

  container.innerHTML = "";
  container.classList.add("plot");
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);
  if (opts.label) svg.setAttribute("aria-label", opts.label);
  const clipId = "c" + Math.random().toString(36).slice(2);
  el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b },
     el("clipPath", { id: clipId }, el("defs", {}, svg)));

  const axis = el("g", { class: "axis" }, svg);
  for (const v of opts.yTicks === 0 ? [] : niceTicks(yr[0], yr[1], opts.yTicks || 4)) {
    el("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, axis);
    const t = el("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end" }, axis);
    t.textContent = (opts.yFormat || fmtTick)(v);
  }
  for (const v of opts.xTicks === 0 ? [] : niceTicks(xr[0], xr[1], opts.xTicks || Math.max(3, Math.round(W / 140)))) {
    const t = el("text", { x: sx(v), y: H - m.b + 18, "text-anchor": "middle" }, axis);
    t.textContent = (opts.xFormat || fmtTick)(v);
  }
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, axis);
  if (opts.xTitle) {
    const t = el("text", { class: "axis-title", x: W - m.r, y: H - 2, "text-anchor": "end" }, axis);
    t.textContent = opts.xTitle;
  }
  if (opts.yTitle) {
    const t = el("text", { class: "axis-title", x: 4, y: m.t + 2, "text-anchor": "start", dy: "-0.2em" }, axis);
    t.textContent = opts.yTitle;
  }

  const body = el("g", { "clip-path": `url(#${clipId})` }, svg);
  for (const b of opts.bands || []) {
    el("rect", { x: sx(b.x0), y: m.t, width: Math.max(0, sx(b.x1) - sx(b.x0)), height: H - m.t - m.b, fill: b.fill }, body);
    if (b.label) {
      const t = el("text", { class: "band-label", x: sx(b.x0) + 6, y: m.t + 14 }, svg);
      t.textContent = b.label;
    }
  }
  for (const v of opts.vlines || []) {
    el("line", { x1: sx(v.x), x2: sx(v.x), y1: m.t, y2: H - m.b, stroke: v.color, "stroke-width": v.width || 1.5,
                 "stroke-dasharray": v.dash || "" }, body);
  }
  for (const s of opts.stems || []) {
    el("line", { x1: sx(s.x), x2: sx(s.x), y1: sy(0), y2: sy(s.y), stroke: s.color, "stroke-width": s.width || 3,
                 "stroke-linecap": "round", opacity: s.opacity ?? 1 }, body);
  }
  const paths = [];
  for (const s of opts.series) {
    let d = "";
    let pen = false;
    for (let i = 0; i < s.y.length; i++) {
      const xv = s.x[i], yv = s.y[i];
      if (!Number.isFinite(yv)) { pen = false; continue; }
      d += (pen ? "L" : "M") + sx(xv).toFixed(1) + " " + sy(yv).toFixed(1);
      pen = true;
    }
    paths.push(el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 1.6, "stroke-linejoin": "round",
                            "stroke-dasharray": s.dash || "", opacity: s.opacity ?? 1 }, body));
  }
  for (const p of opts.dots || []) {
    el("circle", { cx: sx(p.x), cy: sy(p.y), r: p.r || 3, fill: p.color, stroke: p.stroke || "none", "stroke-width": 2 }, body);
  }

  if (opts.hover) {
    const tip = document.createElement("div");
    tip.className = "tooltip";
    container.appendChild(tip);
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: cssVar("--mute"), "stroke-width": 1, "stroke-dasharray": "3 3",
                               visibility: "hidden" }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    const move = ev => {
      const box = svg.getBoundingClientRect();
      const px = (ev.clientX - box.left) / box.width * W;
      const xv = xr[0] + (px - m.l) / (W - m.l - m.r) * (xr[1] - xr[0]);
      const html = opts.hover(xv);
      if (!html) return;
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
      tip.innerHTML = html;
      tip.style.display = "block";
      const left = ev.clientX - box.left;
      tip.style.left = Math.min(left + 14, box.width - tip.offsetWidth - 4) + "px";
      tip.style.top = "6px";
    };
    hit.addEventListener("mousemove", move);
    hit.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  }
  return { svg, sx, sy, paths };
}

function sparkline(svg, y, color) {
  svg.innerHTML = "";
  const W = 86, H = 30;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const [lo, hi] = extent([y], 0.08);
  let d = "";
  for (let i = 0; i < y.length; i++) {
    d += (i ? "L" : "M") + (i / (y.length - 1) * W).toFixed(1) + " " + (H - (y[i] - lo) / (hi - lo) * H).toFixed(1);
  }
  el("path", { d, fill: "none", stroke: color, "stroke-width": 1.4 }, svg);
}
