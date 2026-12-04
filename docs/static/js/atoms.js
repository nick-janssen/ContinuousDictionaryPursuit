// Closed forms of the CDP atoms, mirroring src/models/cdp/atoms.py.
// `hard` forms are the evaluation-time waveforms; `soft` forms are the differentiable
// surrogates used during optimization, with sharpness kappa (spectral annealing).
const TAU = 2 * Math.PI;

const ATOM_FORMS = {
  sine: p => t => p.amplitude * Math.sin(TAU * p.frequency * t + p.phase),
  sawtooth: p => t => {
    const u = p.frequency * t + p.phase / TAU;
    return p.amplitude * 2 * (u - Math.floor(u + 0.5));
  },
  square: p => t => {
    const f = p.frequency, d = p.duty_cycle;
    const shift = (1 - 2 * d) / (4 * f) - p.phase / (TAU * f);
    const u = f * (t - shift);
    const frac = u - Math.floor(u) - d;
    return -2 * p.amplitude * (frac > 0 ? 1 : frac < 0 ? 0 : 0.5) + p.amplitude;
  },
  gaussian: p => t => p.amplitude * Math.exp(-0.5 * ((t - p.center) / p.width) ** 2),
  step: p => t => p.amplitude * (t > p.step_time ? 1 : t < p.step_time ? 0 : 0.5),
  linear: p => t => p.slope * t,
  exponential: p => t => p.scale * Math.exp(p.rate < 0 ? p.rate * t : p.rate * (t - p.T)),
};

const SOFT_FORMS = {
  square: (p, kappa) => t =>
    p.amplitude * Math.tanh(0.5 * kappa * (Math.sin(TAU * p.frequency * t + p.phase) - Math.cos(Math.PI * p.duty_cycle))),
  step: (p, kappa) => t => p.amplitude / (1 + Math.exp(-(8 * kappa) / p.T * (t - p.step_time))),
};

function atomFn(atom) {
  return ATOM_FORMS[atom.type](atom.params);
}

const ATOM_NAMES = {
  sine: "Sine", square: "Square", sawtooth: "Sawtooth", gaussian: "Gaussian",
  step: "Step", linear: "Linear", exponential: "Exponential",
};

// ---- human-readable time ------------------------------------------------------------

function fmtDuration(minutes) {
  const a = Math.abs(minutes);
  if (a < 120) return `${minutes.toFixed(0)} min`;
  if (a < 72 * 60) return `${(minutes / 60).toFixed(a < 24 * 60 ? 2 : 1)} h`;
  if (a < 60 * 1440) return `${(minutes / 1440).toFixed(1)} d`;
  if (a < 730 * 1440) return `${(minutes / 1440 / 30.44).toFixed(1)} mo`;
  return `${(minutes / 1440 / 365.25).toFixed(1)} y`;
}

function fmtNum(v, digits = 2) {
  return (+v.toFixed(digits)).toString();
}

/** KaTeX string of one fitted atom, with times shown in the dataset's real units. */
function atomTex(atom, intervalMinutes, fs) {
  const p = atom.params;
  const unitT = u => fmtDuration(u * fs * intervalMinutes).replace(/ (\w+)/, "\\,\\mathrm{$1}");
  const amp = fmtNum(p.amplitude ?? p.scale ?? p.slope);
  const phase = p.phase !== undefined
    ? (p.phase >= 0 ? `+${fmtNum(p.phase)}` : `-${fmtNum(-p.phase)}`) : "";
  const per = p.frequency ? unitT(1 / p.frequency) : "";
  switch (atom.type) {
    case "sine": return `${amp}\\sin\\!\\Big(\\tfrac{2\\pi t}{${per}}${phase}\\Big)`;
    case "square": return `${amp}\\,\\mathrm{sq}_{${fmtNum(p.duty_cycle)}}\\!\\Big(\\tfrac{2\\pi t}{${per}}${phase}\\Big)`;
    case "sawtooth": return `${amp}\\,\\mathrm{saw}\\!\\Big(\\tfrac{2\\pi t}{${per}}${phase}\\Big)`;
    case "gaussian": return `${amp}\\,e^{-\\frac{(t-${unitT(p.center)})^2}{2\\,(${unitT(p.width)})^2}}`;
    case "step": return `${amp}\\,H(t-${unitT(p.step_time)})`;
    case "linear": return `${amp}\\,t`;
    default: return "";
  }
}

/** Short label of the atom's characteristic time scale (period, center or step time). */
function atomScale(atom, intervalMinutes, fs) {
  const p = atom.params;
  const toMin = u => u * fs * intervalMinutes;
  if (p.frequency) return fmtDuration(toMin(1 / p.frequency));
  if (atom.type === "gaussian") return "@ " + fmtDuration(toMin(p.center));
  if (atom.type === "step") return "@ " + fmtDuration(toMin(p.step_time));
  return "";
}

function tex(target, str, display = false) {
  if (window.katex) katex.render(str, target, { throwOnError: false, displayMode: display });
  else target.textContent = str;
}
