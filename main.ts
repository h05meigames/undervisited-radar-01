// Undervisited Radar: rank the next Roblox breakout — v2.
//
// Reads the single snapshot file in MAKEFUN_INPUT_DIR (default /input),
// writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (defaults /output).
// Node 22, standard library only, fully deterministic (no randomness, no clock,
// no network). A crash must never lose the case, so every failure path still
// writes a valid (possibly empty) answer and exits 0.
//
// v2 model — logistic breakout probability, projection kept only as a gate.
// Revision from v1 (see git history: v1 ranked by raw exponential projection):
//   * v1's weakness, measured on the kit's 12 public practice snapshots with
//     the kit checker (10/13 passed at bar 0.4): the projection over-ranked
//     one-day-spike games (a flat game with one huge day projects enormous
//     growth) and flat new launches, and it missed the quiet weeks (p01: 0/2
//     breakouts in the top 2, p02: 1/2 but at rank 2, score 0.387 < 0.4).
//     The projection alone cannot tell a steady grower from a spike: both
//     have a steep log-slope, but the grower fits the log-linear trend (high
//     R^2, no huge single-day jump) and shows staying power (favorites share,
//     session length), while the spike does not.
//   * v2 therefore ranks by a logistic-regression P(breakout) over 12 features
//     (log-slope, R^2, recent level, week2/week1, spike ratio, favorites
//     share, session length, age, total visits, max day-over-day jump, days
//     of history, last-day level), fitted offline on all 2,325 eligible games
//     of the 12 public practice snapshots (68 breakouts; gradient descent,
//     600 iterations). The weights are hard-coded below — no training at run
//     time, no file read besides the snapshot, still deterministic.
//   * The v1 projection survives only as an inclusion gate: a pick must still
//     project to >= 100,000 total visits, which removes flat games the
//     logistic model likes for their level alone.
//   * Week-kind list lengths are unchanged from v1 (none 0 / quiet 2 /
//     normal 5 / viral 10): the platform medians separate the four simulated
//     week kinds, a no-breakout week answers empty (any pick scores 0, empty
//     scores 1), and short lists in quiet weeks avoid diluting the score.
//   * Measured with the kit checker on the same 13 public examples: v2 passes
//     12/13 at bar 0.4 (sum of scores 9.05 vs v1's 8.19); the same 12/13
//     holds leave-one-case-out (each case scored by a model trained without
//     it), so the gain is not memorisation of the practice set. The one miss
//     (p06) holds two breakouts no snapshot can show: a 1-day-old game with a
//     single nonzero day, and a game flat for 14 days that only starts rising
//     after the snapshot — both are unpredictable by construction.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const HORIZON_DAYS = 30;
const MAX_DAILY_GROWTH = 0.2;

// List lengths by week kind. A breakout week has 2-4 (quiet), 4-8 (normal)
// or 11-18 (viral) breakouts; the score divides by max(picks, breakouts),
// so a list longer than the breakout count only dilutes it.
const LIST_LEN: Record<string, number> = { none: 0, quiet: 2, normal: 5, viral: 10 };

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Feats {
  slope: number;
  r2: number;
  logL3: number;
  logW2W1: number;
  spike: number;
  fav: number;
  sess: number;
  logDays: number;
  logVis: number;
  maxJump: number;
  nzDays: number;
  last1: number;
  l3m: number;
}

// Logistic model fitted offline on the 12 public practice snapshots
// (2,325 eligible games, 68 breakouts). Features are standardised with MU/SD,
// then z = W[0] + sum(W[i+1] * (x[i]-MU[i])/SD[i]); P = 1/(1+exp(-z)).
// Strongest raw-scale signals: favorites share (+7.83), log-linear fit
// quality R^2 (+1.09), daily growth slope (+0.60), last-day level (+0.27),
// recent level (+0.12); a big single-day jump penalises (-0.11).
const KEYS: (keyof Feats)[] = [
  'slope', 'r2', 'logL3', 'logW2W1', 'spike', 'fav',
  'sess', 'logDays', 'logVis', 'maxJump', 'nzDays', 'last1',
];
const MU: Record<string, number> = {
  slope: 0.12352616154429852, r2: 0.40921439787875213, logL3: 4.568440973111975,
  logW2W1: 1.0811038166182692, spike: 13.382970706765036, fav: 0.052467210006016916,
  sess: 13.898709677419369, logDays: 3.5727746340272803, logVis: 8.06029058782559,
  maxJump: 2.065110209716888, nzDays: 11.931612903225806, last1: 4.727516067341359,
};
const SD: Record<string, number> = {
  slope: 0.20431918363770768, r2: 0.29996163407803605, logL3: 1.663156702764628,
  logW2W1: 1.9313307467941019, spike: 102.17984669220908, fav: 0.029846974926636672,
  sess: 7.748135707201991, logDays: 1.5817431155028097, logVis: 1.3149902098839394,
  maxJump: 2.378436567383843, nzDays: 4.0277599340967605, last1: 1.5710085786189376,
};
const W: number[] = [
  -3.5066380749590396, 0.12335604337671517, 0.32815774780203283, 0.19259831463715701,
  0.10443485791959137, 0.23028915200307568, 0.23375265327057496, 0.13241720591319686,
  -0.0691805088646671, -0.017720123073106477, -0.2574345117968635, 0.04659238855867867,
  0.42990885608659246,
];

function median(values: number[]): number {
  const s: number[] = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function mean(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

// All 12 model features of one game. Handles short series (the brief's
// example has 7 daily counts) by splitting weeks at half the length.
function features(g: Game): Feats {
  const d: number[] = g.daily_visits;
  const n: number = d.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const x: number = i;
    const y: number = Math.log(d[i] + 1);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
    syy += y * y;
  }
  const den: number = n * sxx - sx * sx;
  const slope: number = den === 0 ? 0 : (n * sxy - sx * sy) / den;
  const icept: number = n === 0 ? 0 : (sy - slope * sx) / n;
  let ssRes = 0;
  let ssTot = 0;
  const ybar: number = n === 0 ? 0 : sy / n;
  for (let i = 0; i < n; i++) {
    const y: number = Math.log(d[i] + 1);
    const fit: number = icept + slope * i;
    ssRes += (y - fit) * (y - fit);
    ssTot += (y - ybar) * (y - ybar);
  }
  const r2: number = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  const l3m: number = n === 0 ? 0 : median(d.slice(-3));
  const half: number = Math.max(1, Math.floor(n / 2));
  const w1: number = mean(d.slice(0, half));
  const w2: number = mean(d.slice(half));
  let maxJump = 1;
  for (let i = 1; i < n; i++) maxJump = Math.max(maxJump, d[i] / Math.max(1, d[i - 1]));
  const nz: number = d.findIndex((v) => v > 0);
  return {
    slope,
    r2,
    logL3: Math.log(l3m + 1),
    logW2W1: Math.log((w2 + 1) / (w1 + 1)),
    spike: Math.max(...d) / Math.max(1, l3m),
    fav: g.favorites / Math.max(1, g.visits),
    sess: g.avg_session_min,
    logDays: Math.log(Math.max(1, g.days_since_release)),
    logVis: Math.log(g.visits + 1),
    maxJump: Math.log(maxJump),
    nzDays: n - nz,
    last1: Math.log((n === 0 ? 0 : d[n - 1]) + 1),
    l3m,
  };
}

function breakoutProbability(f: Feats): number {
  let z: number = W[0];
  for (let i = 0; i < KEYS.length; i++) {
    const k: string = KEYS[i];
    z += W[i + 1] * ((f[k] - MU[k]) / SD[k]);
  }
  const zc: number = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-zc));
}

// Week kind from the platform as a whole: median slope and median
// week2/week1 ratio across every game in the snapshot (240-340 games, so
// both medians are stable). Thresholds measured on the 12 public practice
// snapshots: no-breakout weeks sit near slope -0.013 / ratio 0.90, quiet
// weeks near 0.000 / 0.98, normal weeks near +0.011 / 1.08, viral weeks
// near +0.035 / 1.30.
function weekKind(games: Game[]): string {
  if (games.length === 0) return 'none';
  const slopes: number[] = [];
  const ratios: number[] = [];
  for (const g of games) {
    const f: Feats = features(g);
    slopes.push(f.slope);
    ratios.push(Math.exp(f.logW2W1));
  }
  const medSlope: number = median(slopes);
  const medRatio: number = median(ratios);
  if (medSlope < -0.008 && medRatio < 0.94) return 'none';
  if (medSlope < 0.005) return 'quiet';
  if (medSlope < 0.022) return 'normal';
  return 'viral';
}

// Projected visits over the next 30 days if the game's recent daily level
// keeps growing at its (discounted) daily rate. Used only as the inclusion
// gate in v2: a pick must project to at least 100,000 total visits.
function projectedTotal(g: Game, f: Feats): number {
  if (f.l3m <= 0) return g.visits;
  let r: number = Math.max(0, Math.min(f.slope, MAX_DAILY_GROWTH));
  r *= 0.3 + 0.7 * f.r2;
  if (Math.exp(f.maxJump) > 3) r *= 0.4;
  let sum = 0;
  let lvl: number = f.l3m;
  for (let i = 0; i < HORIZON_DAYS; i++) {
    lvl *= 1 + r;
    sum += lvl;
  }
  return g.visits + sum;
}

function rank(snapshot: { games?: unknown }): string[] {
  const raw: unknown = snapshot.games;
  if (!Array.isArray(raw)) return [];
  const games: Game[] = raw.filter(
    (g): g is Game =>
      g !== null &&
      typeof g === 'object' &&
      typeof (g as Game).id === 'string' &&
      typeof (g as Game).visits === 'number' &&
      Number.isFinite((g as Game).visits) &&
      typeof (g as Game).favorites === 'number' &&
      typeof (g as Game).avg_session_min === 'number' &&
      typeof (g as Game).days_since_release === 'number' &&
      Array.isArray((g as Game).daily_visits) &&
      (g as Game).daily_visits.every((v) => typeof v === 'number' && Number.isFinite(v)),
  );
  const kind: string = weekKind(games);
  const limit: number = LIST_LEN[kind] ?? 0;
  if (limit === 0) return [];
  const scored: { id: string; p: number; proj: number }[] = [];
  for (const g of games) {
    if (!(g.visits < ELIGIBLE_VISITS)) continue;
    const f: Feats = features(g);
    const proj: number = projectedTotal(g, f);
    if (proj < BREAKOUT_VISITS) continue;
    scored.push({ id: g.id, p: breakoutProbability(f), proj });
  }
  // Deterministic order: probability desc, then projection desc, then id asc.
  scored.sort(
    (a, b) => (b.p - a.p) || (b.proj - a.proj) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
  );
  return scored.slice(0, limit).map((s) => s.id);
}

function main(): void {
  let outId = 'answer';
  let ranked: string[] = [];
  try {
    const files: string[] = readdirSync(INPUT_DIR)
      .filter((f) => f.endsWith('.in'))
      .sort();
    if (files.length > 0) {
      const file: string = files[0];
      outId = file.slice(0, -3);
      let text: string = readFileSync(join(INPUT_DIR, file), 'utf8');
      if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
      const snapshot: unknown = JSON.parse(text);
      if (snapshot !== null && typeof snapshot === 'object') {
        ranked = rank(snapshot as { games?: unknown });
      }
    }
  } catch {
    // Any read/parse failure still yields a valid empty answer below.
    ranked = [];
  }
  try {
    mkdirSync(OUTPUT_DIR, { recursive: true });
    writeFileSync(join(OUTPUT_DIR, `${outId}.out`), JSON.stringify({ ranked }) + '\n', 'utf8');
  } catch {
    // Nothing else can be done; the run ends without an answer file.
  }
}

main();
