// Undervisited Radar: rank the next Roblox breakout — v1.
//
// Reads the single snapshot file in MAKEFUN_INPUT_DIR (default /input),
// writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (defaults /output).
// Node 22, standard library only, fully deterministic (no randomness, no clock,
// no network). A crash must never lose the case, so every failure path still
// writes a valid (possibly empty) answer and exits 0.
//
// v1 model — exponential projection:
//   * eligible = visits < 25,000.
//   * per-game daily growth r = slope of log(daily+1) over the 14 days, clipped
//     to [0, 0.20], discounted by the log-linear fit quality (R^2) and halved
//     when one day jumps >3x the day before (a single spike fades within days).
//   * projected 30-day visits = median(last 3 days) grown at r for 30 days.
//   * keep games whose visits + projection reach 100,000, ranked by projection.
//   * list length follows the week kind, read off the whole platform: the
//     median per-game slope and median week2/week1 ratio separate the four
//     simulated week kinds (no-breakout weeks drift down, quiet weeks are
//     flat, normal weeks rise a little, viral weeks rise a lot). A no-breakout
//     week answers with an empty list: any pick there scores 0, an empty list
//     scores 1. Short lists in quiet weeks: with only 2-4 breakouts, extra
//     picks dilute the score more than they can add.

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
  l3m: number;
  maxJump: number;
  logW2W1: number;
}

function median(values: number[]): number {
  const s: number[] = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function mean(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

// Log-linear trend of one game's 14 daily counts, with fit quality and the
// largest single-day jump (spike detector). Handles short series (the brief's
// example has 7 days) by splitting at half the length.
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
  return { slope, r2, l3m, maxJump, logW2W1: Math.log((w2 + 1) / (w1 + 1)) };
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
// keeps growing at its (discounted) daily rate.
function projectedTotal(g: Game, f: Feats): number {
  if (f.l3m <= 0) return g.visits;
  let r: number = Math.max(0, Math.min(f.slope, MAX_DAILY_GROWTH));
  r *= 0.3 + 0.7 * f.r2;
  if (f.maxJump > 3) r *= 0.4;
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
      Array.isArray((g as Game).daily_visits) &&
      (g as Game).daily_visits.every((v) => typeof v === 'number' && Number.isFinite(v)),
  );
  const kind: string = weekKind(games);
  const limit: number = LIST_LEN[kind] ?? 0;
  if (limit === 0) return [];
  const scored: { id: string; proj: number }[] = [];
  for (const g of games) {
    if (!(g.visits < ELIGIBLE_VISITS)) continue;
    const proj: number = projectedTotal(g, features(g));
    if (proj >= BREAKOUT_VISITS) scored.push({ id: g.id, proj });
  }
  // Deterministic order: projection desc, then id asc as tie-break.
  scored.sort((a, b) => (b.proj - a.proj) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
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
