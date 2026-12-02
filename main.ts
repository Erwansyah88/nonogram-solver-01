// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Reads every /input/<id>/puzzle.txt (width, height, then one clue line per row
// top to bottom and one per column left to right; "0" is an empty clue) and
// writes /output/<id>/solution.txt: one line per row, '#' filled, '.' empty.
//
// Method:
//   1. Exact line solving. For each row and column, a forward/backward
//      placement DP finds every cell forced by the line's clues, and counts
//      how many consistent placements each cell appears in.
//   2. Propagation. Forced cells are applied until no line changes anything.
//   3. Probing. On the most constrained line, each unknown cell is tried
//      both ways; a trial that contradicts proves the opposite value.
//   4. Search. When probing stalls, branch on the line with the fewest
//      consistent placements and the cell whose filled/empty split is most
//      even, then recurse with propagation at every node.
// All work is budgeted by node and trial counts, never by the wall clock, so
// two runs write the same bytes. Standard library only, no network, no clock,
// no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Placement counts are capped so the doubles never overflow; the cap only
// feeds the branching heuristic, never the exact forced-cell logic.
const COUNT_CAP = 1e15;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) {
    const clue = lines[1 + r].split(/\s+/).map(Number);
    rows.push(clue.length === 1 && clue[0] === 0 ? [] : clue);
  }
  for (let c = 0; c < width; c++) {
    const clue = lines[1 + height + c].split(/\s+/).map(Number);
    cols.push(clue.length === 1 && clue[0] === 0 ? [] : clue);
  }
  return { width, height, rows, cols };
}

// Scratch buffers reused by every line solve of one puzzle, so propagation
// never allocates per line. stride = maxN + 1; tables are (maxK + 1) rows.
interface Scratch {
  stride: number;
  pref: Uint8Array;
  suff: Uint8Array;
  countPref: Float64Array;
  countSuff: Float64Array;
  emptyPrefix: Int32Array;
  filledPrefix: Int32Array;
  lineBuf: Int8Array;
  forcedBuf: Int8Array;
  fillBuf: Float64Array;
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const stride = maxN + 1;
  const size = (maxK + 1) * stride;
  return {
    stride,
    pref: new Uint8Array(size),
    suff: new Uint8Array(size),
    countPref: new Float64Array(size),
    countSuff: new Float64Array(size),
    emptyPrefix: new Int32Array(maxN + 1),
    filledPrefix: new Int32Array(maxN + 1),
    lineBuf: new Int8Array(maxN),
    forcedBuf: new Int8Array(maxN),
    fillBuf: new Float64Array(maxN),
  };
}

interface LineResult {
  ok: boolean; // false when no placement satisfies the line at all
  placements: number; // consistent placements of this line (capped)
  forced: Int8Array; // length n; UNKNOWN where the line forces nothing
  fillCount: Float64Array; // length n; placements with the cell filled
}

// Exact line solve. pref[i][j]: blocks 0..i-1 fit inside the first j cells,
// covering every filled cell already known there. suff[i][j]: blocks i..k-1
// fit inside cells [j..n), covering every filled cell already known there.
// countPref/countSuff count the same placements, for branching.
function lineForced(s: Scratch, cells: Int8Array, clue: number[]): LineResult {
  const n = cells.length;
  const k = clue.length;
  const stride = s.stride;
  const { pref, suff, countPref, countSuff, emptyPrefix, filledPrefix } = s;
  const forced = s.forcedBuf.subarray(0, n);
  const fillCount = s.fillBuf.subarray(0, n);
  forced.fill(UNKNOWN);
  fillCount.fill(0);
  for (let x = 0; x < n; x++) {
    emptyPrefix[x + 1] = emptyPrefix[x] + (cells[x] === EMPTY ? 1 : 0);
    filledPrefix[x + 1] = filledPrefix[x] + (cells[x] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPrefix[b] - emptyPrefix[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledPrefix[b] - filledPrefix[a] === 0;

  for (let j = 0; j <= n; j++) {
    pref[j] = noFilled(0, j) ? 1 : 0;
    countPref[j] = noFilled(0, j) ? 1 : 0;
  }
  for (let i = 1; i <= k; i++) {
    const len = clue[i - 1];
    const row = i * stride;
    const prev = (i - 1) * stride;
    for (let j = 0; j <= n; j++) {
      let ok = false;
      let count = 0;
      if (j > 0 && cells[j - 1] !== FILLED && pref[row + j - 1]) {
        ok = true;
        count += countPref[row + j - 1];
      }
      if (j >= len && noEmpty(j - len, j)) {
        const st = j - len;
        if (st === 0) {
          if (pref[prev]) {
            ok = true;
            count += countPref[prev];
          }
        } else if (cells[st - 1] !== FILLED && pref[prev + st - 1]) {
          ok = true;
          count += countPref[prev + st - 1];
        }
      }
      pref[row + j] = ok ? 1 : 0;
      countPref[row + j] = count > COUNT_CAP ? COUNT_CAP : count;
    }
  }

  for (let j = 0; j <= n; j++) {
    suff[k * stride + j] = noFilled(j, n) ? 1 : 0;
    countSuff[k * stride + j] = noFilled(j, n) ? 1 : 0;
  }
  for (let i = k - 1; i >= 0; i--) {
    const len = clue[i];
    const row = i * stride;
    const next = (i + 1) * stride;
    for (let j = n; j >= 0; j--) {
      let ok = false;
      let count = 0;
      if (j < n && cells[j] !== FILLED && suff[row + j + 1]) {
        ok = true;
        count += countSuff[row + j + 1];
      }
      if (j + len <= n && noEmpty(j, j + len)) {
        const e = j + len;
        if (e === n) {
          if (suff[next + n]) {
            ok = true;
            count += countSuff[next + n];
          }
        } else if (cells[e] !== FILLED && suff[next + e + 1]) {
          ok = true;
          count += countSuff[next + e + 1];
        }
      }
      suff[row + j] = ok ? 1 : 0;
      countSuff[row + j] = count > COUNT_CAP ? COUNT_CAP : count;
    }
  }

  const placements = countPref[k * stride + n];
  if (!pref[k * stride + n]) return { ok: false, placements: 0, forced, fillCount };

  for (let x = 0; x < n; x++) {
    if (cells[x] !== UNKNOWN) {
      fillCount[x] = cells[x] === FILLED ? placements : 0;
      continue;
    }
    let emptyPossible = false;
    for (let i = 0; i <= k; i++) {
      if (pref[i * stride + x] && suff[i * stride + x + 1]) {
        emptyPossible = true;
        break;
      }
    }
    let filledPossible = false;
    let filledCount = 0;
    for (let i = 0; i < k; i++) {
      const len = clue[i];
      const sMin = Math.max(0, x - len + 1);
      const sMax = Math.min(x, n - len);
      for (let st = sMin; st <= sMax; st++) {
        if (!noEmpty(st, st + len)) continue;
        const before =
          st === 0 ? countPref[i * stride] : cells[st - 1] !== FILLED ? countPref[i * stride + st - 1] : 0;
        if (!before) continue;
        const e = st + len;
        const after =
          e === n ? countSuff[(i + 1) * stride + n] : cells[e] !== FILLED ? countSuff[(i + 1) * stride + e + 1] : 0;
        if (!after) continue;
        filledPossible = true;
        filledCount += before * after;
        if (filledCount > COUNT_CAP) filledCount = COUNT_CAP;
      }
    }
    fillCount[x] = filledCount;
    if (filledPossible && !emptyPossible) forced[x] = FILLED;
    else if (emptyPossible && !filledPossible) forced[x] = EMPTY;
    else if (!filledPossible && !emptyPossible) {
      return { ok: false, placements: 0, forced, fillCount };
    }
  }
  return { ok: true, placements, forced, fillCount };
}

// Propagate forced cells until no line changes anything. When seedRow and
// seedCol name one changed cell, only its row and column start queued: the
// grid is already at a fixed point everywhere else. Returns false on
// contradiction.
function propagate(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
  seedRow = -1,
  seedCol = -1,
): boolean {
  const rowQueue: number[] = [];
  const colQueue: number[] = [];
  const rowInQueue = new Uint8Array(height);
  const colInQueue = new Uint8Array(width);
  const seed = (r: number, c: number): void => {
    if (!rowInQueue[r]) {
      rowQueue.push(r);
      rowInQueue[r] = 1;
    }
    if (!colInQueue[c]) {
      colQueue.push(c);
      colInQueue[c] = 1;
    }
  };
  if (seedRow >= 0 && seedCol >= 0) {
    seed(seedRow, seedCol);
  } else {
    for (let r = 0; r < height; r++) seed(r, 0);
    for (let c = 0; c < width; c++) seed(0, c);
  }
  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const r = rowQueue.pop() as number;
      rowInQueue[r] = 0;
      for (let c = 0; c < width; c++) s.lineBuf[c] = grid[r * width + c];
      const line = s.lineBuf.subarray(0, width);
      const { forced, ok } = lineForced(s, line, rows[r]);
      if (!ok) return false;
      for (let c = 0; c < width; c++) {
        if (forced[c] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
          grid[r * width + c] = forced[c];
          if (!colInQueue[c]) {
            colQueue.push(c);
            colInQueue[c] = 1;
          }
        }
      }
    }
    while (colQueue.length > 0) {
      const c = colQueue.pop() as number;
      colInQueue[c] = 0;
      for (let r = 0; r < height; r++) s.lineBuf[r] = grid[r * width + c];
      const line = s.lineBuf.subarray(0, height);
      const { forced, ok } = lineForced(s, line, cols[c]);
      if (!ok) return false;
      for (let r = 0; r < height; r++) {
        if (forced[r] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
          grid[r * width + c] = forced[r];
          if (!rowInQueue[r]) {
            rowQueue.push(r);
            rowInQueue[r] = 1;
          }
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

interface LinePick {
  isRow: boolean;
  index: number;
  placements: number;
}

// Among the 8 lines with the fewest unknown cells, find the one with the
// fewest consistent placements. Returns null when no line has unknowns.
function mostConstrainedLine(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
): LinePick | null {
  const candidates: { unknown: number; isRow: boolean; index: number }[] = [];
  const considerCandidate = (unknown: number, isRow: boolean, index: number): void => {
    if (unknown === 0) return;
    candidates.push({ unknown, isRow, index });
    candidates.sort((a, b) => a.unknown - b.unknown);
    if (candidates.length > 8) candidates.length = 8;
  };
  for (let r = 0; r < height; r++) {
    let unknown = 0;
    for (let c = 0; c < width; c++) if (grid[r * width + c] === UNKNOWN) unknown++;
    considerCandidate(unknown, true, r);
  }
  for (let c = 0; c < width; c++) {
    let unknown = 0;
    for (let r = 0; r < height; r++) if (grid[r * width + c] === UNKNOWN) unknown++;
    considerCandidate(unknown, false, c);
  }
  if (candidates.length === 0) return null;
  let best: LinePick | null = null;
  for (const cand of candidates) {
    let cells: Int8Array;
    let clue: number[];
    if (cand.isRow) {
      for (let c = 0; c < width; c++) s.lineBuf[c] = grid[cand.index * width + c];
      cells = s.lineBuf.subarray(0, width);
      clue = rows[cand.index];
    } else {
      for (let r = 0; r < height; r++) s.lineBuf[r] = grid[r * width + cand.index];
      cells = s.lineBuf.subarray(0, height);
      clue = cols[cand.index];
    }
    const { ok, placements } = lineForced(s, cells, clue);
    if (!ok) return { isRow: cand.isRow, index: cand.index, placements: 0 };
    if (placements <= 1) continue;
    if (best === null || placements < best.placements) {
      best = { isRow: cand.isRow, index: cand.index, placements };
    }
  }
  return best;
}

interface Branch {
  index: number;
  firstValue: number; // the likelier value, tried first
}

// Branch on the most constrained line's unknown cell whose filled share is
// closest to one half. Ties keep the earliest cell, so the choice is
// deterministic.
function pickBranch(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
): Branch | null {
  const pick = mostConstrainedLine(s, grid, width, height, rows, cols);
  if (pick === null) return null;
  let cells: Int8Array;
  let clue: number[];
  let toIndex: (pos: number) => number;
  if (pick.isRow) {
    for (let c = 0; c < width; c++) s.lineBuf[c] = grid[pick.index * width + c];
    cells = s.lineBuf.subarray(0, width);
    clue = rows[pick.index];
    toIndex = (p) => pick.index * width + p;
  } else {
    for (let r = 0; r < height; r++) s.lineBuf[r] = grid[r * width + pick.index];
    cells = s.lineBuf.subarray(0, height);
    clue = cols[pick.index];
    toIndex = (p) => p * width + pick.index;
  }
  const { placements, fillCount } = lineForced(s, cells, clue);
  let bestBalance = Infinity;
  let bestIndex = -1;
  let bestFirst = FILLED;
  for (let p = 0; p < cells.length; p++) {
    if (cells[p] !== UNKNOWN) continue;
    const frac = fillCount[p] / placements;
    const balance = Math.abs(frac - 0.5);
    if (balance < bestBalance) {
      bestBalance = balance;
      bestIndex = toIndex(p);
      bestFirst = frac >= 0.5 ? FILLED : EMPTY;
    }
  }
  return bestIndex < 0 ? null : { index: bestIndex, firstValue: bestFirst };
}

interface Budget {
  nodes: number;
  nodeLimit: number;
  trials: number; // trial propagations spent on probing
  trialLimit: number;
  // Deterministic work caps, never clock-based.
}

// One probing round on the most constrained line: try both values of each
// unknown cell, in order of most balanced filled share first; a trial that
// contradicts proves the opposite value. All forced cells found in the round
// are applied at once (each is an independent consequence of the grid), then
// the grid is propagated once. Returns 'progress' when at least one cell was
// forced, 'stalled' when nothing was learned, 'contradiction' when the grid
// cannot be satisfied, 'solved' when no unknown cell is left.
function probeRound(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
  budget: Budget,
): 'progress' | 'stalled' | 'contradiction' | 'solved' {
  const pick = mostConstrainedLine(s, grid, width, height, rows, cols);
  if (pick === null) return 'solved';
  let cells: Int8Array;
  let clue: number[];
  if (pick.isRow) {
    for (let c = 0; c < width; c++) s.lineBuf[c] = grid[pick.index * width + c];
    cells = s.lineBuf.subarray(0, width);
    clue = rows[pick.index];
  } else {
    for (let r = 0; r < height; r++) s.lineBuf[r] = grid[r * width + pick.index];
    cells = s.lineBuf.subarray(0, height);
    clue = cols[pick.index];
  }
  const { placements, fillCount } = lineForced(s, cells, clue);
  const positions: number[] = [];
  for (let p = 0; p < cells.length; p++) if (cells[p] === UNKNOWN) positions.push(p);
  positions.sort(
    (a, b) =>
      Math.abs(fillCount[a] / placements - 0.5) - Math.abs(fillCount[b] / placements - 0.5),
  );
  const trial = new Int8Array(grid.length);
  const forcedCells: { index: number; value: number }[] = [];
  for (const p of positions) {
    const index = pick.isRow ? pick.index * width + p : p * width + pick.index;
    if (budget.trials >= budget.trialLimit) break;
    trial.set(grid);
    trial[index] = FILLED;
    budget.trials++;
    if (!propagate(s, trial, width, height, rows, cols, Math.floor(index / width), index % width)) {
      forcedCells.push({ index, value: EMPTY });
      continue;
    }
    if (budget.trials >= budget.trialLimit) break;
    trial.set(grid);
    trial[index] = EMPTY;
    budget.trials++;
    if (!propagate(s, trial, width, height, rows, cols, Math.floor(index / width), index % width)) {
      forcedCells.push({ index, value: FILLED });
    }
  }
  if (forcedCells.length === 0) return 'stalled';
  for (const { index, value } of forcedCells) grid[index] = value;
  if (!propagate(s, grid, width, height, rows, cols)) return 'contradiction';
  return 'progress';
}


// Global probing (kit-style): every unknown cell is tried both ways on a
// copy. A value that contradicts proves the other value, and the whole
// propagated trial grid is adopted; when neither contradicts, every cell
// both trials agree on is forced. Passes repeat until one moves nothing.
// This is what cracks medium puzzles the single-line probe cannot:
// several passes collapse practice i005's 1,874 unknowns to ~26 (about
// 14,500 trials), after which the search finishes in a handful of nodes.
// Only run at the search root, and only for small/medium puzzles: on the
// 60-70 tier the same passes gain ~1 cell, so they are skipped there.
function probeGlobal(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
  budget: Budget,
): 'progress' | 'stalled' | 'contradiction' | 'solved' {
  const trialA = new Int8Array(grid.length);
  const trialB = new Int8Array(grid.length);
  let anyProgress = false;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.trials >= budget.trialLimit) return anyProgress ? 'progress' : 'stalled';
      const r = Math.floor(cell / width);
      const c = cell % width;
      trialA.set(grid);
      trialA[cell] = FILLED;
      budget.trials++;
      const okA = propagate(s, trialA, width, height, rows, cols, r, c);
      if (okA && isSolved(trialA)) {
        grid.set(trialA);
        return 'solved';
      }
      if (budget.trials >= budget.trialLimit) return anyProgress ? 'progress' : 'stalled';
      trialB.set(grid);
      trialB[cell] = EMPTY;
      budget.trials++;
      const okB = propagate(s, trialB, width, height, rows, cols, r, c);
      if (okB && isSolved(trialB)) {
        grid.set(trialB);
        return 'solved';
      }
      if (!okA && !okB) return 'contradiction';
      if (!okA) {
        grid.set(trialB);
        moved = true;
        anyProgress = true;
        if (isSolved(grid)) return 'solved';
        continue;
      }
      if (!okB) {
        grid.set(trialA);
        moved = true;
        anyProgress = true;
        if (isSolved(grid)) return 'solved';
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
          grid[i] = trialA[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        anyProgress = true;
        if (!propagate(s, grid, width, height, rows, cols)) return 'contradiction';
        if (isSolved(grid)) return 'solved';
      }
    }
    if (!moved) break;
  }
  return anyProgress ? 'progress' : 'stalled';
}

// Depth-first search: propagate, probe, then branch.
function search(
  s: Scratch,
  grid: Int8Array,
  width: number,
  height: number,
  rows: number[][],
  cols: number[][],
  budget: Budget,
  seedRow = -1,
  seedCol = -1,
  depth = 0,
): boolean {
  if (!propagate(s, grid, width, height, rows, cols, seedRow, seedCol)) return false;
  if (isSolved(grid)) return true;
  if (depth === 0 && width * height <= 2500) {
    const gp = probeGlobal(s, grid, width, height, rows, cols, budget);
    if (gp === 'contradiction') return false;
    if (gp === 'solved') return true;
  }
  while (budget.trials < budget.trialLimit) {
    const res = probeRound(s, grid, width, height, rows, cols, budget);
    if (res === 'contradiction') return false;
    if (res === 'solved') return true;
    if (res === 'stalled') break;
    if (isSolved(grid)) return true;
  }
  if (isSolved(grid)) return true;
  if (budget.nodes >= budget.nodeLimit) return false;
  budget.nodes++;
  const branch = pickBranch(s, grid, width, height, rows, cols);
  if (branch === null) return true;
  const saved = Int8Array.from(grid);
  const second = branch.firstValue === FILLED ? EMPTY : FILLED;
  const br = Math.floor(branch.index / width);
  const bc = branch.index % width;
  for (const value of [branch.firstValue, second]) {
    grid.set(saved);
    grid[branch.index] = value;
    if (search(s, grid, width, height, rows, cols, budget, br, bc, depth + 1)) return true;
    if (budget.nodes >= budget.nodeLimit && budget.trials >= budget.trialLimit) {
      grid.set(saved);
      return false;
    }
  }
  grid.set(saved);
  return false;
}

function solvePuzzle(puzzle: Puzzle, stats: { nodes: number; trials: number }): Int8Array {
  const { width, height, rows, cols } = puzzle;
  const maxN = Math.max(width, height);
  const maxK = Math.max(
    ...rows.map((clue) => clue.length),
    ...cols.map((clue) => clue.length),
  );
  const s = makeScratch(maxN, maxK);
  const grid = new Int8Array(width * height);
  const cells = width * height;
  // Work budgets are tiered by size, and deterministic (node/trial counts,
  // never the clock). Small puzzles need almost nothing. The medium tier
  // (40-50 a side) gets a large trial budget because the root global probe
  // needs ~14,500 trials to collapse a hard one (practice i005: 1,874
  // unknowns to ~26 over several passes), after which the search finishes
  // in a handful of nodes. The 60-70 tier gets only a small lottery
  // budget: propagation leaves ~4,024 of 4,026 cells unknown there, the
  // kit's own search fails it too, and 300,000 nodes / 300,000 trials did
  // not solve practice i007 in 280 s — so four of them at full budget would
  // blow the 60 s wall for no expected gain. A small budget still catches
  // an unusually easy draw. Measured full-set total on this VM: ~15 s.
  const big = cells > 2500;
  const budget: Budget = {
    nodes: 0,
    nodeLimit: big ? 500 : cells <= 800 ? 150 + cells : 3000,
    trials: 0,
    trialLimit: big ? 500 : cells <= 800 ? 4000 : 25000,
  };
  const solved = search(s, grid, width, height, rows, cols, budget);
  stats.nodes += budget.nodes;
  stats.trials += budget.trials;
  if (!solved) {
    // Fallback: keep whatever propagation found and fill the rest empty.
    // The grid stays in the stated format, so the instance counts as
    // answered even when it earns 0 points.
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
  }
  return grid;
}

function gridToText(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let r = 0; r < height; r++) {
    let line = '';
    for (let c = 0; c < width; c++) {
      line += grid[r * width + c] === FILLED ? '#' : '.';
    }
    lines.push(line);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const stats = { nodes: 0, trials: 0 };
    const grid = solvePuzzle(puzzle, stats);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), gridToText(grid, puzzle.width, puzzle.height));
  }
}

main();
