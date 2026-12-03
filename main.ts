// Nonogram solver: exact DP line solving + incremental propagation +
// single-cell probing + depth-first search, with a global work budget
// shared by the whole set and adaptive probing (when a puzzle's root probe
// settles almost nothing, deeper nodes skip probing and just branch, so the
// budget is spent on search instead of useless trials).
// Written from scratch in this session. Cell states: 0 unknown, 1 filled,
// 2 empty. Deterministic: no clock, no environment input, fixed iteration
// order; work is bounded by counters only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (deterministic counters, never the clock). At roughly
// 30 microseconds a line solve end to end, the global budget is about
// 20 seconds of work for the whole set, leaving room for a harder final
// set and a slower machine inside the 60 second wall. Per-puzzle caps are
// tiered by size: the 40-50 puzzles are the ones probing can actually
// crack, so they get the most; the 60-70 puzzles burn budget without
// solving on every draw tried, so they get a small share.
const MAX_LINE_SOLVES_GLOBAL = 700000;
const MAX_LINE_SOLVES_SMALL = 30000;
const MAX_LINE_SOLVES_MID = 300000;
const MAX_LINE_SOLVES_BIG = 100000;
const MAX_NODES_PER_PUZZLE = 1000000;

function parsePuzzle(text) {
  const raw = text.split('\n');
  while (raw.length > 0 && raw[raw.length - 1].trim() === '') raw.pop();
  const [width, height] = raw[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(raw[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(raw[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// Scratch workspace reused across line solves to avoid allocation churn.
class LineWork {
  constructor(maxLen, maxBlocks) {
    this.prefF = new Int32Array(maxLen + 1);
    this.prefE = new Int32Array(maxLen + 1);
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
  }
}

// Solve one line exactly: write the cells every consistent placement agrees
// on into `out`. Returns false when no placement fits the known cells.
function solveLine(line, clue, out, wk) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const prefF = wk.prefF;
  const prefE = wk.prefE;
  const fwd = wk.fwd;
  const bwd = wk.bwd;
  const canEmpty = wk.canEmpty;
  const fillMark = wk.fillMark;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // fwd[j*W+i]: first j blocks fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0; // j blocks cannot fit in zero cells
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && prefE[i] - prefE[s] === 0) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  // bwd[j*W+i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0; // blocks j.. cannot fit in zero cells
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fj = j * W;
    const bj = j * W;
    for (let c = 0; c < L; c++) {
      if (fwd[fj + c] === 1 && bwd[bj + c + 1] === 1) canEmpty[c] = 1;
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const fj = j * W;
    const nj = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[fj + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[nj + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canF = run > 0;
    const canE = canEmpty[c] === 1;
    if (!canF && !canE) return false;
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    if (line[c] === EMPTY) { out[c] = EMPTY; continue; }
    out[c] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return true;
}

class Solver {
  constructor(puzzle, budget, maxLineSolves) {
    this.p = puzzle;
    this.budget = budget; // shared {used} line-solve counter for the set
    this.maxLineSolves = maxLineSolves;
    this.W = puzzle.width;
    this.H = puzzle.height;
    const maxLen = Math.max(this.W, this.H);
    let maxBlocks = 0;
    for (const c of puzzle.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of puzzle.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.wk = new LineWork(maxLen, maxBlocks);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.lineSolves = 0;
    this.nodes = 0;
    this.aborted = false;
    this.probeProductive = true;
  }

  spendLineSolve() {
    this.lineSolves++;
    this.budget.used++;
    return this.lineSolves > this.maxLineSolves || this.budget.used > MAX_LINE_SOLVES_GLOBAL;
  }

  // Propagate to a fixed point, starting from the dirty lines given
  // (all of them by default). Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(grid, dirtyRows = null, dirtyCols = null) {
    const W = this.W;
    const H = this.H;
    const { rows, cols } = this.p;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.spendLineSolve()) { this.aborted = true; return 'stuck'; }
        if (!solveLine(this.rowBuf, rows[y], this.rowOut, this.wk)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.spendLineSolve()) { this.aborted = true; return 'stuck'; }
        if (!solveLine(this.colBuf, cols[x], this.colOut, this.wk)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const W = this.W;
    const H = this.H;
    const { rows, cols } = this.p;
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  // One cell set, propagated on a copy: {grid, status}.
  trial(grid, cell, value) {
    const W = this.W;
    const H = this.H;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Probing on `grid` (changed in place): line solving, then every unknown
  // cell tried both ways; a value that contradicts is ruled out, and the
  // cells both trials agree on are set; repeats until a full pass moves
  // nothing. Returns {status, grid}: when a trial solves the puzzle, its
  // grid is returned in `grid`.
  probe(grid) {
    let r = this.propagate(grid);
    if (r !== 'stuck' || this.aborted) return { status: r, grid: null };
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.aborted) return { status: 'stuck', grid: null };
        const a = this.trial(grid, cell, FILLED);
        if (this.aborted) return { status: 'stuck', grid: null };
        if (a.status === 'solved') return { status: 'solved', grid: a.grid };
        const b = this.trial(grid, cell, EMPTY);
        if (this.aborted) return { status: 'stuck', grid: null };
        if (b.status === 'solved' && a.status === 'contradiction') return { status: 'solved', grid: b.grid };
        if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', grid: null };
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            r = this.propagate(grid);
            if (this.aborted) return { status: 'stuck', grid: null };
            if (r !== 'stuck') return { status: r, grid: null };
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', grid: null };
  }

  // The unknown cell to branch on: the first unknown cell of the line
  // (row or column) with the fewest unknown cells.
  branchCell(grid) {
    const W = this.W;
    const H = this.H;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  dfs(grid, depth) {
    if (this.aborted) return null;
    if (++this.nodes > MAX_NODES_PER_PUZZLE) { this.aborted = true; return null; }
    if (depth <= 1 || this.probeProductive) {
      const before = depth === 0 ? this.countUnknown(grid) : -1;
      const probe = this.probe(grid);
      if (this.aborted) return null;
      if (probe.status === 'solved') return probe.grid ?? grid;
      if (probe.status === 'contradiction') return null;
      if (depth === 0) {
        const settled = before - this.countUnknown(grid);
        this.probeProductive = settled >= Math.max(10, (grid.length * 0.01) | 0);
      }
    } else {
      const status = this.propagate(grid);
      if (this.aborted) return null;
      if (status === 'solved') return grid;
      if (status === 'contradiction') return null;
    }
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, depth + 1);
      if (r !== null) return r;
      if (this.aborted) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const solved = this.dfs(grid, 0);
    return { grid: solved ?? grid, solved: solved !== null, nodes: this.nodes, lineSolves: this.lineSolves, aborted: this.aborted };
  }
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const budget = { used: 0 };
  for (const id of readdirSync(I).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    let grid;
    if (budget.used > MAX_LINE_SOLVES_GLOBAL) {
      grid = new Int8Array(puzzle.width * puzzle.height);
    } else {
      const cells = puzzle.width * puzzle.height;
      const cap = cells <= 900 ? MAX_LINE_SOLVES_SMALL
        : cells <= 2500 ? MAX_LINE_SOLVES_MID : MAX_LINE_SOLVES_BIG;
      const solver = new Solver(puzzle, budget, cap);
      grid = solver.solve().grid;
    }
    const lines = [];
    for (let y = 0; y < puzzle.height; y++) {
      let s = '';
      for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
