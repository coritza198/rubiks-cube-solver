// main.ts — Rubik's Cube solver: Herbert Kociemba's two-phase algorithm,
// implemented from scratch for the make.fun rubiks-cube-solver-01 bounty.
//
// Idea: phase 1 drives the cube into the subgroup G1 = <U, D, R2, F2, L2, B2>
// (all corners/edges oriented, slice edges in the middle layer) with an IDA*
// search guided by BFS pruning tables; phase 2 finishes inside G1. Several
// phase-1 candidates at increasing depths are tried and the shortest total
// solution is kept. The search is budgeted by a fixed node count only, so
// two runs on the same set produce byte-identical output.
//
// Coordinates (all move tables are generated at startup from the quarter
// turns below, nothing is shipped as data):
//   twist  corner orientation, 3^7 = 2187
//   flip   edge orientation,   2^11 = 2048
//   slice  positions of the 4 middle-layer edges, C(12,4) = 495
//   cp     corner permutation, 8! = 40320
//   ep8    permutation of the 8 U/D-layer edges, 8! = 40320
//   sp     permutation of the 4 middle-layer edges, 4! = 24
// Pruning tables (BFS from solved, max of the pair is the heuristic):
//   phase 1: (twist, slice), (flip, slice) and (twist, flip)
//   phase 2: (cp, sp) and (ep8, sp)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ the cube
// Facelet order is Kociemba's: faces U, R, F, D, L, B, nine facelets each.
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; edges UR, UF, UL, UB,
// DR, DF, DL, DB, FR, FL, BL, BR. A quarter turn of face f sends a cubie
// from position P[to] to position `to` and adds the orientation delta D[to]:
//   newCp[to] = cp[P[to]],  newCo[to] = (co[P[to]] + D[to]) % 3
//   newEp[to] = ep[P[to]],  newEo[to] = (eo[P[to]] + D[to]) % 2
const FACES = 'URFDLB';
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// Moves are numbered face * 3 + power (power 0 = 90 deg clockwise, 1 = 180,
// 2 = 90 deg counter-clockwise). Phase 2 may only use U, U2, U', R2, F2,
// D, D2, D', L2, B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN2 = new Uint8Array(18);
for (const m of MOVES2) IN2[m] = 1;
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// After a move of face `last`, these faces may follow: never the same face
// twice, and of an opposite pair only the first order (U then D, never D
// then U, and so on) to avoid commuting duplicates.
function nextMoves(moves) {
  const out = [];
  for (let last = 0; last < 7; last++) {
    const arr = [];
    for (const m of moves) {
      const f = (m / 3) | 0;
      if (last < 6 && (f === last || f === last - 3)) continue;
      arr.push(m);
    }
    out.push(arr);
  }
  return out;
}
const NEXT1 = nextMoves([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
const NEXT2 = nextMoves(MOVES2);

// ------------------------------------------------------- facelet -> cubies
const fl = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fl('U', 9), fl('R', 1), fl('F', 3)], [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)], [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)], [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)], [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET = [
  [fl('U', 6), fl('R', 2)], [fl('U', 8), fl('F', 2)], [fl('U', 4), fl('L', 2)], [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)], [fl('D', 2), fl('F', 8)], [fl('D', 4), fl('L', 8)], [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)], [fl('F', 4), fl('L', 6)], [fl('B', 6), fl('L', 4)], [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

export function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]], c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ------------------------------------------------------------- combinatorics
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK = Array.from({ length: 13 }, () => new Int16Array(6));
for (let n = 0; n <= 12; n++) {
  CNK[n][0] = 1;
  for (let k = 1; k <= 5; k++) CNK[n][k] = (k > n ? 0 : CNK[n - 1][k - 1] + CNK[n - 1][k]);
}

// Lehmer code rank / unrank for a permutation of 0..n-1.
export function permRank(a, n) {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    r = r * (n - i) + c;
  }
  return r;
}
export function unrankPerm(a, idx, n) {
  const rem = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    a[i] = rem[q];
    rem.splice(q, 1);
  }
  return a;
}

const twistRank = (co) => { let r = 0; for (let i = 0; i < 7; i++) r = r * 3 + co[i]; return r; };
const flipRank = (eo) => { let r = 0; for (let i = 0; i < 11; i++) r = r * 2 + eo[i]; return r; };
// Rank of the sorted positions p0<p1<p2<p3 of the slice edges: sum C(pi, i+1).
const sliceRank = (ep) => {
  let r = 0, k = 0;
  for (let j = 0; j < 12; j++) if (ep[j] >= 8) { r += CNK[j][k + 1]; k++; }
  return r;
};
function sliceUnrank(idx, pos) {
  let r = idx;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (CNK[n + 1][k] <= r) n++;
    pos[k - 1] = n;
    r -= CNK[n][k];
  }
  return pos;
}

// ------------------------------------------- composed moves (all 18, by power)
// CPALL[m], COALL[m], EPALL[m], EOALL[m] are the permutation / orientation
// delta of move m, built by composing the quarter turn with itself.
const CPALL = [], COALL = [], EPALL = [], EOALL = [];
for (let f = 0; f < 6; f++) {
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const B = BASIC[f];
  for (let p = 0; p < 3; p++) {
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let to = 0; to < 8; to++) { ncp[to] = cp[B.cp[to]]; nco[to] = (co[B.cp[to]] + B.co[to]) % 3; }
    for (let to = 0; to < 12; to++) { nep[to] = ep[B.ep[to]]; neo[to] = (eo[B.ep[to]] + B.eo[to]) % 2; }
    cp = ncp; co = nco; ep = nep; eo = neo;
    CPALL[f * 3 + p] = cp; COALL[f * 3 + p] = co;
    EPALL[f * 3 + p] = ep; EOALL[f * 3 + p] = eo;
  }
}

// ---------------------------------------------------------------- move tables
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_CP = 40320, N_SP = 24;
let TWIST, FLIP, SLICE, CPM, EPM, SPM; // move tables
let P_TWIST_SLICE, P_FLIP_SLICE, P_TWIST_FLIP, P_CP_SLICE, P_EP_SLICE; // pruning tables

function buildTwistMove() {
  const t = new Int32Array(N_TWIST * 18);
  const co = new Array(8);
  for (let i = 0; i < N_TWIST; i++) {
    let v = i, s = 0;
    for (let k = 6; k >= 0; k--) { co[k] = v % 3; s += co[k]; v = (v / 3) | 0; }
    co[7] = (3 - (s % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const P = CPALL[m], D = COALL[m];
      let r = 0;
      for (let k = 0; k < 7; k++) r = r * 3 + ((co[P[k]] + D[k]) % 3);
      t[i * 18 + m] = r;
    }
  }
  return t;
}
function buildFlipMove() {
  const t = new Int32Array(N_FLIP * 18);
  const eo = new Array(12);
  for (let i = 0; i < N_FLIP; i++) {
    let v = i, s = 0;
    for (let k = 10; k >= 0; k--) { eo[k] = v & 1; s += eo[k]; v >>= 1; }
    eo[11] = s % 2;
    for (let m = 0; m < 18; m++) {
      const P = EPALL[m], D = EOALL[m];
      let r = 0;
      for (let k = 0; k < 11; k++) r = r * 2 + ((eo[P[k]] + D[k]) % 2);
      t[i * 18 + m] = r;
    }
  }
  return t;
}
function buildSliceMove() {
  const t = new Int32Array(N_SLICE * 18);
  const pos = new Array(4), isS = new Array(12);
  for (let i = 0; i < N_SLICE; i++) {
    sliceUnrank(i, pos);
    for (let j = 0; j < 12; j++) isS[j] = false;
    for (const p of pos) isS[p] = true;
    for (let m = 0; m < 18; m++) {
      const P = EPALL[m];
      let r = 0, k = 0;
      for (let j = 0; j < 12; j++) if (isS[P[j]]) { r += CNK[j][k + 1]; k++; }
      t[i * 18 + m] = r;
    }
  }
  return t;
}
function buildCpMove() {
  const t = new Int32Array(N_CP * 18);
  const cp = new Array(8), nc = new Array(8);
  for (let i = 0; i < N_CP; i++) {
    unrankPerm(cp, i, 8);
    for (let m = 0; m < 18; m++) {
      const P = CPALL[m];
      for (let to = 0; to < 8; to++) nc[to] = cp[P[to]];
      t[i * 18 + m] = permRank(nc, 8);
    }
  }
  return t;
}
// Edge tables are only valid for phase-2 moves (only those keep the U/D and
// middle layers separate), so only the MOVES2 columns are filled.
function buildEpMove() {
  const t = new Int32Array(N_CP * 18);
  const e = new Array(12), ne = new Array(12);
  for (let i = 0; i < N_CP; i++) {
    unrankPerm(e, i, 8);
    e[8] = 8; e[9] = 9; e[10] = 10; e[11] = 11;
    for (const m of MOVES2) {
      const P = EPALL[m];
      for (let to = 0; to < 12; to++) ne[to] = e[P[to]];
      t[i * 18 + m] = permRank(ne, 8);
    }
  }
  return t;
}
function buildSpMove() {
  const t = new Int32Array(N_SP * 18);
  const e = new Array(12), ne = new Array(12), s4 = new Array(4);
  for (let i = 0; i < N_SP; i++) {
    unrankPerm(s4, i, 4);
    for (let j = 0; j < 8; j++) e[j] = j;
    for (let k = 0; k < 4; k++) e[8 + k] = 8 + s4[k];
    for (const m of MOVES2) {
      const P = EPALL[m];
      for (let to = 0; to < 12; to++) ne[to] = e[P[to]];
      for (let k = 0; k < 4; k++) s4[k] = ne[8 + k] - 8;
      t[i * 18 + m] = permRank(s4, 4);
    }
  }
  return t;
}

// BFS pruning table over a pair of coordinates: state = a * sizeB + b.
// `moves` is the move list; tabA/tabB are the 18-column move tables.
// The BFS starts at `start` (the goal state): table[s] is then the distance
// from s to the goal. Phase 1's goal has slice = 494 (the slice edges sit at
// positions 8..11, which rank to C(8,1)+C(9,2)+C(10,3)+C(11,4) = 494), so
// its tables start at 494; phase 2's goal is the solved state, start 0.
function bfsPrune(sizeA, sizeB, tabA, tabB, moves, start = 0) {
  const N = sizeA * sizeB;
  const d = new Uint8Array(N).fill(255);
  const q = new Int32Array(N);
  d[start] = 0; q[0] = start;
  let head = 0, tail = 1;
  while (head < tail) {
    const s = q[head++];
    const a = (s / sizeB) | 0, b = s % sizeB;
    const nd = d[s] + 1;
    const baseA = a * 18, baseB = b * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const j = tabA[baseA + m] * sizeB + tabB[baseB + m];
      if (d[j] === 255) { d[j] = nd; q[tail++] = j; }
    }
  }
  return { table: d, reached: tail };
}

export function buildAll() {
  TWIST = buildTwistMove();
  FLIP = buildFlipMove();
  SLICE = buildSliceMove();
  CPM = buildCpMove();
  EPM = buildEpMove();
  SPM = buildSpMove();
  const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  const r1 = bfsPrune(N_TWIST, N_SLICE, TWIST, SLICE, ALL18, N_SLICE - 1);
  const r2 = bfsPrune(N_FLIP, N_SLICE, FLIP, SLICE, ALL18, N_SLICE - 1);
  const rT = bfsPrune(N_TWIST, N_FLIP, TWIST, FLIP, ALL18, 0);
  const r3 = bfsPrune(N_CP, N_SP, CPM, SPM, MOVES2);
  const r4 = bfsPrune(N_CP, N_SP, EPM, SPM, MOVES2);
  P_TWIST_SLICE = r1.table; P_FLIP_SLICE = r2.table; P_TWIST_FLIP = rT.table; P_CP_SLICE = r3.table; P_EP_SLICE = r4.table;
  REACHED.twistSlice = r1.reached; REACHED.flipSlice = r2.reached; REACHED.twistFlip = rT.reached;
  REACHED.cpSlice = r3.reached; REACHED.epSlice = r4.reached;
}

// Test-only introspection (not used by the entry itself).
export const REACHED = { twistSlice: 0, flipSlice: 0, twistFlip: 0, cpSlice: 0, epSlice: 0 };
export function getTables() {
  return { TWIST, FLIP, SLICE, CPM, EPM, SPM, P_TWIST_SLICE, P_FLIP_SLICE, P_TWIST_FLIP, P_CP_SLICE, P_EP_SLICE, CPALL, EPALL };
}

// ------------------------------------------------------------------- search
const NODES_PER_CUBE = 45000000; // fixed node budget per cube (both phases)
const RESCUE_NODES = 9000000;   // fixed budget for the rescue pass
const D1_MAX = 13;             // deepest phase 1 tried
const STOP_AT = 17;            // stop a cube once a solution this short is found
const P2_CAP = 30000;          // most nodes one phase-2 attempt may spend
const LEAF_CAP = 0;            // most phase-1 solutions tried per depth (0 = all)

const path = new Int8Array(32);
let nodes = 0, budget = 0, stop = false, firstOnly = false;
let p2Mark = 0, p2Abort = false; // per-attempt phase-2 node cap
let leavesThisDepth = 0, depthStop = false; // per-depth phase-1 solution cap
let best = null, bestLen = 23;
let EPI = new Int8Array(12);   // the cube's edge permutation (for phase-2 coords)
let CPI = new Int8Array(8);    // the cube's corner permutation (for phase-2 coords)
const TMP_EP = new Int8Array(12), WORK_EP = new Int8Array(12);
const TMP_CP = new Int8Array(8), WORK_CP = new Int8Array(8);

const h1 = (flip, twist, slice) => {
  const a = P_FLIP_SLICE[flip * N_SLICE + slice];
  const b = P_TWIST_SLICE[twist * N_SLICE + slice];
  const c = P_TWIST_FLIP[twist * N_FLIP + flip];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
};
const h2 = (cp, ep, sp) => Math.max(P_CP_SLICE[cp * N_SP + sp], P_EP_SLICE[ep * N_SP + sp]);

function phase2(depth, togo, cp, ep, sp, last) {
  nodes++;
  if (nodes > budget) { stop = true; return false; }
  if (nodes - p2Mark > P2_CAP) { p2Abort = true; return false; }
  if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
  if (P_CP_SLICE[cp * N_SP + sp] > togo) return false;
  if (P_EP_SLICE[ep * N_SP + sp] > togo) return false;
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    if (phase2(depth + 1, togo - 1, CPM[cp * 18 + m], EPM[ep * 18 + m], SPM[sp * 18 + m], (m / 3) | 0)) return true;
    if (stop || p2Abort) return false;
  }
  return false;
}

// A phase-1 solution of length d1 has been found. Replay its moves on the
// corner and edge permutations to get the phase-2 coordinates, then run
// phase 2 for the shortest finish that still beats the best total.
function startPhase2(d1, last) {
  for (let j = 0; j < 12; j++) WORK_EP[j] = EPI[j];
  for (let j = 0; j < 8; j++) WORK_CP[j] = CPI[j];
  for (let i = 0; i < d1; i++) {
    const P = EPALL[path[i]], Q = CPALL[path[i]];
    for (let to = 0; to < 12; to++) TMP_EP[to] = WORK_EP[P[to]];
    for (let to = 0; to < 12; to++) WORK_EP[to] = TMP_EP[to];
    for (let to = 0; to < 8; to++) TMP_CP[to] = WORK_CP[Q[to]];
    for (let to = 0; to < 8; to++) WORK_CP[to] = TMP_CP[to];
  }
  const cp = permRank(WORK_CP, 8);
  const ep8 = permRank(WORK_EP, 8);
  const s4 = [WORK_EP[8] - 8, WORK_EP[9] - 8, WORK_EP[10] - 8, WORK_EP[11] - 8];
  const sp = permRank(s4, 4);
  const d2min = h2(cp, ep8, sp);
  p2Mark = nodes; p2Abort = false;
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, cp, ep8, sp, last)) {
      best = Array.from(path.subarray(0, d1 + d2));
      bestLen = d1 + d2;
      if (firstOnly || bestLen <= STOP_AT) stop = true;
      return;
    }
    if (stop || p2Abort) return;
  }
}

function phase1(depth, togo, flip, twist, slice, last) {
  nodes++;
  if (nodes > budget) { stop = true; return; }
  // Phase-1 lower bound: max of the three pairwise pruning tables, checked
  // one at a time so a prune skips the remaining lookups.
  if (P_TWIST_FLIP[twist * N_FLIP + flip] > togo) return;
  if (P_FLIP_SLICE[flip * N_SLICE + slice] > togo) return;
  if (P_TWIST_SLICE[twist * N_SLICE + slice] > togo) return;
  if (togo === 0) {
    if (depth === 0 || !IN2[path[depth - 1]]) {
      leavesThisDepth++;
      if (LEAF_CAP > 0 && leavesThisDepth > LEAF_CAP) { depthStop = true; return; }
      startPhase2(depth, last);
    }
    return;
  }
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    phase1(depth + 1, togo - 1, FLIP[flip * 18 + m], TWIST[twist * 18 + m], SLICE[slice * 18 + m], (m / 3) | 0);
    if (stop || depthStop) return;
  }
}

export function solveCube(cube) {
  const flip = flipRank(cube.eo), twist = twistRank(cube.co);
  const slice = sliceRank(cube.ep);
  for (let j = 0; j < 12; j++) EPI[j] = cube.ep[j];
  for (let j = 0; j < 8; j++) CPI[j] = cube.cp[j];
  const run = (b, first) => {
    nodes = 0; budget = b; stop = false; firstOnly = first;
    best = null; bestLen = 23;
    const d1min = h1(flip, twist, slice);
    for (let d1 = d1min; d1 <= D1_MAX && d1 < bestLen && !stop; d1++) {
      leavesThisDepth = 0; depthStop = false;
      phase1(0, d1, flip, twist, slice, 6);
    }
    return best;
  };
  let moves = run(NODES_PER_CUBE, false);
  if (moves === null) moves = run(RESCUE_NODES, true); // first solution, larger budget
  return moves;
}

// ------------------------------------------------------- verify + main flow
const QCP = new Int8Array(8), QCO = new Int8Array(8), QEP = new Int8Array(12), QEO = new Int8Array(12);
function applyQuarter(cp, co, ep, eo, f) {
  const B = BASIC[f];
  for (let to = 0; to < 8; to++) { QCP[to] = cp[B.cp[to]]; QCO[to] = (co[B.cp[to]] + B.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { QEP[to] = ep[B.ep[to]]; QEO[to] = (eo[B.ep[to]] + B.eo[to]) % 2; }
  for (let to = 0; to < 8; to++) { cp[to] = QCP[to]; co[to] = QCO[to]; }
  for (let to = 0; to < 12; to++) { ep[to] = QEP[to]; eo[to] = QEO[to]; }
}
export function verifySolved(cube, moves) {
  const cp = cube.cp.slice(), co = cube.co.slice(), ep = cube.ep.slice(), eo = cube.eo.slice();
  for (const m of moves) for (let t = 0; t <= m % 3; t++) applyQuarter(cp, co, ep, eo, (m / 3) | 0);
  for (let i = 0; i < 8; i++) if (cp[i] !== i || co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (ep[i] !== i || eo[i] !== 0) return false;
  return true;
}

function main() {
  buildAll();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    let moves = solveCube(cube);
    if (moves !== null && !verifySolved(cube, moves)) moves = null;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), (moves === null ? '' : moves.map(moveName).join(' ')) + '\n');
  }
}

const isMain = !!process.argv[1] && process.argv[1].endsWith('main.ts');
if (isMain) main();
