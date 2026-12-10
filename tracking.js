// tracking.js — turns MediaPipe pose landmarks into per-segment transforms for the anatomy model.
// Pure maths: no DOM, no three.js. Matrices are 4x4 ROW-major arrays (use Matrix4.set(...m) in three.js).
//
// Conventions
//  * Model space: metres, y up, model faces +z, "_l" structures at +x (the person's left).
//  * World space (what the ortho camera sees): y in [-1,1], x in [-aspect,aspect], y up.
//  * Pose landmarks are normalised to the VIDEO frame. The <video> is shown with object-fit:cover,
//    so landmarks must go through the same crop (see makeView / lmToWorld) or the overlay drifts.

const TWO_PI = Math.PI * 2;
export const POSE = { EYE_L: 2, EYE_R: 5, EAR_L: 7, EAR_R: 8, SH_L: 11, SH_R: 12, EL_L: 13, EL_R: 14,
  WR_L: 15, WR_R: 16, PINKY_L: 17, PINKY_R: 18, INDEX_L: 19, INDEX_R: 20,
  HIP_L: 23, HIP_R: 24, KN_L: 25, KN_R: 26, AN_L: 27, AN_R: 28 };
export const POSE_LINES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[15,19],[15,17],[16,20],[16,18],[2,5],[7,8]];

const VIS = 0.35;                                   // minimum landmark visibility to trust a joint
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = a => { a = (a + Math.PI) % TWO_PI; if (a < 0) a += TWO_PI; return a - Math.PI; };
const mix = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const len = a => Math.hypot(a[0], a[1]);
const ang = a => Math.atan2(a[1], a[0]);
const ramp = (x, a, b) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// ---------------------------------------------------------------- video <-> stage <-> world
export function makeView(videoW, videoH, stageW, stageH) {
  const vw = videoW || stageW, vh = videoH || stageH;
  const k = Math.max(stageW / vw, stageH / vh), dw = vw * k, dh = vh * k;   // object-fit: cover
  return { sw: stageW, sh: stageH, ox: (stageW - dw) / 2, oy: (stageH - dh) / 2, dw, dh };
}
export const toScreen = (p, v) => [v.ox + p.x * v.dw, v.oy + p.y * v.dh];                 // css px in stage (unmirrored)
export const screenToWorld = (sx, sy, v) => [(sx - v.sw / 2) * 2 / v.sh, (v.sh / 2 - sy) * 2 / v.sh];
export const lmToWorld = (p, v) => { const [sx, sy] = toScreen(p, v); return screenToWorld(sx, sy, v); };
export const worldToLm = (w, v) => ({ x: ((w[0] * v.sh / 2 + v.sw / 2) - v.ox) / v.dw, y: ((v.sh / 2 - w[1] * v.sh / 2) - v.oy) / v.dh });

// ---------------------------------------------------------------- One Euro filter (jitter vs lag)
const alpha = (cutoff, dt) => 1 / (1 + 1 / (TWO_PI * cutoff) / dt);
export class OneEuro {
  constructor(minCutoff = 1.6, beta = 8, dCutoff = 1.2) { Object.assign(this, { minCutoff, beta, dCutoff }); this.reset(); }
  reset() { this.t = null; this.xr = 0; this.xh = 0; this.dh = 0; }
  filter(x, t) {
    if (this.t === null) { this.t = t; this.xr = this.xh = x; this.dh = 0; return x; }
    const dt = Math.max(1e-3, t - this.t); this.t = t;
    this.dh += alpha(this.dCutoff, dt) * ((x - this.xr) / dt - this.dh); this.xr = x;
    this.xh += alpha(this.minCutoff + this.beta * Math.abs(this.dh), dt) * (x - this.xh);
    return this.xh;
  }
}

// ---------------------------------------------------------------- matrices
// 2D map  q -> p1 + A (q - p0)  with z scaled by sz. A = [[a,b],[c,d]]
function affine(p0, p1, a, b, c, d, sz) {
  return [a, b, 0, p1[0] - (a * p0[0] + b * p0[1]),
          c, d, 0, p1[1] - (c * p0[0] + d * p0[1]),
          0, 0, sz, 0,
          0, 0, 0, 1];
}
const rotScale = (p0, p1, th, sx, sy, sz) => {      // rotate by th AFTER scaling in rest axes
  const co = Math.cos(th), si = Math.sin(th);
  return affine(p0, p1, co * sx, -si * sy, si * sx, co * sy, sz);
};
function limb(rA, rB, tA, tB, sPerp, prevAngle) {   // stretch along the bone, keep thickness
  const a0 = sub(rB, rA), L0 = len(a0), a1 = sub(tB, tA), L1 = len(a1);
  const th0 = ang(a0);
  const degenerate = L1 < 0.15 * L0 * sPerp;
  const th1 = degenerate && prevAngle !== undefined ? prevAngle : ang(a1);
  const sa = clamp(L1 / L0, 0.35 * sPerp, 1.6 * sPerp);
  const c0 = Math.cos(th0), s0 = Math.sin(th0), c1 = Math.cos(th1), s1 = Math.sin(th1);
  // M = [u1 n1] diag(sa,sp) [u0 n0]^T
  const a = c1 * sa * c0 + (-s1) * sPerp * (-s0), b = c1 * sa * s0 + (-s1) * sPerp * c0;
  const c = s1 * sa * c0 + c1 * sPerp * (-s0),    d = s1 * sa * s0 + c1 * sPerp * c0;
  return { m: affine(rA, tA, a, b, c, d, sPerp), angle: th1 };
}

// ---------------------------------------------------------------- rig (rest pose)
// anchors: {shoulder_l:[x,y,z], elbow_l, wrist_l, hip_l, knee_l, ankle_l, ..._r}   (metres, model space)
// extra:   {handEnd_l,handEnd_r:[x,y]  rest point towards the knuckles, eyeMid:[x,y]}
export function createRig(anchors, extra) {
  const J = {}; for (const k in anchors) J[k] = [anchors[k][0], anchors[k][1]];
  const os = mix(J.shoulder_l, J.shoulder_r), oh = mix(J.hip_l, J.hip_r);
  return { J, os, oh, eye: extra.eyeMid, handEnd: { l: extra.handEnd_l, r: extra.handEnd_r },
    torsoLen: len(sub(os, oh)), shoulderW: len(sub(J.shoulder_l, J.shoulder_r)), hipW: len(sub(J.hip_l, J.hip_r)),
    headBlend: [os[1] + 0.05, extra.eyeMid[1] - 0.05], pelvisBlend: [oh[1] + 0.07, os[1] - 0.17] };
}

// ---------------------------------------------------------------- mesh -> segment weights
const LIMB = { humerus: 'uarm', deltoid: 'uarm', upper_arm_muscles: 'uarm', forearm: 'farm', forearm_muscles: 'farm',
  arteries_arm: 'farm', veins_arm: 'farm', hand: 'hand', hand_muscles: 'hand', femur: 'thigh', quadriceps: 'thigh',
  hamstrings: 'thigh', adductors: 'thigh', arteries_leg: 'thigh', veins_leg: 'thigh', lower_leg: 'shin', calf: 'shin',
  shin_muscles: 'shin', foot: 'foot', foot_muscles: 'foot' };
// Returns [[segmentKey, weight], ...] (weights sum to 1). yc = rest-pose centre height of the mesh.
export function weightsFor(name, yc, rig) {
  const m = /^(.*)_([lr])$/.exec(name);
  if (m) {
    if (m[1] === 'patella') return [['thigh_' + m[2], .5], ['shin_' + m[2], .5]];
    if (LIMB[m[1]]) return [[LIMB[m[1]] + '_' + m[2], 1]];
  }
  // trunk / head / neck / pelvis: blend by height so the neck, spine and abdomen bend smoothly
  const wHead = ramp(yc, rig.headBlend[0], rig.headBlend[1]), rest = 1 - wHead;
  const wPel = rest * (1 - ramp(yc, rig.pelvisBlend[0], rig.pelvisBlend[1]));
  return [['head', wHead], ['torso', rest - wPel], ['pelvis', wPel]].filter(w => w[1] > 1e-6);
}
export function blend(weights, mats, out) {
  out.fill(0);
  for (const [k, w] of weights) { const M = mats[k]; for (let i = 0; i < 16; i++) out[i] += w * M[i]; }
  return out;
}

// ---------------------------------------------------------------- tracker
export class Tracker {
  constructor(rig) { this.rig = rig; this.fx = []; this.fy = []; this.prev = {}; this.angle = {}; this.sy = null; this.lastT = -1;
    for (let i = 0; i < 33; i++) { this.fx.push(new OneEuro()); this.fy.push(new OneEuro()); } }
  reset() { this.fx.forEach(f => f.reset()); this.fy.forEach(f => f.reset()); this.prev = {}; this.angle = {}; this.sy = null; }

  /** lms: 33 pose landmarks {x,y,visibility}; t seconds; view from makeView().
   *  Returns {mats, lm(world points), ok[]} or null when the shoulders are not trustworthy. */
  update(lms, t, view) {
    const R = this.rig, W = [], ok = [];
    for (let i = 0; i < 33; i++) {
      const l = lms[i]; if (!l) return null;
      const p = { x: this.fx[i].filter(l.x, t), y: this.fy[i].filter(l.y, t) };
      W.push(lmToWorld(p, view));
      ok.push((l.visibility ?? 1) >= VIS && l.x > -0.05 && l.x < 1.05 && l.y > -0.05 && l.y < 1.05);
    }
    const mats = {};
    if (!(ok[POSE.SH_L] && ok[POSE.SH_R])) return this.prev.mats ? { mats: this.prev.mats, lm: W, ok, held: true } : null;

    // ---- torso (thorax)
    const sl = W[POSE.SH_L], sr = W[POSE.SH_R], ts = mix(sl, sr), shv = sub(sl, sr), shW = Math.max(1e-4, len(shv));
    const estLen = shW * R.torsoLen / R.shoulderW;
    let th = mix(W[POSE.HIP_L], W[POSE.HIP_R]), u = sub(ts, th), hipsOK = ok[POSE.HIP_L] && ok[POSE.HIP_R];
    if (hipsOK) { const r = len(u) / estLen; if (!(r > 0.4 && r < 2.6)) hipsOK = false; }
    if (!hipsOK) {                                   // upper-body only: infer the spine from the shoulder line
      const up = [-shv[1] / shW, shv[0] / shW]; u = [up[0] * estLen, up[1] * estLen]; th = sub(ts, u);
    }
    const syRaw = len(u) / R.torsoLen;
    this.sy = this.sy === null ? syRaw : this.sy + 0.35 * (syRaw - this.sy);
    const sy = this.sy;
    const thAxis = ang(u) - Math.PI / 2, thSh = ang(shv), thT = thAxis + 0.5 * wrap(thSh - thAxis);
    const sxT = hipsOK ? clamp(shW / R.shoulderW, 0.35 * sy, 1.7 * sy) : sy;
    mats.torso = rotScale(R.os, ts, thT, sxT, sy, (sxT + sy) / 2);

    // ---- pelvis
    if (hipsOK) {
      const hv = sub(W[POSE.HIP_L], W[POSE.HIP_R]);
      const sxP = clamp(len(hv) / R.hipW, 0.35 * sy, 1.7 * sy);
      mats.pelvis = rotScale(R.oh, th, ang(hv), sxP, sy, (sxP + sy) / 2);
    } else mats.pelvis = rotScale(R.oh, th, thT, sxT, sy, (sxT + sy) / 2);

    // ---- head: pivot on the eyes, roll from the eye / ear line
    const eyesOK = ok[POSE.EYE_L] && ok[POSE.EYE_R], earsOK = ok[POSE.EAR_L] && ok[POSE.EAR_R];
    if (eyesOK) {
      let th2 = ang(sub(W[POSE.EYE_L], W[POSE.EYE_R]));
      if (earsOK) th2 += 0.5 * wrap(ang(sub(W[POSE.EAR_L], W[POSE.EAR_R])) - th2);
      mats.head = rotScale(R.eye, mix(W[POSE.EYE_L], W[POSE.EYE_R]), clamp(wrap(th2), -1.2, 1.2), sy, sy, sy);
    } else mats.head = this.prev.mats?.head ?? mats.torso;

    // ---- limbs
    for (const s of ['l', 'r']) {
      const L = s === 'l', I = n => POSE[n + (L ? '_L' : '_R')];
      const seg = (key, rA, rB, a, b, parent) => {
        if (ok[a] && ok[b]) { const r = limb(rA, rB, W[a], W[b], sy, this.angle[key]); this.angle[key] = r.angle; return mats[key] = r.m; }
        return mats[key] = this.prev.mats?.[key] ?? mats[parent];
      };
      seg('uarm_' + s, R.J['shoulder_' + s], R.J['elbow_' + s], I('SH'), I('EL'), 'torso');
      seg('farm_' + s, R.J['elbow_' + s], R.J['wrist_' + s], I('EL'), I('WR'), 'torso');
      seg('thigh_' + s, R.J['hip_' + s], R.J['knee_' + s], I('HIP'), I('KN'), 'pelvis');
      seg('shin_' + s, R.J['knee_' + s], R.J['ankle_' + s], I('KN'), I('AN'), 'pelvis');

      // hand: direction wrist -> knuckles when reliable, otherwise follow the forearm
      const wr = W[I('WR')], kn = mix(W[I('PINKY')], W[I('INDEX')]), restW = R.J['wrist_' + s], restK = R.handEnd[s];
      const handOK = ok[I('WR')] && ok[I('PINKY')] && ok[I('INDEX')] && len(sub(kn, wr)) > 0.4 * len(sub(restK, restW)) * sy;
      const thH = handOK ? ang(sub(kn, wr)) - ang(sub(restK, restW)) : (this.angle['farm_' + s] ?? 0) - ang(sub(R.J['wrist_' + s], R.J['elbow_' + s]));
      mats['hand_' + s] = ok[I('WR')] ? rotScale(restW, wr, thH, sy, sy, sy) : (this.prev.mats?.['hand_' + s] ?? mats['farm_' + s]);

      // foot: frontal view hides the foot axis, so follow the shin
      const thF = (this.angle['shin_' + s] ?? 0) - ang(sub(R.J['ankle_' + s], R.J['knee_' + s]));
      mats['foot_' + s] = ok[I('AN')] ? rotScale(R.J['ankle_' + s], W[I('AN')], thF, sy, sy, sy) : (this.prev.mats?.['foot_' + s] ?? mats['shin_' + s]);
    }
    this.prev.mats = mats;
    return { mats, lm: W, ok, held: false };
  }
}

// ---------------------------------------------------------------- jaw
export const JAW_MAX = 0.7;                         // radians (~40°) at full mouth opening
/** Row-major 4x4: rotate about the x axis through p (the jaw hinge, model space). Positive angle = chin down and back.
 *  `slide` (metres) also glides the whole jaw down, because a real jaw translates as well as rotates when it opens. */
export function jawMatrix(p, a, slide = 0) {
  const c = Math.cos(a), s = Math.sin(a), y = p[1], z = p[2];
  return [1, 0, 0, 0,
          0, c, -s, y - c * y + s * z - slide,
          0, s, c, z - s * y - c * z,
          0, 0, 0, 1];
}
/** Mouth openness 0..1 from MediaPipe FaceLandmarker output (blendshape if present, otherwise lip distance / face height). */
export function mouthOpenness(face) {
  if (!face) return 0;
  const cats = face.blendshapes?.categories;
  if (cats) { const j = cats.find(c => c.categoryName === 'jawOpen'); if (j) return Math.min(1, Math.max(0, j.score / 0.6)); }
  const L = face.landmarks;
  if (L && L[13] && L[14] && L[10] && L[152]) { const h = Math.hypot(L[152].x - L[10].x, L[152].y - L[10].y) || 1; return Math.min(1, Math.max(0, (Math.hypot(L[14].x - L[13].x, L[14].y - L[13].y) / h) / 0.14)); }
  return 0;
}

// ---------------------------------------------------------------- hands, faces and crops
export const BUILD = '2026-12-07e';

// The body is small in a full-length frame, so faces and hands are only a few dozen pixels wide: too small for the face and
// hand trackers to find. We cut a square out of the video around the head / each hand, enlarge it, and track in the crop.
const clampN = (x, a, b) => Math.min(b, Math.max(a, x));
/** Square crop (video pixels) centred on (cx,cy). Always lies inside the frame. */
export function cropSquare(cx, cy, side, vw, vh) {
  const s = Math.min(side, vw, vh), sx = clampN(cx - s / 2, 0, vw - s), sy = clampN(cy - s / 2, 0, vh - s);
  return { sx, sy, s };
}
/** Head crop from raw pose landmarks (normalised to the video). Returns a crop or null. */
export function headCrop(L, vw, vh) {
  const px = i => [L[i].x * vw, L[i].y * vh], ok = i => (L[i].visibility ?? 1) >= 0.3;
  if (!(ok(11) && ok(12))) return null;
  const sw = Math.hypot(px(11)[0] - px(12)[0], px(11)[1] - px(12)[1]);
  const ears = ok(7) && ok(8) ? Math.hypot(px(7)[0] - px(8)[0], px(7)[1] - px(8)[1]) : 0.4 * sw;
  const c = ok(2) && ok(5) ? [(px(2)[0] + px(5)[0]) / 2, (px(2)[1] + px(5)[1]) / 2] : ok(0) ? px(0) : [(px(11)[0] + px(12)[0]) / 2, (px(11)[1] + px(12)[1]) / 2 - 0.6 * sw];
  const side = Math.max(ears * 3.6, 0.9 * sw, 96);
  return cropSquare(c[0], c[1] + ears * 0.25, side, vw, vh);
}
/** Hand crop for one side ('l'|'r') from raw pose landmarks. Returns a crop or null (hand not visible). */
export function handCrop(L, side, vw, vh) {
  const I = side === 'l' ? { s: 11, e: 13, w: 15 } : { s: 12, e: 14, w: 16 }, px = i => [L[i].x * vw, L[i].y * vh], ok = i => (L[i].visibility ?? 1) >= 0.3;
  if (!ok(I.w)) return null;
  const w = px(I.w), sw = Math.hypot(px(11)[0] - px(12)[0], px(11)[1] - px(12)[1]) || 100;
  let d = [0, 1], lf = 0.68 * sw;
  if (ok(I.e)) { const e = px(I.e); lf = Math.hypot(w[0] - e[0], w[1] - e[1]) || lf; d = [(w[0] - e[0]) / lf, (w[1] - e[1]) / lf]; }
  return cropSquare(w[0] + d[0] * 0.45 * lf, w[1] + d[1] * 0.45 * lf, Math.max(1.7 * lf, 110), vw, vh);
}
/** Maps a landmark from crop coordinates (0..1 inside the crop) back to full-video normalised coordinates. */
export const cropToFull = (p, c, vw, vh) => ({ x: (c.sx + p.x * c.s) / vw, y: (c.sy + p.y * c.s) / vh, z: (p.z || 0) * c.s / vw, visibility: p.visibility });

/** Smooths 21-point hand landmarks per side and converts them to world units (x, y, and -z for depth). */
export class HandTracker {
  constructor() { this.f = { l: null, r: null }; this.seen = { l: -9, r: -9 }; }
  reset() { this.f = { l: null, r: null }; this.seen = { l: -9, r: -9 }; }
  /** bySide: { l: [21 {x,y,z}] | null, r: ... } in full-video normalised coords. Returns { l: [[x,y,z]*21] | null, r }. */
  update(bySide, view, t) {
    const out = { l: null, r: null };
    for (const s of ['l', 'r']) {
      const h = bySide && bySide[s]; if (!h) continue;
      if (!this.f[s] || t - this.seen[s] > 0.35) this.f[s] = Array.from({ length: 21 }, () => [new OneEuro(2, 10, 1.2), new OneEuro(2, 10, 1.2), new OneEuro(2, 10, 1.2)]);
      this.seen[s] = t;
      const kz = view.dw * 2 / view.sh;
      out[s] = h.map((p, k) => { const F = this.f[s][k], x = F[0].filter(p.x, t), y = F[1].filter(p.y, t), z = F[2].filter(p.z ?? 0, t); const w = lmToWorld({ x, y }, view); return [w[0], w[1], -z * kz]; });
    }
    return out;
  }
}

/** A relaxed, open hand built from the pose model's wrist / pinky / index / thumb points (world units), used whenever the
 *  finger tracker cannot see the fingers. It still follows the real hand's position and direction. sw = shoulder width. */
export function fallbackHand(W, side, sw) {
  const I = side === 'l' ? { w: 15, pk: 17, ix: 19, th: 21 } : { w: 16, pk: 18, ix: 20, th: 22 };
  const w = W[I.w], pk = W[I.pk], ix = W[I.ix], th = W[I.th]; if (!w || !pk || !ix || !th) return null;
  const mk = [(pk[0] + ix[0]) / 2, (pk[1] + ix[1]) / 2], dd = Math.hypot(mk[0] - w[0], mk[1] - w[1]); if (!(dd > 1e-6)) return null;
  const H = clampN(dd / 0.45, 0.4 * sw, 0.7 * sw), f = [(mk[0] - w[0]) / dd, (mk[1] - w[1]) / dd];
  const nz = v => { const l = Math.hypot(v[0], v[1]) || 1; return [v[0] / l, v[1] / l]; };
  const P = new Array(21); P[0] = [w[0], w[1]];
  const mcp = [ix, [ix[0] + (pk[0] - ix[0]) / 3, ix[1] + (pk[1] - ix[1]) / 3], [ix[0] + (pk[0] - ix[0]) * 2 / 3, ix[1] + (pk[1] - ix[1]) * 2 / 3], pk];   // index, middle, ring, pinky knuckles
  const seg = [[.23, .13, .10], [.26, .16, .11], [.24, .15, .11], [.19, .11, .09]];
  mcp.forEach((m, i) => {
    const d = nz([f[0] * .5 + nz([m[0] - w[0], m[1] - w[1]])[0] * .5, f[1] * .5 + nz([m[0] - w[0], m[1] - w[1]])[1] * .5]); let p = m; P[5 + i * 4] = [m[0], m[1]];
    for (let j = 0; j < 3; j++) { p = [p[0] + d[0] * seg[i][j] * H, p[1] + d[1] * seg[i][j] * H]; P[6 + i * 4 + j] = p; }
  });
  const td = nz([th[0] - w[0], th[1] - w[1]]); let tp = [w[0] + (th[0] - w[0]) * .3, w[1] + (th[1] - w[1]) * .3]; P[1] = tp;
  [.17, .12, .10].forEach((l, j) => { tp = [tp[0] + td[0] * l * H, tp[1] + td[1] * l * H]; P[2 + j] = tp; });
  return P.map(p => [p[0], p[1], 0]);
}

// ---------------------------------------------------------------- mesh splitting
/** Splits a triangle index list into the triangles whose centroid is below / above a horizontal plane.
 *  yOf(i) returns the rest-pose world height of vertex i. Used to separate the lower teeth, which ride with the jaw. */
export function splitTriangles(index, yOf, plane) {
  const up = [], lo = [];
  for (let i = 0; i + 2 < index.length; i += 3) {
    const a = index[i], b = index[i + 1], c = index[i + 2];
    ((yOf(a) + yOf(b) + yOf(c)) / 3 < plane ? lo : up).push(a, b, c);
  }
  return { upper: Uint32Array.from(up), lower: Uint32Array.from(lo) };
}
