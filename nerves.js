// nerves.js — procedural nervous system, in model space (metres, y up, +z = front, +x = the person's left).
// The GLB only contains cranial nerves and a 4 cm stub of spinal cord, so the rest of the network is generated here.
//
// Every nerve is cut into pieces that each belong to ONE moving body segment (upper arm, forearm, thigh, shin ...).
// Neighbouring pieces meet exactly at the joint anchor, so the network stays connected when limbs bend.
//
//   buildNerves(anchors) -> [{ key, label, side, part, seg, jaw, handSide, color, tubes:[{pts,r}], beads:[{p,r}] }]
//     seg       'uarm_l' | 'farm_l' | 'thigh_r' ...  (null = trunk/head: weights are blended by height, see weightsFor)
//     jaw       true  -> also follows the opening jaw
//     handSide  'l'/'r' -> rigid fallback for the hand/foot, hidden while real finger tracking is active
const TAU = Math.PI * 2;
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

// centre line of the spinal canal (z behind the vertebral bodies) as a function of height
const CANAL = [[1.50, -.024], [1.45, -.030], [1.40, -.042], [1.34, -.055], [1.26, -.070], [1.18, -.076], [1.10, -.068], [1.03, -.052], [.96, -.044], [.88, -.050], [.82, -.056]];
export function zc(y) {
  if (y >= CANAL[0][0]) return CANAL[0][1];
  for (let i = 0; i < CANAL.length - 1; i++) { const [y0, z0] = CANAL[i], [y1, z1] = CANAL[i + 1]; if (y <= y0 && y >= y1) return z0 + (z1 - z0) * (y0 - y) / (y0 - y1); }
  return CANAL.at(-1)[1];
}
const cord = (y, x = 0.001) => [x, y, zc(y)];

// point list from a to b with smooth lateral/antero-posterior waypoints; offsets vanish at t=0 and t=1 so the nerve meets the joint exactly
function path(a, b, wps = [], t0 = 0, t1 = 1) {
  const k = [[0, [0, 0, 0]], ...wps, [1, [0, 0, 0]]].sort((p, q) => p[0] - q[0]);
  const off = t => { for (let i = 0; i < k.length - 1; i++) if (t <= k[i + 1][0] + 1e-9) { const u = (t - k[i][0]) / ((k[i + 1][0] - k[i][0]) || 1); return lerp(k[i][1], k[i + 1][1], u); } return [0, 0, 0]; };
  const ts = [t0, ...k.map(p => p[0]).filter(t => t > t0 + 1e-6 && t < t1 - 1e-6), t1];
  return ts.map(t => add(lerp(a, b, t), off(t)));
}
function sample(pts, t) {                                            // point at fraction t of the polyline length
  const L = [0]; for (let i = 1; i < pts.length; i++) L.push(L[i - 1] + Math.hypot(...sub(pts[i], pts[i - 1])));
  const d = t * L.at(-1); let i = 1; while (i < L.length - 1 && L[i] < d) i++;
  return lerp(pts[i - 1], pts[i], (d - L[i - 1]) / ((L[i] - L[i - 1]) || 1));
}
// fine branches fanning towards the skin, mostly sideways so they read in the front view
function twigs(rand, pts, a, b, n, len, r) {
  const out = [], axis = norm(sub(b, a)); let u = sub([1, 0, 0], mul(axis, axis[0])); u = norm(u); const v = cross(axis, u);
  for (let i = 0; i < n; i++) {
    const t = clampT((i + .5 + (rand() - .5) * .6) / n), base = sample(pts, t);
    const phi = (rand() < .5 ? 0 : Math.PI) + (rand() - .5) * 1.7, dir = add(mul(u, Math.cos(phi)), mul(v, Math.sin(phi)) );
    const L = len * (.6 + rand() * .7), m = add(add(base, mul(dir, L * .5)), mul(axis, L * .12)), e = add(add(base, mul(dir, L)), mul(axis, L * .45));
    out.push({ pts: [base, m, e], r });
    if (rand() < .6) {
      const p = lerp(m, e, .5), phi2 = phi + (rand() < .5 ? -1 : 1) * (.5 + rand() * .6), d2 = add(mul(u, Math.cos(phi2)), mul(v, Math.sin(phi2)));
      out.push({ pts: [p, add(add(p, mul(d2, L * .3)), mul(axis, L * .1)), add(add(p, mul(d2, L * .6)), mul(axis, L * .25))], r: r * .7 });
    }
  }
  return out;
}
const clampT = t => Math.min(.97, Math.max(.03, t));
const mirrorPt = p => [-p[0], p[1], p[2]];
function mirrored(s) {
  const flip = x => x.replace(/_l$/, '_r');
  return { ...s, side: 'r', seg: s.seg ? flip(s.seg) : s.seg, handSide: s.handSide ? 'r' : s.handSide,
    tubes: s.tubes.map(t => ({ ...t, pts: t.pts.map(mirrorPt) })), beads: (s.beads || []).map(b => ({ ...b, p: mirrorPt(b.p) })) };
}

export function buildNerves(A) {
  const S = A.shoulder_l, E = A.elbow_l, W = A.wrist_l, H = A.hip_l, K = A.knee_l, N = A.ankle_l;
  const NERVE = '#ffd84a', CORD = '#fff2b8';
  const out = [];
  const spec = (key, label, part, seg, tubes, extra = {}) => ({ key, label, side: 'l', part, seg, color: NERVE, tubes, beads: [], ...extra });
  const both = s => { out.push(s); out.push(mirrored(s)); };
  const R = (seed) => rng(seed);

  // ================= CENTRAL: spinal cord (the GLB only has the top 4 cm) =================
  {
    const pts = []; for (let y = 1.462; y > 1.03; y -= .036) pts.push(cord(y, 0)); pts.push(cord(1.03, 0));
    const cut = (hi, lo) => pts.filter(p => p[1] <= hi + 1e-6 && p[1] >= lo - 1e-6);          // pieces share their end points: no gaps
    out.push({ key: 'spinal_cord', label: 'Spinal cord', side: '', part: 'neck', seg: null, color: CORD,
      tubes: [{ pts: cut(1.47, 1.28), r: .0062 }, { pts: cut(1.29, 1.10), r: .0052 }], beads: [] });
    out.push({ key: 'spinal_cord', label: 'Spinal cord', side: '', part: 'low', seg: null, color: CORD,
      tubes: [{ pts: cut(1.11, 1.03), r: .0058 }], beads: [{ p: cord(1.03, 0), r: .0068 }] });
    // cauda equina: the loose bundle of nerve roots below the end of the cord
    const r = R(11), bundle = [];
    for (let i = 0; i < 14; i++) { const sx = (r() - .5) * .016, ex = (r() - .5) * .022; bundle.push({ pts: [cord(1.03, sx * .3), cord(.97, sx), cord(.91, ex * .8), [ex, .86, zc(.86) + .004]], r: .0012 }); }
    out.push({ key: 'cauda_equina', label: 'Cauda equina', side: '', part: 'low', seg: null, color: NERVE, tubes: bundle, beads: [] });
  }

  // ================= SPINAL NERVES: intercostals, brachial plexus, lumbar & sacral plexuses =================
  {
    const tubes = [], beads = [], r = R(21);
    for (let i = 0; i < 12; i++) {
      const y = 1.318 - i * .0215, f = Math.sin(Math.PI * Math.min(1, Math.max(0, (y - 1.045) / .302)));
      const a = .134 * (.62 + .38 * f), d = .068 * (.7 + .3 * f), cz = -.004, pts = [cord(y, .002), [.026, y - .003, zc(y) - .002]];
      for (let k = 0; k <= 5; k++) { const ph = (k / 5) * Math.PI * .96; pts.push([.02 + (a - .02) * Math.sin(ph) + (k === 0 ? .01 : 0), y - .004 - .045 * (k / 5), cz - d * Math.cos(ph)]); }
      tubes.push({ pts, r: .0026 }); beads.push({ p: [.027, y - .003, zc(y)], r: .0042 });
      const lat = pts[Math.round(pts.length / 2)]; tubes.push({ pts: [lat, add(lat, [.012, -.004, .004]), add(lat, [.026, -.012, .008])], r: .0016 });   // lateral cutaneous branch
    }
    both(spec('intercostal_nerves', 'Intercostal nerves', 'trunk', null, tubes, { beads }));
  }
  {
    const tubes = [], beads = [], ys = [1.385, 1.362, 1.34, 1.318, 1.296];
    ys.forEach((y, i) => { tubes.push({ pts: [cord(y, .003), [.03, y - .006, zc(y) + .004], [.062 + i * .004, 1.322 - i * .004, -.04], [.105, S[1] + .02 - i * .004, S[2] - .02 + i * .008], S], r: .0034 }); beads.push({ p: [.03, y - .006, zc(y) + .004], r: .0045 }); });
    tubes.push({ pts: [[.075, 1.33, -.04], [.11, 1.315, -.03], S], r: .0052 });
    both(spec('brachial_plexus', 'Brachial plexus', 'trunk', null, tubes, { beads }));
  }
  {
    const tubes = [], beads = [];
    for (let i = 0; i < 5; i++) { const y = 1.02 - i * .022; tubes.push({ pts: [cord(y, .003), [.03, y - .012, zc(y) + .004], [.06, y - .035, zc(y) + .02], [.08, .90 - i * .004, -.004]], r: .0026 }); beads.push({ p: [.03, y - .012, zc(y) + .004], r: .0042 }); }
    tubes.push({ pts: [[.08, .90, -.004], [.088, .87, .006], H], r: .0044 });   // femoral nerve root joins the thigh piece at the hip
    for (let i = 0; i < 4; i++) { const y = .90 - i * .016; tubes.push({ pts: [cord(y, .003), [.03, y - .01, zc(y)], [.055, .85 - i * .004, -.05], [.082, .833, -.05], H], r: .0036 }); beads.push({ p: [.03, y - .01, zc(y)], r: .0042 }); }
    both(spec('lumbosacral_plexus', 'Lumbar and sacral plexuses', 'trunk', null, tubes, { beads }));
  }
  {
    const tubes = [], beads = []; // cervical plexus: neck, scalp, ear and the diaphragm's phrenic roots
    const ends = [[.07, 1.47, -.05], [.075, 1.45, .0], [.05, 1.385, .035], [.095, 1.335, .005]];
    ends.forEach((e, i) => { const y = 1.455 - i * .026; tubes.push({ pts: [cord(y, .002), [.028, y, zc(y) + .01], lerp([.028, y, zc(y)], e, .6), e], r: .0024 }); beads.push({ p: [.028, y, zc(y) + .01], r: .004 }); });
    both(spec('cervical_plexus', 'Cervical plexus', 'neck', null, tubes, { beads }));
  }

  // ================= ARM NERVES (upper arm | forearm | hand) =================
  const armHand = [[.034, 0], [.02, 0], [.004, 0], [-.014, 0], [-.03, 0]];                // z of thumb..little finger when the palm faces the thigh
  const digits = (digitIdx, zshift = 0) => digitIdx.map(i => { const z = armHand[i][0] + zshift, x = W[0] - .002; return { pts: [W, [x, W[1] - .05, z * .6 + W[2] * .4], [x, W[1] - .13 + Math.abs(i - 2) * .007, z]], r: .0021 }; });
  const hand = (key, label, idx, shift) => spec(key, label, 'hand', 'hand_l', digits(idx, shift), { handSide: 'l' });
  const mk = (key, label, up, fa, hd, seed, twN) => {
    const r = R(seed);
    both(spec(key, label, 'uarm', 'uarm_l', [{ pts: up.pts, r: up.r }, ...twigs(r, up.pts, S, E, twN[0], .028, .0017)]));
    both(spec(key, label, 'farm', 'farm_l', [{ pts: fa.pts, r: fa.r }, ...twigs(r, fa.pts, E, W, twN[1], .026, .0016)]));
    if (hd) both(hd);
  };
  mk('median_nerve', 'Median nerve', { pts: path(S, E, [[.3, [-.016, 0, .006]], [.7, [-.02, 0, .012]]]), r: .0046 }, { pts: path(E, W, [[.3, [-.004, 0, .012]], [.7, [-.002, 0, .012]]]), r: .0042 }, hand('median_nerve', 'Median nerve', [0, 1, 2], .0), 31, [6, 9]);
  mk('ulnar_nerve', 'Ulnar nerve', { pts: path(S, E, [[.25, [-.02, 0, -.004]], [.6, [-.022, 0, -.012]], [.9, [-.014, 0, -.016]]]), r: .0042 }, { pts: path(E, W, [[.3, [-.012, 0, 0]], [.7, [-.01, 0, .004]]]), r: .0037 }, hand('ulnar_nerve', 'Ulnar nerve', [3, 4], .0), 41, [5, 8]);
  mk('radial_nerve', 'Radial nerve', { pts: path(S, E, [[.25, [0, 0, -.014]], [.5, [.012, 0, -.02]], [.8, [.016, 0, -.004]]]), r: .0046 }, { pts: path(E, W, [[.3, [.014, 0, .004]], [.7, [.012, 0, -.01]]]), r: .0032 }, hand('radial_nerve', 'Radial nerve (back of the hand)', [0, 1], -.004), 51, [6, 9]);
  mk('musculocutaneous_nerve', 'Musculocutaneous nerve', { pts: path(S, E, [[.3, [-.004, 0, .016]], [.7, [.004, 0, .02]]]), r: .0034 }, { pts: path(E, W, [[.4, [.016, 0, .008]], [.8, [.014, 0, .004]]]), r: .0022 }, null, 61, [5, 7]);
  both(spec('axillary_nerve', 'Axillary nerve', 'uarm', 'uarm_l', [{ pts: [S, add(S, [.004, -.012, -.026]), add(S, [.034, -.01, -.03]), add(S, [.052, -.004, 0]), add(S, [.04, -.006, .024])], r: .0036 }]));

  // ================= LEG NERVES (thigh | shin | foot) =================
  const toeX = [.108, .122, .136, .15, .164], toeZ = [.136, .134, .128, .122, .112];
  const foot = (key, label, plantar) => spec(key, label, 'foot', 'foot_l', toeX.map((x, i) => ({ pts: [N, [(N[0] + x) / 2, plantar ? .02 : .06, N[2] * .4 + .05], [x, plantar ? .012 : .05, toeZ[i]]], r: .0021 })));
  const legs = (key, label, th, sh, ft, seed, twN) => {
    const r = R(seed);
    if (th) both(spec(key, label, 'thigh', 'thigh_l', [{ pts: th.pts, r: th.r }, ...twigs(r, th.pts, H, K, twN[0], .034, .0019)]));
    if (sh) both(spec(key, label, 'shin', 'shin_l', [{ pts: sh.pts, r: sh.r }, ...twigs(r, sh.pts, K, N, twN[1], .03, .0017)]));
    if (ft) both(ft);
  };
  legs('sciatic_nerve', 'Sciatic nerve', { pts: path(H, K, [[.2, [-.008, 0, -.035]], [.5, [-.006, 0, -.042]], [.85, [-.002, 0, -.04]]]), r: .0078 }, null, null, 71, [11, 0]);
  legs('tibial_nerve', 'Tibial nerve', null, { pts: path(K, N, [[.3, [-.005, 0, -.03]], [.7, [-.012, 0, -.02]]]), r: .0052 }, foot('tibial_nerve', 'Tibial nerve (sole of the foot)', true), 81, [0, 10]);
  legs('common_fibular_nerve', 'Common fibular nerve', null, { pts: path(K, N, [[.1, [.025, 0, -.012]], [.3, [.04, 0, 0]], [.6, [.035, 0, .02]], [.9, [.015, 0, .03]]]), r: .0038 }, foot('common_fibular_nerve', 'Fibular nerve (top of the foot)', false), 91, [0, 9]);
  legs('femoral_nerve', 'Femoral nerve', { pts: path(H, K, [[.3, [-.004, 0, .04]], [.7, [-.006, 0, .042]]]), r: .0046 }, { pts: path(K, N, [[.3, [-.03, 0, .012]], [.7, [-.026, 0, .004]]]), r: .0022 }, null, 101, [12, 6]);
  legs('obturator_nerve', 'Obturator nerve', { pts: path(H, K, [[.25, [-.03, 0, .01]], [.5, [-.03, 0, .006]]], 0, .6), r: .0032 }, null, null, 111, [4, 0]);
  legs('lateral_femoral_cutaneous_nerve', 'Lateral femoral cutaneous nerve', { pts: path(H, K, [[.3, [.035, 0, .015]], [.7, [.04, 0, .01]]], 0, .85), r: .0022 }, null, null, 121, [4, 0]);

  // ================= AUTONOMIC: vagus, phrenic, sympathetic chain, plexuses =================
  {
    const r = R(131), headNeck = [[.012, 1.49, -.01], [.026, 1.45, -.006], [.032, 1.40, -.002], [.034, 1.355, 0]];
    const chest = [[.034, 1.355, 0], [.036, 1.30, .0], [.034, 1.24, .004], [.04, 1.20, 0], [.022, 1.16, .008], [.016, 1.14, .012]];
    const belly = [[.016, 1.14, .012], [.022, 1.105, .036], [.012, 1.07, .026], [.002, 1.055, .02]];
    both(spec('vagus_nerve', 'Vagus nerve', 'neck', null, [{ pts: headNeck, r: .0034 }]));
    const ct = [{ pts: chest, r: .0034 }, { pts: [chest[3], [.045, 1.215, .02], [.06, 1.215, .034]], r: .002 }, { pts: [chest[2], [.05, 1.24, .012], [.07, 1.25, .004]], r: .0018 }, { pts: [chest[3], [.052, 1.18, .004], [.068, 1.17, -.004]], r: .0018 }, { pts: [chest[2], [.02, 1.225, .03], [.012, 1.2, .045]], r: .002 }];
    both(spec('vagus_nerve', 'Vagus nerve', 'chest', null, ct));
    both(spec('vagus_nerve', 'Vagus nerve', 'abdomen', null, [{ pts: belly, r: .003 }, { pts: [belly[1], [.04, 1.095, .03], [.052, 1.09, .024]], r: .0018 }, { pts: [belly[1], [.0, 1.1, .045], [-.03, 1.1, .05]], r: .0018 },
      { pts: [belly[3], [.01, 1.02, .03], [.04, .985, .035]], r: .0018 }, { pts: [belly[3], [-.01, 1.02, .03], [-.04, .99, .035]], r: .0018 }, { pts: [belly[3], [0, 1.0, .035], [0, .95, .04]], r: .0018 }]));
    // phrenic nerve: neck to the diaphragm
    const ph = [[.012, 1.385, zc(1.385)], [.036, 1.34, -.01], [.042, 1.28, 0], [.062, 1.21, .036], [.08, 1.125, .024]];
    both(spec('phrenic_nerve', 'Phrenic nerve', 'trunk', null, [{ pts: ph, r: .0032 }, { pts: [ph[4], [.09, 1.1, .03], [.1, 1.085, .036]], r: .0016 }, { pts: [ph[4], [.07, 1.1, .01], [.062, 1.085, .002]], r: .0016 }, { pts: [ph[4], [.09, 1.105, .0], [.1, 1.09, -.015]], r: .0016 }]));
  }
  for (const [part, y0, y1] of [['upper', 1.40, 1.10], ['lower', 1.10, .86]]) {            // sympathetic chain with a ganglion at each level
    const pts = [], beads = []; for (let y = y0; y >= y1 - 1e-6; y -= .0125) pts.push([.032 + .004 * Math.sin(y * 20), y, zc(y) + .03]);
    for (let y = y0; y >= y1 + .005; y -= .024) beads.push({ p: [.032 + .004 * Math.sin(y * 20), y, zc(y) + .03], r: .0045 });
    both(spec('sympathetic_chain', 'Sympathetic chain', part, null, [{ pts, r: .0022 }], { beads }));
  }
  {
    const tubes = [[[.032, 1.22, -.03], [.03, 1.16, -.02], [.02, 1.1, -.004], [.008, 1.066, .014], [.001, 1.058, .02]], [[.032, 1.27, -.03], [.034, 1.2, -.022], [.026, 1.13, -.006], [.012, 1.075, .012], [.001, 1.058, .02]]].map(pts => ({ pts, r: .0022 }));
    both(spec('splanchnic_nerves', 'Splanchnic nerves', 'trunk', null, tubes));
    const r = R(141), c = [0, 1.058, .02], spokes = [];                                       // celiac ("solar") plexus
    for (let i = 0; i < 10; i++) { const a = i / 10 * TAU, L = .028 + r() * .012; spokes.push({ pts: [c, add(c, [Math.cos(a) * L * .5, Math.sin(a) * L * .5, .006]), add(c, [Math.cos(a) * L, Math.sin(a) * L, .01])], r: .0017 }); }
    out.push({ key: 'celiac_plexus', label: 'Celiac plexus', side: '', part: 'trunk', seg: null, color: NERVE, tubes: spokes, beads: [{ p: c, r: .007 }] });
    out.push({ key: 'pelvic_plexus', label: 'Pelvic plexus', side: '', part: 'low', seg: null, color: NERVE, beads: [{ p: [0, .91, .004], r: .005 }],
      tubes: [{ pts: [[0, .97, -.03], [0, .93, -.01], [0, .91, .004]], r: .0026 }, { pts: [[0, .91, .004], [-.02, .885, .016], [-.036, .865, .026]], r: .0018 }, { pts: [[0, .91, .004], [.02, .885, .016], [.036, .865, .026]], r: .0018 }, { pts: [[0, .91, .004], [0, .88, .024], [0, .852, .036]], r: .0018 }] });
  }

  // ================= CRANIAL / FACIAL BRANCHES =================
  {
    const G = [.034, 1.505, .004], r = R(151);
    const v1 = [G, [.03, 1.53, .045], [.03, 1.545, .07], [.028, 1.58, .08]], v2 = [G, [.04, 1.49, .03], [.034, 1.482, .07], [.03, 1.455, .083]], v3 = [G, [.05, 1.47, .02], [.05, 1.445, .035], [.03, 1.42, .065]];
    const fan = (pts, n, L) => Array.from({ length: n }, (_, i) => { const a = (i / (n - 1) - .5) * 1.8, e = pts.at(-1); return { pts: [pts.at(-2), e, add(e, [Math.sin(a) * L, Math.cos(a) * L * .6 * (r() < .5 ? -1 : 1) * .5, .004])], r: .0014 }; });
    both(spec('trigeminal_nerve', 'Trigeminal nerve: forehead and eye branch', 'v1', null, [{ pts: v1, r: .0028 }, ...fan(v1, 5, .022)]));
    both(spec('trigeminal_nerve', 'Trigeminal nerve: cheek and upper jaw branch', 'v2', null, [{ pts: v2, r: .0028 }, ...fan(v2, 5, .022)]));
    both(spec('trigeminal_nerve', 'Trigeminal nerve: lower jaw branch', 'v3', null, [{ pts: v3, r: .0028 }, ...fan(v3, 4, .02)], { jaw: true }));
    const F = [.04, 1.495, -.008];
    both(spec('facial_nerve', 'Facial nerve', 'face', null, [[.065, 1.53, .04], [.06, 1.51, .07], [.06, 1.475, .075], [.05, 1.44, .06], [.04, 1.40, .04]].map((e, i) => ({ pts: [F, lerp(F, e, .5), e], r: .0022 - i * .0001 }))
      .concat([[.065, 1.53, .04], [.06, 1.51, .07], [.06, 1.475, .075]].map(e => ({ pts: [e, add(e, [-.01, .012, .006]), add(e, [-.02, .02, .008])], r: .0012 })))));
  }

  // ================= WHOLE-BODY COVERAGE: scalp, neck, shoulder girdle, chest & abdominal wall, back, pelvis, skin nerves of the limbs =================
  {
    const T3 = (pts, r) => ({ pts, r });
    // ---- head and neck
    both(spec('occipital_nerves', 'Occipital nerves (back of the scalp)', 'scalp', null, [[cord(1.455, .012), [.03, 1.49, -.06], [.034, 1.54, -.088], [.03, 1.59, -.09]], [cord(1.45, .012), [.05, 1.48, -.062], [.06, 1.52, -.08], [.058, 1.57, -.07]], [cord(1.44, .012), [.07, 1.47, -.05], [.078, 1.5, -.05], [.08, 1.54, -.04]]].map(p => T3(p, .0018))));
    both(spec('scalp_nerves', 'Scalp nerves (trigeminal and cervical branches)', 'scalp', null, [0, 1, 2, 3, 4].map(i => { const x = .012 + i * .02; return T3([[x, 1.57, .08], [x * 1.1, 1.60, .05], [x * 1.2, 1.611, 0], [x * 1.1, 1.602, -.05], [x, 1.575, -.08]], .0012); })));
    both(spec('accessory_nerve', 'Accessory nerve', 'neck', null, [T3([[.03, 1.48, -.01], [.05, 1.42, -.02], [.075, 1.36, -.03], [.1, 1.32, -.05], [.14, 1.30, -.065]], .0026), T3([[.05, 1.42, -.02], [.058, 1.39, .01], [.05, 1.35, .03]], .0018), ...twigs(R(201), [[.075, 1.36, -.03], [.14, 1.30, -.065]], [0, 1.4, 0], [0, 1.2, 0], 3, .025, .0014)]));
    both(spec('hypoglossal_nerve', 'Hypoglossal nerve (to the tongue)', 'face', null, [T3([[.02, 1.47, 0], [.035, 1.43, .02], [.028, 1.425, .045], [.008, 1.43, .062]], .0024)]));
    both(spec('glossopharyngeal_nerve', 'Glossopharyngeal nerve', 'face', null, [T3([[.025, 1.485, 0], [.034, 1.455, .018], [.025, 1.43, .03], [.012, 1.42, .04]], .0018)]));
    // ---- shoulder girdle and chest wall
    both(spec('suprascapular_nerve', 'Suprascapular nerve', 'trunk', null, [T3([[.07, 1.35, -.04], [.105, 1.335, -.06], [.14, 1.31, -.08]], .0022), ...twigs(R(211), [[.07, 1.35, -.04], [.14, 1.31, -.08]], [0, 1.4, 0], [0, 1.2, 0], 3, .022, .0014)]));
    both(spec('long_thoracic_nerve', 'Long thoracic nerve', 'trunk', null, [T3([[.09, 1.30, -.03], [.12, 1.22, 0], [.118, 1.12, .012], [.105, 1.06, .02]], .0024), ...twigs(R(212), [[.12, 1.22, 0], [.105, 1.06, .02]], [0, 1.3, 0], [0, 1.0, 0], 6, .02, .0014)]));
    both(spec('thoracodorsal_nerve', 'Thoracodorsal nerve', 'trunk', null, [T3([[.1, 1.3, -.04], [.105, 1.2, -.065], [.085, 1.1, -.075]], .0022), ...twigs(R(213), [[.1, 1.3, -.04], [.085, 1.1, -.075]], [0, 1.3, 0], [0, 1.0, 0], 4, .02, .0014)]));
    both(spec('pectoral_nerves', 'Pectoral nerves', 'trunk', null, [T3([[.08, 1.31, 0], [.06, 1.27, .05], [.04, 1.22, .075]], .0022), T3([[.09, 1.3, .0], [.085, 1.25, .045], [.08, 1.2, .07]], .002), ...twigs(R(214), [[.08, 1.31, 0], [.04, 1.22, .075]], [0, 1.3, 0], [0, 1.1, 0], 5, .024, .0014)]));
    // ---- abdominal wall, back (dorsal rami), pelvis
    both(spec('abdominal_wall_nerves', 'Abdominal wall nerves (iliohypogastric, ilioinguinal)', 'trunk', null, [0, 1, 2, 3].map(k => { const y = 1.04 - k * .042, ln = k > 1; return T3([cord(y + .02, .003), [.03, y + .01, zc(y)], [.07, y, -.02], [.12, y - .01, .015], [.09, y - .03, .06], [.03, y - (ln ? .12 : .05), ln ? .075 : .085]], .0018); })));
    both(spec('dorsal_rami', 'Dorsal rami (nerves of the back)', 'trunk', null, Array.from({ length: 17 }, (_, i) => { const y = 1.38 - i * .03; return T3([cord(y, .003), [.022, y, zc(y) - .012], [.06, y - .012, -.085], [.1, y - .02, -.095], [.13, y - .03, -.09]], .0014); })));
    both(spec('pudendal_nerve', 'Pudendal nerve', 'low', null, [T3([cord(.88, .008), [.03, .85, -.06], [.035, .82, -.04], [.02, .79, -.01], [.008, .77, .02]], .0024), ...twigs(R(221), [[.035, .82, -.04], [.008, .77, .02]], [0, .9, 0], [0, .7, 0], 4, .02, .0014)]));
    both(spec('gluteal_nerves', 'Gluteal nerves', 'low', null, [T3([[.03, .86, -.06], [.07, .83, -.08], [.095, .78, -.095], [.1, .73, -.09]], .0028), ...twigs(R(222), [[.07, .83, -.08], [.1, .73, -.09]], [0, .9, 0], [0, .6, 0], 7, .03, .0016)]));
    // ---- skin nerves of the arms
    const rr = R(231);
    both(spec('medial_cutaneous_nerves_arm', 'Medial cutaneous nerves of the arm', 'uarm', 'uarm_l', [T3(path(S, E, [[.3, [-.024, 0, .006]], [.7, [-.03, 0, .002]]]), .0017), ...twigs(rr, path(S, E, [[.3, [-.024, 0, .006]], [.7, [-.03, 0, .002]]]), S, E, 5, .024, .0014)]));
    both(spec('medial_cutaneous_nerves_arm', 'Medial cutaneous nerves of the forearm', 'farm', 'farm_l', [T3(path(E, W, [[.3, [-.022, 0, .006]], [.7, [-.018, 0, .002]]]), .0017), ...twigs(rr, path(E, W, [[.3, [-.022, 0, .006]], [.7, [-.018, 0, .002]]]), E, W, 5, .022, .0014)]));
    // ---- skin nerves of the legs and feet
    const rl = R(241);
    both(spec('sural_nerve', 'Sural nerve', 'shin', 'shin_l', [T3(path(K, N, [[.3, [.012, 0, -.03]], [.7, [.026, 0, -.024]]]), .0022), ...twigs(rl, path(K, N, [[.3, [.012, 0, -.03]], [.7, [.026, 0, -.024]]]), K, N, 5, .024, .0014)]));
    both(spec('sural_nerve', 'Sural nerve', 'foot', 'foot_l', [T3([N, [.162, .03, .02], [.168, .018, .06], [.168, .012, .11]], .0017)]));
    both(spec('superficial_fibular_nerve', 'Superficial fibular nerve', 'shin', 'shin_l', [T3(path(K, N, [[.2, [.036, 0, 0]], [.5, [.04, 0, .014]], [.8, [.025, 0, .03]]]), .0022), ...twigs(rl, path(K, N, [[.2, [.036, 0, 0]], [.5, [.04, 0, .014]], [.8, [.025, 0, .03]]]), K, N, 6, .024, .0014)]));
    both(spec('deep_fibular_nerve', 'Deep fibular nerve', 'shin', 'shin_l', [T3(path(K, N, [[.3, [.02, 0, .02]], [.7, [.01, 0, .026]]]), .0021)]));
    both(spec('saphenous_nerve', 'Saphenous nerve', 'foot', 'foot_l', [T3([N, [.118, .035, .035], [.108, .02, .09], [.106, .014, .13]], .0016)]));
    both(spec('posterior_femoral_cutaneous_nerve', 'Posterior femoral cutaneous nerve', 'thigh', 'thigh_l', [T3(path(H, K, [[.3, [0, 0, -.045]], [.7, [.005, 0, -.046]]], 0, .9), .0021), ...twigs(rl, path(H, K, [[.3, [0, 0, -.045]], [.7, [.005, 0, -.046]]], 0, .9), H, K, 6, .03, .0014)]));
  }
  return out;
}
