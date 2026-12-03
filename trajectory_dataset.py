#!/usr/bin/env python3
"""trajectory_dataset.py — one experiment folder -> synchronized, quality-flagged dataset (CSV) + error analysis + checks.

Two kinds of data, never mixed:
  MILESTONES  (milestones.csv, written by ik_distance_check.py / ik_circle_complete_check.py): single reached poses and
              joints after a stage has settled (Axis_Start, Axis_End, Circle_Centre, Circle_Radius_Start, Circle_End).
              Not resampled.
  CONTINUOUS  (dataset_raw/ of the ONE experimental motion, written by axis_move.py): commanded joints, planned pose,
              actual joints (/joint_states, optionally the controller stream), events. Positioning moves write none.

Clock: every time is time.monotonic() (one clock for all processes on this PC). In dataset_raw it is stored as seconds
since the goal was sent (t0); events.json keeps t0, the wall-clock time and the ROS-clock mapping.

Common timeline: t_common = 0, 0.020, 0.040 ... from t_motion_start (the first motion point on the controller's command
clock: point k is played k * 24 ms after the goal) to the end of the settling. experiment_phase = motion / settle.
  - actual values: linear interpolation between the two original samples around each row (joints unwrapped first),
    only when they are <= MAX_INTERPOLATION_GAP apart; otherwise blank (NaN) and MISSING. Never filled with FK or 0.
  - orientation of the controller's own pose: slerp between the two samples, back to rx ry rz (R = Rz Ry Rx).
  - planned pose: linear in position, slerp in orientation, on the command clock; held at the end pose while settling.
  - lag is NOT removed from the primary results; a best-fit lag and the lag-compensated errors are reported separately.
Model: MY 12-row DH + TCP from fk_compare.py (fkine_points), unchanged.

  python3 trajectory_dataset.py EXPERIMENT_DIR                 rebuild one experiment
  python3 trajectory_dataset.py --historical-axis RUN_DIR      rebuild the 16 Nov real X run as a historical experiment
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fk_compare as fc                                    # MY model: fc.DH, fc.TCP_MM, fc.fkine_points (unchanged)

COMMON_ANALYSIS_DT = 0.020                                # s
MAX_INTERPOLATION_GAP = 0.040                             # s
XCHECK_MAX_DEG = 0.5                                      # two joint sources must agree (median) to be called consistent
PASS_MM, PASS_DEG = 0.5, 0.1                              # existing pass limits
CLOSE_TOL_MM = 0.5                                        # circle closure (ik_circle_complete_check default)
LAG_MAX_S, LAG_STEP_S = 1.0, 0.004
REST_TOL_DEG = 0.02                                       # 'at rest on the last motion point' (all joints)
AXES = 'xyz'
PLANES = {'XY': ([1, 0, 0], [0, 1, 0]), 'XZ': ([1, 0, 0], [0, 0, 1]), 'YZ': ([0, 1, 0], [0, 0, 1])}
MILESTONE_COLS = ['milestone', 'experiment', 'capture_monotonic_s', 'capture_wall_time', 'x_mm', 'y_mm', 'z_mm',
                  'rx_deg', 'ry_deg', 'rz_deg', 'J1_deg', 'J2_deg', 'J3_deg', 'J4_deg', 'J5_deg', 'J6_deg',
                  'feedback_source', 'measured_or_calculated', 'data_quality']
COMMON_COLS = (['t_common_s', 't_experiment_s', 'experiment_phase',
                'x_plan_mm', 'y_plan_mm', 'z_plan_mm', 'rx_plan_deg', 'ry_plan_deg', 'rz_plan_deg'] +
               ['J%d_cmd_deg' % j for j in range(1, 7)] + ['J%d_actual_deg' % j for j in range(1, 7)] +
               ['x_cmd_fk_mm', 'y_cmd_fk_mm', 'z_cmd_fk_mm', 'rx_cmd_fk_deg', 'ry_cmd_fk_deg', 'rz_cmd_fk_deg',
                'x_actual_fk_mm', 'y_actual_fk_mm', 'z_actual_fk_mm', 'rx_actual_fk_deg', 'ry_actual_fk_deg', 'rz_actual_fk_deg',
                'x_real_mm', 'y_real_mm', 'z_real_mm', 'rx_real_deg', 'ry_real_deg', 'rz_real_deg'] +
               ['J%d_error_deg' % j for j in range(1, 7)] +
               ['x_tracking_error_mm', 'y_tracking_error_mm', 'z_tracking_error_mm', 'position_error_mm', 'orientation_error_deg',
                'path_error_mm', 'radial_error_mm', 'feedback_gap_ms', 'actual_data_valid', 'actual_interpolated',
                'actual_source', 'data_quality_flag'])


# =============================================================== small helpers
def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], np.zeros((0, 0))
    head, body = rows[0], rows[1:]
    return head, np.array([[float(v) if v not in ('', 'nan') else np.nan for v in r] for r in body]).reshape(len(body), len(head))


def write_csv(path, head, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            w.writerow([fmt(v) for v in r])


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return '' if not np.isfinite(v) else '%.6f' % v
    return v


def rpy_to_R(rpy_deg):
    """R = Rz(rz) Ry(ry) Rx(rx), the JAKA app / MATLAB convention (= scipy extrinsic 'xyz')."""
    return Rotation.from_euler('xyz', np.radians(rpy_deg)).as_matrix()


def R_to_rpy(R):
    return np.degrees(fc.R2rpy(R))


def geodesic_deg(Ra, Rb):
    """Rotation angle between two orientations [deg]. atan2 form: accurate also for very small angles (acos is not)."""
    R = Ra.T @ Rb
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return math.degrees(math.atan2(np.linalg.norm(v), (np.trace(R) - 1) / 2))


def fk_pose(q_deg):
    """MY model (fk_compare.fkine_points, unchanged): joints [deg] -> x y z [mm], rx ry rz [deg], R."""
    _, T = fc.fkine_points(np.radians(q_deg))
    return np.hstack([T[:3, 3], R_to_rpy(T[:3, :3])]), T[:3, :3]


def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0, max=np.nan, min=np.nan, mean=np.nan, rms=np.nan, std=np.nan, max_abs=np.nan)
    return dict(n=len(v), max=v.max(), min=v.min(), mean=v.mean(), rms=math.sqrt(np.mean(v ** 2)), std=v.std(),
                max_abs=np.abs(v).max())


# =============================================================== resampling (the one rule set; MATLAB mirrors it)
def resample(t_src, Y, grid, max_gap=MAX_INTERPOLATION_GAP):
    """Y (N x m) sampled at t_src -> grid. Returns (Yg, flag, gap_ms). flag: VALID (a sample exactly on the row),
    INTERPOLATED (between two samples <= max_gap apart), MISSING (outside the data or a wider gap: NaN), INVALID (a
    neighbouring sample is not finite: NaN). Joint angles must be unwrapped by the caller."""
    t_src, Y = np.asarray(t_src, float), np.asarray(Y, float).reshape(len(t_src), -1)
    n, m = len(grid), Y.shape[1]
    Yg, flag, gap = np.full((n, m), np.nan), np.array(['MISSING'] * n, dtype=object), np.full(n, np.nan)
    if len(t_src) == 0:
        return Yg, flag, gap
    for i, g in enumerate(grid):
        k = int(np.searchsorted(t_src, g))
        if k < len(t_src) and abs(t_src[k] - g) < 1e-6:
            lo = hi = k
        elif k > 0 and abs(t_src[k - 1] - g) < 1e-6:
            lo = hi = k - 1
        elif k == 0 or k == len(t_src):
            continue                                       # outside the data: MISSING
        else:
            lo, hi = k - 1, k
        gap[i] = (t_src[hi] - t_src[lo]) * 1000 if hi != lo else 0.0
        if hi != lo and t_src[hi] - t_src[lo] > max_gap + 1e-9:
            continue                                       # a hole: MISSING, never bridged
        if not (np.all(np.isfinite(Y[lo])) and np.all(np.isfinite(Y[hi]))):
            flag[i] = 'INVALID'
            continue
        if hi == lo:
            Yg[i], flag[i] = Y[lo], 'VALID'
        else:
            u = (g - t_src[lo]) / (t_src[hi] - t_src[lo])
            Yg[i], flag[i] = Y[lo] + u * (Y[hi] - Y[lo]), 'INTERPOLATED'
    return Yg, flag, gap


def resample_rot(t_src, rpy_deg, grid, flag):
    """Orientation on the rows `flag` allows: slerp between the two original samples around each row."""
    out = np.full((len(grid), 3), np.nan)
    t_src = np.asarray(t_src, float)
    for i, g in enumerate(grid):
        if flag[i] not in ('VALID', 'INTERPOLATED'):
            continue
        k = int(np.searchsorted(t_src, g))
        lo, hi = (k, k) if k < len(t_src) and abs(t_src[k] - g) < 1e-6 else (max(k - 1, 0), min(k, len(t_src) - 1))
        if hi == lo:
            out[i] = rpy_deg[lo]
            continue
        R2 = Rotation.from_euler('xyz', np.radians([rpy_deg[lo], rpy_deg[hi]]))
        u = (g - t_src[lo]) / (t_src[hi] - t_src[lo])
        out[i] = R_to_rpy(Slerp([0.0, 1.0], R2)([u]).as_matrix()[0])
    return out


# =============================================================== loading
def load_raw(raw_dir):
    with open(os.path.join(raw_dir, 'events.json')) as f:
        ev = json.load(f)
    hc, C = read_csv(os.path.join(raw_dir, 'commanded.csv'))
    hp, P = read_csv(os.path.join(raw_dir, 'planned_pose.csv'))
    hj, J = read_csv(os.path.join(raw_dir, 'actual_joint_states.csv'))
    ctrl_path = os.path.join(raw_dir, 'actual_controller.csv')
    hk, K = read_csv(ctrl_path) if os.path.exists(ctrl_path) else ([], np.zeros((0, 13)))
    return dict(ev=ev, cmd=C, cmd_head=hc, plan=P, plan_head=hp, js=J, js_head=hj, ctrl=K, ctrl_head=hk)


def read_milestones(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def write_milestones(path, records):
    write_csv(path, MILESTONE_COLS, [[r.get(c, '') for c in MILESTONE_COLS] for r in records])


def milestone_vec(m):
    p = np.array([float(m[c]) for c in ['x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg']])
    q = np.array([float(m['J%d_deg' % j]) for j in range(1, 7)])
    return p, q


# =============================================================== source choice
def source_report(name, t, n_window, window):
    d = np.diff(t) * 1000 if len(t) > 1 else np.zeros(0)
    inw = (t >= window[0]) & (t <= window[1])
    dw = np.diff(t[inw]) * 1000 if inw.sum() > 1 else np.zeros(0)
    return dict(source=name, samples=len(t), samples_in_window=int(inw.sum()),
                rate_hz=(len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0,
                gap_median_ms=float(np.median(d)) if len(d) else np.nan, gap_p95_ms=float(np.percentile(d, 95)) if len(d) else np.nan,
                gap_max_ms=float(d.max()) if len(d) else np.nan, gaps_over_limit=int((d > MAX_INTERPOLATION_GAP * 1000).sum()),
                gap_max_in_window_ms=float(dw.max()) if len(dw) else np.nan,
                t_first_s=float(t[0]) if len(t) else np.nan, t_last_s=float(t[-1]) if len(t) else np.nan)


def choose_source(raw, grid_abs):
    """Pick ONE source for the actual joints. /joint_states unless the controller stream covers the motion better AND
    agrees with /joint_states (median) within XCHECK_MAX_DEG where both have data. Never mixes sources."""
    js, K = raw['js'], raw['ctrl']
    window = (grid_abs[0], grid_abs[-1])
    rep = {'js': source_report('/joint_states', js[:, 0] if len(js) else np.zeros(0), 0, window)}
    out = dict(source='/joint_states', t=js[:, 0] if len(js) else np.zeros(0), Q=js[:, 3:9] if len(js) else np.zeros((0, 6)),
               reports=rep, xcheck=None, reason='')
    if not len(K):
        out['reason'] = '/joint_states: the only joint source recorded'
        return out
    rep['ctrl'] = source_report('controller port 10000', K[:, 0], 0, window)
    # cross-check at the /joint_states sample times, both unwrapped, controller values only where its own gap rule holds
    Qk, fk, _ = resample(K[:, 0], np.unwrap(np.radians(K[:, 1:7]), axis=0), js[:, 0] if len(js) else np.zeros(0))
    ok = np.isin(fk, ['VALID', 'INTERPOLATED'])
    if ok.sum() >= 3:
        diff = np.degrees(np.abs(Qk[ok] - np.unwrap(np.radians(js[ok, 3:9]), axis=0))).max(axis=1)
        out['xcheck'] = dict(common_samples=int(ok.sum()), median_deg=float(np.median(diff)), max_deg=float(diff.max()))
    cov = {}
    for key, t in (('js', js[:, 0] if len(js) else np.zeros(0)), ('ctrl', K[:, 0])):
        _, f, _ = resample(t, np.zeros((len(t), 1)), grid_abs)
        cov[key] = float(np.isin(f, ['VALID', 'INTERPOLATED']).mean()) if len(grid_abs) else 0.0
    rep['js']['coverage'] = cov['js']; rep['ctrl']['coverage'] = cov['ctrl']
    agree = out['xcheck'] is not None and out['xcheck']['median_deg'] <= XCHECK_MAX_DEG
    if cov['ctrl'] > cov['js'] and agree:
        out.update(source='controller port 10000', t=K[:, 0], Q=K[:, 1:7],
                   reason='controller stream covers %.0f%% of the rows (/joint_states %.0f%%) and agrees with /joint_states '
                          '(median %.3f deg)' % (100 * cov['ctrl'], 100 * cov['js'], out['xcheck']['median_deg']))
    else:
        why = []
        if cov['ctrl'] <= cov['js']:
            why.append('it covers %.0f%% of the rows vs %.0f%% for /joint_states' % (100 * cov['ctrl'], 100 * cov['js']))
        if out['xcheck'] is None:
            why.append('fewer than 3 common samples to cross-check it')
        elif not agree:
            why.append('it disagrees with /joint_states by %.3f deg (median; limit %.1f)' % (out['xcheck']['median_deg'], XCHECK_MAX_DEG))
        out['reason'] = 'controller stream NOT used: ' + '; '.join(why)
    return out


# =============================================================== the common timeline
def build_timeline(raw, exp_info):
    ev = raw['ev']['events_rel_t0_s']
    t_ms, t_me = ev['motion_start_cmd'], ev['motion_end_cmd']
    t_end = ev.get('settle_end', t_me)
    if len(raw['js']):                                     # the recording stops a few ms before the settle-end event:
        t_end = min(t_end, max(float(raw['js'][-1, 0]), t_me))   # no grid row after the last feedback sample
    end_note = 'settling until the recording stopped'
    if 'timeline_end_cmd' in ev:                           # real arm with an end tail: stop at the measured REST on the last
        C_ = raw['cmd']                                    # motion point, before the J6 exit turn (found from the data)
        q_last = C_[C_[:, 8] == 2][-1, 2:8] if (C_[:, 8] == 2).any() else C_[-1, 2:8]
        J_ = raw['js']
        t_min = t_ms + 0.9 * (t_me - t_ms)                 # after the motion: a circle's end = the start of its hold
        at = np.all(np.abs(J_[:, 3:9] - q_last) < REST_TOL_DEG, axis=1) & (J_[:, 0] > t_min) if len(J_) else np.zeros(0, bool)
        ex = C_[C_[:, 8] == 4]
        dep = np.zeros(len(J_), bool)
        if len(ex) and len(J_):                            # the J6 exit turn starting: J6 leaves the end towards the exit
            sgn = np.sign(ex[-1, 7] - q_last[5])
            dep = (J_[:, 0] > t_min) & ((J_[:, 8] - q_last[5]) * sgn > REST_TOL_DEG)
        if at.any():
            t_end, end_note = float(J_[at][-1, 0]), 'end of the measured rest on the last motion point (before the J6 exit turn)'
        elif dep.any() and (J_[:, 0] < J_[dep][0, 0]).any():
            k_ = np.where(J_[:, 0] < J_[dep][0, 0])[0][-1]
            t_end = float(J_[k_, 0])
            end_note = ('the arm never settled within %.2f deg before the J6 exit turn (rest too short): cut at the start of the '
                        'turn, %.3f deg from the last motion point' % (REST_TOL_DEG, np.abs(J_[k_, 3:9] - q_last).max()))
        else:
            t_end, end_note = min(t_end, ev['timeline_end_cmd']), 'NO sample rests on the last motion point: cut at the command-clock rest end'
    n = int(math.floor((t_end - t_ms) / COMMON_ANALYSIS_DT + 1e-9)) + 1
    t_common = np.arange(n) * COMMON_ANALYSIS_DT
    g = t_ms + t_common                                    # rows on the goal-relative master clock
    phase = np.where(g <= t_me + 1e-9, 'motion', 'settle')
    if raw['ev'].get('line_then_circle'):                  # one move: line centre -> radius point, then the circle
        phase = np.where(g < raw['ev']['circle_start_cmd'] - 1e-9, 'radial_line', phase).astype(object)

    # commanded joints (24 ms, smooth): same rule; after the last point the controller holds the last one
    C = raw['cmd']
    Qc, fcmd, _ = resample(C[:, 1], np.unwrap(np.radians(C[:, 2:8]), axis=0), np.minimum(g, C[-1, 1]))
    Qc_deg = np.degrees(Qc)
    # planned pose: position linear, orientation slerp; held at the end pose while settling
    P = raw['plan']
    gp = np.clip(g, P[0, 0], P[-1, 0])
    pos = np.column_stack([np.interp(gp, P[:, 0], P[:, j]) for j in (1, 2, 3)])
    if len(P) > 1:
        rots = Slerp(P[:, 0], Rotation.from_euler('xyz', np.radians(P[:, 4:7])))(gp).as_matrix()
    else:
        rots = np.repeat(rpy_to_R(P[0, 4:7])[None], len(g), 0)
    plan = np.hstack([pos, np.array([R_to_rpy(R) for R in rots])])

    src = choose_source(raw, g)
    Qa, fa, gap = resample(src['t'], np.unwrap(np.radians(src['Q']), axis=0), g) if len(src['t']) else \
        (np.full((len(g), 6), np.nan), np.array(['MISSING'] * len(g), dtype=object), np.full(len(g), np.nan))
    Qa_deg = np.degrees(Qa)
    valid = np.isin(fa, ['VALID', 'INTERPOLATED'])

    # controller's own Cartesian pose (only if that stream is consistent); otherwise blank, never FK
    real = np.full((len(g), 6), np.nan)
    K = raw['ctrl']
    real_note = 'no controller stream recorded: x_real..rz_real blank'
    if len(K) and K.shape[1] >= 13 and np.isfinite(K[:, 7:13]).any():
        xc = src['xcheck']
        if xc is not None and xc['median_deg'] <= XCHECK_MAX_DEG:
            pr, fr, _ = resample(K[:, 0], K[:, 7:10], g)
            real[:, :3] = pr
            real[:, 3:] = resample_rot(K[:, 0], K[:, 10:13], g, fr)
            real_note = 'controller actual_position (port 10000), same gap rule; %d rows filled' % np.isfinite(real[:, 0]).sum()
        else:
            real_note = 'controller actual_position NOT used (its joints disagree with /joint_states or no cross-check): blank'
    elif len(K):
        real_note = 'controller stream has no actual_position column (older recording): x_real..rz_real blank'

    fk_c = np.full((len(g), 6), np.nan); fk_a = np.full((len(g), 6), np.nan)
    Rp = rots; Ra = [None] * len(g)
    for i in range(len(g)):
        if np.all(np.isfinite(Qc_deg[i])):
            fk_c[i] = fk_pose(Qc_deg[i])[0]
        if valid[i]:
            fk_a[i], Ra[i] = fk_pose(Qa_deg[i])
    jerr = Qa_deg - Qc_deg
    terr = fk_a[:, :3] - plan[:, :3]
    perr = np.linalg.norm(terr, axis=1)
    oerr = np.array([geodesic_deg(Rp[i], Ra[i]) if Ra[i] is not None else np.nan for i in range(len(g))])

    # path-based error: distance of the actual FK point to the planned path (dense polyline of the plan)
    PP = P[:, 1:4]
    path_err = np.array([seg_dist(fk_a[i, :3], PP) if valid[i] else np.nan for i in range(len(g))])
    radial = np.full(len(g), np.nan)
    if exp_info['kind'] == 'circle':
        C0, e1, e2, R0 = exp_info['centre_mm'], np.array(PLANES[exp_info['plane']][0], float), np.array(PLANES[exp_info['plane']][1], float), exp_info['radius_mm']
        d = fk_a[:, :3] - C0
        radial = np.hypot(d @ e1, d @ e2) - R0
        radial[phase == 'radial_line'] = np.nan            # the line to the radius point is not on the circle

    qflag = np.where(fa == 'VALID', 'VALID', np.where(fa == 'INTERPOLATED', 'INTERPOLATED', fa))
    rows = []
    t_exp0 = exp_info.get('t_experiment_zero_rel_t0')
    for i in range(len(g)):
        rows.append([t_common[i], (g[i] - t_exp0) if t_exp0 is not None else np.nan, phase[i], *plan[i], *Qc_deg[i],
                     *Qa_deg[i], *fk_c[i], *fk_a[i], *real[i], *jerr[i], *terr[i], perr[i], oerr[i], path_err[i], radial[i],
                     gap[i], int(valid[i]), int(fa[i] == 'INTERPOLATED'), src['source'], qflag[i]])
    tl = dict(rows=rows, t_common=t_common, g=g, phase=phase, plan=plan, Qc=Qc_deg, Qa=Qa_deg, fk_c=fk_c, fk_a=fk_a, real=real,
              jerr=jerr, terr=terr, perr=perr, oerr=oerr, path_err=path_err, radial=radial, gap=gap, valid=valid, flag=fa,
              src=src, real_note=real_note, t_ms=t_ms, t_me=t_me, t_end=t_end, end_note=end_note,
              q_cmd_end=(C[C[:, 8] == 2][-1, 2:8] if (C[:, 8] == 2).any() else C[-1, 2:8]))
    tl['lag'] = best_lag(tl, C)
    return tl


def seg_dist(p, P):
    """Shortest distance from point p to the polyline P (N x 3)."""
    if len(P) < 2:
        return float(np.linalg.norm(p - P[0]))
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.einsum('ij,ij->i', AB, AB)
    u = np.clip(np.einsum('ij,ij->i', p - A, AB) / np.where(L2 > 0, L2, 1), 0, 1)
    return float(np.sqrt(np.min(np.sum((A + u[:, None] * AB - p) ** 2, axis=1))))


def best_lag(tl, C):
    """Shift s of the commanded timeline that best matches the actual joints (RMS over valid motion rows). Reported
    separately; the primary results keep the lag in."""
    m = tl['valid'] & (tl['phase'] == 'motion')
    if m.sum() < 5:
        return dict(lag_s=np.nan, rms_deg=np.nan, note='too few valid motion rows')
    Qr = np.unwrap(np.radians(C[:, 2:8]), axis=0)
    best = None
    for s in np.arange(0.0, LAG_MAX_S + 1e-9, LAG_STEP_S):
        qc = np.degrees(np.column_stack([np.interp(tl['g'][m] - s, C[:, 1], Qr[:, j]) for j in range(6)]))
        rms = math.sqrt(np.mean((tl['Qa'][m] - qc) ** 2))
        if best is None or rms < best[1]:
            best = (s, rms)
    s = best[0]
    qc = np.degrees(np.column_stack([np.interp(tl['g'] - s, C[:, 1], Qr[:, j]) for j in range(6)]))
    pe = np.full(len(tl['g']), np.nan)
    for i in np.where(m)[0]:
        # lag-compensated position error: actual FK vs the FK of the shifted command (= the plan shifted in time)
        pe[i] = np.linalg.norm(tl['fk_a'][i, :3] - fk_pose(qc[i])[0][:3])
    at_limit = s >= LAG_MAX_S - 1e-9
    # playback period (report only): the driver asks for 3 x 8 ms per point; fits to real runs gave 24.5-26.5 ms
    per = None
    if len(C) > 3 and abs(np.median(np.diff(C[:, 1])) - 0.024) < 1e-6:
        k = C[:, 0]
        cand = []
        for p_ in np.arange(0.0235, 0.0271, 0.0005):
            for l_ in np.arange(-0.2, LAG_MAX_S + 1e-9, 0.01):
                qc_ = np.degrees(np.column_stack([np.interp(tl['g'][m] - l_, k * p_, Qr[:, j]) for j in range(6)]))
                cand.append((math.sqrt(np.mean((tl['Qa'][m] - qc_) ** 2)), p_, l_))
        r_, p_, l_ = min(cand)
        per = dict(period_s=p_, lag_s=l_, rms_deg=r_)
    return dict(lag_s=s, rms_deg=best[1], pos_err_comp=pe, period_fit=per,
                note='at the search limit, the lag may be larger' if at_limit else '')


# =============================================================== analysis of milestones + timeline
def analyse(exp_info, milestones, tl):
    res, kind = {}, exp_info['kind']
    ms = {m['milestone']: m for m in milestones}
    mo = tl['phase'] == 'motion'
    res['tracking'] = {k: stats(v[mo]) for k, v in (
        ('position_error_mm', tl['perr']), ('orientation_error_deg', tl['oerr']), ('path_error_mm', tl['path_err']),
        ('x_tracking_error_mm', tl['terr'][:, 0]), ('y_tracking_error_mm', tl['terr'][:, 1]), ('z_tracking_error_mm', tl['terr'][:, 2]),
        *[('J%d_error_deg' % (j + 1), tl['jerr'][:, j]) for j in range(6)])}
    # PATH-based quantities over the whole recorded path (motion + settling): the arm trails the command by ~0.6-1.5 s, so
    # it finishes its path after the command-clock end. TIME-based ones (above) stay on the commanded motion window.
    res['tracking']['path_error_mm'] = stats(tl['path_err'])
    if kind == 'circle':
        res['tracking']['radial_error_mm'] = stats(tl['radial'])
    if isinstance(tl['lag'].get('pos_err_comp'), np.ndarray):
        res['tracking']['position_error_lag_compensated_mm'] = stats(tl['lag']['pos_err_comp'][mo])
    mfk = np.isfinite(tl['real'][:, 0]) & tl['valid']
    if mfk.any():
        res['tracking']['real_minus_actual_fk_mm'] = stats(np.linalg.norm(tl['real'][mfk, :3] - tl['fk_a'][mfk, :3], axis=1))
    # milestone FK check: MY model FK of the reached joints vs the reached pose
    res['milestone_fk'] = {}
    for name, m in ms.items():
        if m.get('measured_or_calculated', '').startswith('measured'):
            p, q = milestone_vec(m)
            f, Rf = fk_pose(q)
            res['milestone_fk'][name] = dict(pos_err_mm=float(np.linalg.norm(p[:3] - f[:3])), rot_err_deg=geodesic_deg(rpy_to_R(p[3:]), Rf),
                                             dxyz=p[:3] - f[:3])
    if kind == 'axis':
        ia = AXES.index(exp_info['axis'].lower())
        if 'Axis_Start' in ms and 'Axis_End' in ms:
            ps, qs = milestone_vec(ms['Axis_Start']); pe, qe = milestone_vec(ms['Axis_End'])
            d = pe[:3] - ps[:3]
            want = np.zeros(3); want[ia] = exp_info['dist_mm']
            res['axis'] = dict(planned_displacement_mm=want, actual_displacement_mm=d, displacement_error_mm=float(d[ia] - want[ia]),
                               cross_axis_drift_mm={AXES[k]: float(d[k]) for k in range(3) if k != ia},
                               length_mm=float(np.linalg.norm(d)), orientation_change_deg=geodesic_deg(rpy_to_R(ps[3:]), rpy_to_R(pe[3:])),
                               end_offset_mm=float(np.linalg.norm(pe[:3] - (ps[:3] + want))), joint_travel_deg=qe - qs)
            if exp_info.get('typed_start') is not None:
                res['axis']['start_offset_mm'] = float(np.linalg.norm(ps[:3] - np.asarray(exp_info['typed_start'][:3])))
            res['axis'].update(end_split(tl, qe, pe, ps, want))
            a = res['axis']
            a['result'] = 'PASS' if abs(a['displacement_error_mm']) <= PASS_MM and a['end_offset_mm'] <= PASS_MM and \
                a['orientation_change_deg'] <= PASS_DEG else 'FAIL'
    elif exp_info.get('line_then_circle'):
        if 'Circle_Centre' in ms and 'Circle_End' in ms:
            pc, qc_ = milestone_vec(ms['Circle_Centre']); pe, qe = milestone_vec(ms['Circle_End'])
            e1, e2 = (np.array(v, float) for v in PLANES[exp_info['plane']])
            nrm, R0 = np.cross(e1, e2), exp_info['radius_mm']
            D = pe[:3] - pc[:3]
            target = pc[:3] + R0 * e1
            c = dict(delta_mm=D, radius_error_mm=float(np.linalg.norm(D) - R0), out_of_plane_mm=float(D @ nrm),
                     direction_error_deg=math.degrees(math.atan2(np.linalg.norm(np.cross(D, e1)), D @ e1)),
                     orientation_error_deg=geodesic_deg(rpy_to_R(pc[3:]), rpy_to_R(pe[3:])),
                     drpy_deg=(pe[3:] - pc[3:] + 180) % 360 - 180, end_vs_target_mm=float(np.linalg.norm(pe[:3] - target)))
            c['reached'] = 'REACHED' if c['end_vs_target_mm'] <= PASS_MM and c['orientation_error_deg'] <= PASS_DEG else 'NOT REACHED'
            fm = fk_pose(qe)[0][:3] - fk_pose(qc_)[0][:3]          # MY model, the joints REALLY reached
            c.update(model_reached_radius_error_mm=float(np.linalg.norm(fm) - R0),
                     real_minus_model_reached_mm=float(np.linalg.norm(D) - np.linalg.norm(fm)))
            v = tl['valid'] & (tl['phase'] != 'radial_line')
            if v.sum() >= 10:
                P = tl['fk_a'][v, :3]
                cc, rr, tilt, flat = fit_circle(P, nrm)
                c.update(fit_radius_mm=rr, fit_radius_error_mm=rr - R0, fit_centre_shift_mm=cc - np.asarray(exp_info['centre_mm']),
                         fit_plane_tilt_deg=tilt, flatness_mm=flat, executed_turn_deg=turn_deg(P, cc, e1, e2))
            c.update(end_split(tl, qe, pe, pc, R0 * e1))
            turn = c.get('executed_turn_deg')
            if turn is None or abs(abs(turn) - 360) > 5:
                c['result'] = 'INCOMPLETE'
                c['why'] = 'the recorded circle part does not turn 360 deg (%s)' % ('no fit' if turn is None else '%.1f deg' % turn)
            else:
                c['result'] = 'PASS' if c['reached'] == 'REACHED' else 'FAIL'
            res['circle'] = c
    else:
        need = ('Circle_Centre', 'Circle_Radius_Start', 'Circle_End')
        if all(k in ms for k in need):
            pc, qc_ = milestone_vec(ms['Circle_Centre']); pr, qr = milestone_vec(ms['Circle_Radius_Start']); pe, qe = milestone_vec(ms['Circle_End'])
            e1, e2 = (np.array(v, float) for v in PLANES[exp_info['plane']])
            nrm = np.cross(e1, e2)
            d = pr[:3] - pc[:3]
            close = pe[:3] - pr[:3]
            c = dict(radius_3d_mm=float(np.linalg.norm(d)), radius_in_plane_mm=float(math.hypot(d @ e1, d @ e2)),
                     start_out_of_plane_mm=float(d @ nrm), radius_start_error_mm=float(np.linalg.norm(d) - exp_info['radius_mm']),
                     closure_mm=float(np.linalg.norm(close)), closure_dxyz=close,
                     closure_rot_deg=geodesic_deg(rpy_to_R(pr[3:]), rpy_to_R(pe[3:])), closure_joint_deg=float(np.abs(qe - qr).max()))
            v = tl['valid']                                # the whole recorded path (see above)
            if v.sum() >= 10:
                P = tl['fk_a'][v, :3]
                cc, rr, tilt, flat = fit_circle(P, nrm)
                c.update(fit_radius_mm=rr, fit_radius_error_mm=rr - exp_info['radius_mm'], fit_centre_shift_mm=cc - pc[:3],
                         fit_plane_tilt_deg=tilt, flatness_mm=flat, executed_turn_deg=turn_deg(P, cc, e1, e2))
            c.update(end_split(tl, qe, pe, pr, np.zeros(3)))
            turn = c.get('executed_turn_deg')
            if turn is None or abs(abs(turn) - 360) > 5:
                c['result'] = 'INCOMPLETE'
                c['why'] = 'the recorded path does not turn 360 deg (%s): the circle was not completed or not recorded' % (
                    'no fit' if turn is None else '%.1f deg' % turn)
            else:
                c['result'] = 'PASS' if c['closure_mm'] <= CLOSE_TOL_MM and c['closure_rot_deg'] <= PASS_DEG and \
                    abs(c['fit_radius_error_mm']) <= PASS_MM else 'FAIL'
            res['circle'] = c
    # data quality
    f = tl['flag']
    res['quality'] = dict(rows=len(f), rows_motion=int(mo.sum()), valid=int((f == 'VALID').sum()), interpolated=int((f == 'INTERPOLATED').sum()),
                          missing=int((f == 'MISSING').sum()), invalid=int((f == 'INVALID').sum()),
                          missing_in_motion=int(((f == 'MISSING') | (f == 'INVALID'))[mo].sum()),
                          max_gap_ms=float(np.nanmax(tl['gap'])) if np.isfinite(tl['gap']).any() else np.nan)
    acc = res.get('axis', res.get('circle', {})).get('result', 'INCOMPLETE')
    q = res['quality']
    outcome = exp_info.get('_outcome')
    res['completeness'] = dict(controller_outcome=outcome, recording_end_s=tl['t_end'], motion_end_cmd_s=tl['t_me'], end_note=tl['end_note'])
    if outcome not in (None, 'arrived') or tl['t_end'] < tl['t_me'] - 1e-6:
        res['completeness']['why'] = ('the motion did not complete (controller outcome: %s)' % outcome if outcome not in (None, 'arrived')
                                      else 'the recording ends %.2f s before the commanded motion end' % (tl['t_me'] - tl['t_end']))
        acc = 'INCOMPLETE'
    if acc == 'INCOMPLETE' or q['rows_motion'] == 0 or q['missing_in_motion'] > 0.5 * q['rows_motion']:
        overall = 'FAIL' if acc == 'FAIL' else 'INCOMPLETE'
    elif acc == 'FAIL':
        overall = 'FAIL'
    elif q['missing_in_motion'] > 0:
        overall = 'WARN'
    else:
        overall = 'PASS'
    res['overall'] = overall
    return res


def end_split(tl, q_end_app, p_end_app, p_start_app, want):
    """Split the end error: (1) the arm STOPPED SHORT of the commanded last point (seen through MY model: FK(reached
    joints) - FK(commanded joints)), (2) controller vs MY model at the reached joints (app pose - MY FK(reached joints))."""
    q_cmd_end = tl['q_cmd_end']                            # the last commanded motion point, from Raw_Commanded
    f_reached, f_cmd = fk_pose(q_end_app)[0][:3], fk_pose(q_cmd_end)[0][:3]
    short, model = f_reached - f_cmd, p_end_app[:3] - f_reached
    dq = q_end_app - q_cmd_end
    return dict(end_joints_minus_commanded_deg=dq, end_joint_shortfall_max_deg=float(np.abs(dq).max()),
                stopped_short_mm=short, stopped_short_norm_mm=float(np.linalg.norm(short)),
                model_vs_controller_at_end_mm=model, model_vs_controller_at_end_norm_mm=float(np.linalg.norm(model)),
                commanded_end_fk_minus_target_mm=f_cmd - (p_start_app[:3] + want))


def fit_circle(P, nrm):
    """SVD plane + Kasa circle in that plane. Returns centre [mm], radius, plane tilt vs the commanded normal [deg],
    flatness (largest distance from the fitted plane) [mm]."""
    c0 = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c0)
    n = Vt[2]; u, v = Vt[0], Vt[1]
    x, y = (P - c0) @ u, (P - c0) @ v
    A = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    xc, yc = sol[0] / 2, sol[1] / 2
    r = math.sqrt(sol[2] + xc ** 2 + yc ** 2)
    tilt = math.degrees(math.acos(min(1.0, abs(n @ nrm))))
    return c0 + xc * u + yc * v, r, tilt, float(np.abs((P - c0) @ n).max())


def turn_deg(P, c, e1, e2):
    ang = np.unwrap(np.arctan2((P - c) @ e2, (P - c) @ e1))
    return float(np.degrees(ang[-1] - ang[0]))


# =============================================================== automated checks
def qc_checks(exp_info, milestones, raw, tl, res):
    """Every check of the task list that applies to this experiment: (no, check, PASS/WARN/FAIL/N/A, detail)."""
    out, kind = [], exp_info['kind']
    ms = {m['milestone']: m for m in milestones}
    ev = raw['ev']['events_rel_t0_s']
    C, P = raw['cmd'], raw['plan']

    def add(no, text, ok, detail, warn=False):
        out.append((no, text, 'N/A' if ok is None else ('PASS' if ok else ('WARN' if warn else 'FAIL')), detail))

    meas = lambda n: n in ms and ms[n].get('measured_or_calculated', '').startswith('measured')
    if kind == 'axis':
        add(1, 'Axis start captured after positioning', meas('Axis_Start'), ms.get('Axis_Start', {}).get('data_quality', 'missing'))
        p0 = P[0, 1:4]
        if 'Axis_Start' in ms:
            ps, _ = milestone_vec(ms['Axis_Start'])
            add(2, 'Axis trajectory starts at the reached start pose', bool(np.linalg.norm(p0 - ps[:3]) < 1e-3),
                'planned first point - Axis_Start = %.4f mm' % np.linalg.norm(p0 - ps[:3]))
        else:
            add(2, 'Axis trajectory starts at the reached start pose', False, 'no Axis_Start milestone')
        dP = P[-1, 1:4] - P[0, 1:4]
        ia = AXES.index(exp_info['axis'].lower())
        add(3, 'Axis endpoint is +%g mm along %s' % (exp_info['dist_mm'], exp_info['axis'].upper()),
            bool(abs(dP[ia] - exp_info['dist_mm']) < 1e-3 and np.linalg.norm(np.delete(dP, ia)) < 1e-3),
            'planned displacement %s mm' % np.array2string(dP, precision=4))
        add(4, 'No positioning trajectory in the axis continuous data', bool(tl['t_common'][0] == 0 and abs(tl['g'][0] - ev['motion_start_cmd']) < 1e-9),
            'timeline starts at motion_start_cmd = %.3f s after the goal (ramp %.2f s + hold %.2f s excluded)' %
            (ev['motion_start_cmd'], raw['ev']['t_ramp_s'], raw['ev']['t_hold_s']))
        for no in range(5, 13):
            add(no, 'circle check', None, 'axis experiment')
    else:
        add(5, 'Circle centre positioning performed', meas('Circle_Centre'), ms.get('Circle_Centre', {}).get('data_quality', 'missing'))
        add(6, 'Centre reached pose and joints captured', meas('Circle_Centre'), '')
        if exp_info.get('line_then_circle'):
            add(7, 'Centre-to-radius positioning', None, 'one move: the line to the radius point is part of the recorded trajectory '
                '(experiment_phase = radial_line), no separate positioning')
            add(8, 'Radius-start milestone', None, 'not read: the arm passes the radius point inside the one move')
        else:
            add(7, 'Centre-to-radius positioning performed', meas('Circle_Radius_Start'), ms.get('Circle_Radius_Start', {}).get('data_quality', 'missing'))
            add(8, 'Radius-start reached pose and joints captured', meas('Circle_Radius_Start'), '')
        add(9, 'No positioning trajectory in the circle continuous data', bool(abs(tl['g'][0] - ev['motion_start_cmd']) < 1e-9),
            'timeline starts at motion_start_cmd; centre and radius moves write no continuous data')
        if meas('Circle_Radius_Start'):
            pr, _ = milestone_vec(ms['Circle_Radius_Start'])
            dd = float(np.linalg.norm(P[0, 1:4] - pr[:3]))
            add(10, 'Circle starts at the reached radius-start pose', dd <= PASS_MM,
                'planned first circle point - Circle_Radius_Start = %.3f mm (the ramp before the circle closes it; centre = the '
                'reached centre and R = %g are kept, so a non-zero value is the radial positioning error, reported not hidden)'
                % (dd, exp_info['radius_mm']), warn=True)
        turn = res.get('circle', {}).get('executed_turn_deg')
        Pc = P[P[:, 0] >= raw['ev']['circle_start_cmd'] - 1e-9] if raw['ev'].get('line_then_circle') else P
        plan_turn = turn_deg(Pc[:, 1:4], exp_info['centre_mm'], *(np.array(v, float) for v in PLANES[exp_info['plane']]))
        add(11, 'Exactly one revolution', bool(abs(abs(plan_turn) - 360) < 0.5),
            'planned %.2f deg, executed (actual FK) %s' % (plan_turn, '%.2f deg' % turn if turn is not None else 'n/a'))
        c = res.get('circle')
        if exp_info.get('line_then_circle'):
            add(12, 'End at centre + R u (REACHED)', None if c is None else c['reached'] == 'REACHED',
                'end - target %s' % ('%.3f mm, orientation %.4f deg' % (c['end_vs_target_mm'], c['orientation_error_deg']) if c else 'not measured'))
        else:
            add(12, 'Circle returns to its start', None if c is None else c['closure_mm'] <= CLOSE_TOL_MM,
                'closure %s' % ('%.3f mm' % c['closure_mm'] if c else 'not measured'))
        for no in range(1, 5):
            add(no, 'axis check', None, 'circle experiment')
    # motion parameters from the plan itself
    tp = P[:, 0]
    v = np.linalg.norm(np.gradient(P[:, 1:4], tp, axis=0), axis=1)
    acc = np.gradient(v, tp)
    add(13, 'Max Cartesian speed <= %g mm/s' % exp_info['vmax'], bool(v.max() <= exp_info['vmax'] * 1.02), 'planned peak %.2f mm/s' % v.max())
    add(14, 'Max Cartesian acceleration <= %g mm/s^2' % exp_info['amax'], bool(np.abs(acc).max() <= exp_info['amax'] * 1.10),
        'planned peak %.1f mm/s^2 (finite difference of 24 ms samples)' % np.abs(acc).max(), warn=True)
    dtc = np.median(np.diff(C[:, 1]))
    add(15, 'Sample interval 20 ms', False,
        'analysis grid = %.0f ms (exact). COMMANDED points are %.0f ms apart: moveit_server plays a point in int(dt/8 ms) '
        'controller cycles, so 20 ms points would play in 16 ms and run 25%% too fast (62.5 mm/s). Kept at 24 ms.'
        % (COMMON_ANALYSIS_DT * 1000, dtc * 1000), warn=True)
    if kind == 'circle':
        nom = exp_info.get('radius_nominal_mm', exp_info['radius_mm'])
        add(16, 'Circle radius %g mm (nominal)' % nom, bool(abs(nom - 100) < 1e-9),
            'nominal %g mm; circle run with R = %.3f mm = the radius the arm really moved from the reached centre (%s)'
            % (nom, exp_info['radius_mm'], exp_info.get('radius_source', 'nominal')))
        add(17, 'Direction = existing CCW convention', bool(plan_turn > 0) if exp_info.get('dir', 'ccw') == 'ccw' else bool(plan_turn < 0),
            'planned turn %+.1f deg about the plane normal (XY +Z, XZ -Y, YZ +X)' % plan_turn)
    else:
        add(16, 'circle radius', None, 'axis experiment'); add(17, 'circle direction', None, 'axis experiment')
    # data collection
    add(18, 'Milestones stored separately', True, 'milestones.csv / Milestone_Poses sheet, never resampled')
    add(19, 'Continuous data starts at the motion-start event', bool(abs(tl['g'][0] - ev['motion_start_cmd']) < 1e-9), 't_common 0 = motion_start_cmd')
    nst = np.isfinite(raw['js'][:, 2]).sum() if len(raw['js']) else 0
    add(20, 'Actual feedback timestamps preserved', bool(len(raw['js']) and nst == len(raw['js'])),
        '%d of %d /joint_states samples keep their ROS header stamp%s' % (nst, len(raw['js']),
        '' if nst == len(raw['js']) else ' (older recording: only the converted master time was saved)'), warn=True)
    r = tl['src']['reports']['js']
    add(21, 'Feedback rate measured', True, '/joint_states %.1f Hz, median gap %.1f ms%s' % (r['rate_hz'], r['gap_median_ms'],
        ('; controller stream %.2f Hz' % tl['src']['reports']['ctrl']['rate_hz']) if 'ctrl' in tl['src']['reports'] else ''))
    q = res['quality']
    add(22, 'Missing feedback identifiable', True, '%d MISSING, %d INVALID rows flagged; max gap %.1f ms' % (q['missing'], q['invalid'], q['max_gap_ms']))
    bridged = np.isfinite(tl['gap']) & (tl['gap'] > MAX_INTERPOLATION_GAP * 1000 + 1e-6) & tl['valid']
    add(23, 'Gaps > %.0f ms not interpolated' % (MAX_INTERPOLATION_GAP * 1000), not bridged.any(), '%d rows bridged a long gap' % bridged.sum())
    fake = np.isfinite(tl['Qa'][:, 0]) & ~tl['valid']
    add(24, 'No FK or fill labelled as actual', not fake.any(), 'actual joints only on VALID/INTERPOLATED rows; x_real only from the controller')
    add(25, 'Raw data unchanged', True, 'Raw_* sheets are the files in dataset_raw/ as recorded')
    add(26, 'Common timeline starts at the trajectory start', bool(tl['t_common'][0] == 0), '')
    add(27, 'Common time step 0.020 s', bool(np.allclose(np.diff(tl['t_common']), COMMON_ANALYSIS_DT)), '')
    add(28, 'One master clock', True, raw['ev'].get('master_clock', 'time.monotonic()'))
    add(29, 'Identical time arrays for all sources', True, 'every column of Common_Timeline_20ms is evaluated on the same rows')
    add(30, 'Row count', len(tl['rows']) == len(tl['t_common']), '%d rows' % len(tl['rows']))
    add(31, 'Python = MATLAB interpolation', None, 'see matlab_compare.csv when compare_matlab_python.py has been run')
    add(32, 'Lag not removed from primary results', True, 'best-fit lag %s reported separately' %
        ('%.0f ms' % (tl['lag']['lag_s'] * 1000) if np.isfinite(tl['lag']['lag_s']) else 'n/a'))
    add(33 if kind == 'axis' else 34, 'Errors use the reached start' if kind == 'axis' else 'Circle geometry uses the reached centre + radius start',
        True, 'milestone-based')
    add(35, 'Closure = Circle_End vs Circle_Radius_Start', True if kind == 'circle' else None, '')
    add(36, 'Positioning excluded from tracking errors', True, 'tracking statistics use motion rows only')
    add(37, 'Units consistent', True, 'mm, deg, s throughout')
    comp = res.get('completeness', {})
    add(39, 'Motion completed (not ended early by the driver)', comp.get('controller_outcome') in (None, 'arrived'),
        'controller outcome %s' % comp.get('controller_outcome'))
    add(40, 'Recording covers the whole motion', tl['t_end'] >= tl['t_me'] - 1e-6,
        'timeline ends %.2f s, motion ends %.2f s (command clock): %s' % (tl['t_end'], tl['t_me'], tl['end_note']))
    sp = res.get('axis', res.get('circle', {})).get('end_joint_shortfall_max_deg')
    add(41, 'Arm reached the commanded last point (driver did not cut the end)', None if sp is None else sp <= 0.01,
        'largest |reached - commanded| end joint %s' % ('%.3f deg' % sp if sp is not None else 'n/a'), warn=True)
    covered = q['rows_motion'] - q['missing_in_motion']
    add(38, 'Feedback covers the motion', q['missing_in_motion'] == 0, '%d of %d motion rows have actual feedback' % (covered, q['rows_motion']),
        warn=covered > 0.5 * q['rows_motion'])
    return sorted(out, key=lambda x: x[0])


# =============================================================== write everything
def build(exp_dir, raw_dir=None, verbose=True):
    """exp_dir holds experiment.json + milestones.csv (+ events.csv); raw_dir = the motion's dataset_raw/."""
    with open(os.path.join(exp_dir, 'experiment.json')) as f:
        exp_info = json.load(f)
    raw_dir = raw_dir or os.path.join(exp_dir, exp_info['raw_dir'])
    milestones = read_milestones(os.path.join(exp_dir, 'milestones.csv'))
    out = os.path.join(exp_dir, 'dataset')
    os.makedirs(out, exist_ok=True)
    write_milestones(os.path.join(out, 'Milestone_Poses.csv'), milestones)
    if not os.path.exists(os.path.join(raw_dir, 'events.json')):
        res = dict(overall='INCOMPLETE', reason='no continuous data: the experimental motion was not recorded')
        with open(os.path.join(out, 'summary.json'), 'w') as f:
            json.dump(jsonable(dict(experiment=exp_info, results=res)), f, indent=1)
        if verbose:
            print('[dataset] %s: INCOMPLETE (no dataset_raw/events.json)' % exp_info['name'])
        return dict(exp=exp_info, res=res, tl=None, qc=[], raw=None, milestones=milestones, out=out)
    raw = load_raw(raw_dir)
    ev_raw = raw['ev']
    if exp_info['kind'] == 'circle' and ev_raw.get('circle_centre_model_mm') is not None:
        # the circle that was COMMANDED (MY model, started at the actual joints): radial errors are measured from it
        exp_info['centre_app_mm'] = exp_info.get('centre_mm')
        exp_info['centre_mm'] = ev_raw['circle_centre_model_mm']
        exp_info['radius_mm'] = ev_raw.get('circle_radius_mm', exp_info.get('radius_mm'))
        exp_info['start_from'] = ev_raw.get('circle_start_from')
        exp_info['line_then_circle'] = bool(ev_raw.get('line_then_circle'))
    if 'circle' == exp_info['kind'] and 'centre_mm' not in exp_info:
        exp_info['centre_mm'] = milestone_vec({m['milestone']: m for m in milestones}['Circle_Centre'])[0][:3].tolist()
    if 'centre_mm' in exp_info:
        exp_info['centre_mm'] = np.asarray(exp_info['centre_mm'], float)
    exp_info['_outcome'] = raw['ev']['events_rel_t0_s'].get('outcome')
    tl = build_timeline(raw, exp_info)
    res = analyse(exp_info, milestones, tl)
    qc = qc_checks(exp_info, milestones, raw, tl, res)

    write_csv(os.path.join(out, 'Common_Timeline_20ms.csv'), COMMON_COLS, tl['rows'])
    write_csv(os.path.join(out, 'Raw_Planned.csv'), raw['plan_head'], raw['plan'])
    write_csv(os.path.join(out, 'Raw_Commanded.csv'), raw['cmd_head'], raw['cmd'])
    ra = [['/joint_states', *r] for r in raw['js']] + [['controller port 10000', r[0], np.nan, np.nan, *r[1:7]] for r in raw['ctrl']]
    write_csv(os.path.join(out, 'Raw_Actual.csv'), ['source'] + raw['js_head'], ra)
    if len(raw['ctrl']):
        write_csv(os.path.join(out, 'Raw_Actual_Controller.csv'), raw['ctrl_head'], raw['ctrl'])
    info = resampling_info(raw, tl)
    write_csv(os.path.join(out, 'Resampling_Info.csv'), ['item', 'value'], info)
    write_csv(os.path.join(out, 'Error_Analysis.csv'), ['quantity', 'unit', 'n', 'max', 'min', 'mean', 'rms', 'std', 'max_abs'],
              error_rows(res))
    write_csv(os.path.join(out, 'QC_Checks.csv'), ['no', 'check', 'result', 'detail'], qc)
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(jsonable(dict(experiment=exp_info, results=res, lag=dict(lag_s=tl['lag']['lag_s'], rms_deg=tl['lag']['rms_deg'], period_fit=tl['lag'].get('period_fit'),
                                                                         note=tl['lag'].get('note', '')),
                                source=dict(used=tl['src']['source'], reason=tl['src']['reason'], xcheck=tl['src']['xcheck'],
                                            reports=tl['src']['reports'], real_pose=tl['real_note']))), f, indent=1)
    if verbose:
        q = res['quality']
        print('[dataset] %s: %s | %d rows (motion %d) | valid %d, interpolated %d, missing %d | source %s | QC: %d PASS, %d WARN, %d FAIL'
              % (exp_info['name'], res['overall'], q['rows'], q['rows_motion'], q['valid'], q['interpolated'], q['missing'],
                 tl['src']['source'], *[sum(1 for c in qc if c[2] == k) for k in ('PASS', 'WARN', 'FAIL')]))
        for c in qc:
            if c[2] in ('WARN', 'FAIL'):
                print('   [%s] %d %s: %s' % (c[2], c[0], c[1], c[3]))
    return dict(exp=exp_info, res=res, tl=tl, qc=qc, raw=raw, milestones=milestones, out=out)


def resampling_info(raw, tl):
    ev, src = raw['ev'], tl['src']
    rows = [('master clock', ev.get('master_clock', '')), ('t0 (goal sent), monotonic [s]', ev.get('t0_monotonic', '')),
            ('t0 wall clock [unix s]', ev.get('t0_wall_unix', '')), ('ROS time - monotonic [s]', ev.get('ros_minus_monotonic_s', '')),
            ('ROS stamp note', ev.get('note_ros', '')), ('trajectory start event', 'motion_start_cmd = %.4f s after the goal' % tl['t_ms']),
            ('trajectory end event', 'motion_end_cmd = %.4f s' % tl['t_me']), ('settle end', '%.4f s' % tl['t_end']),
            ('ramp / hold before the motion [s]', '%.3f / %.3f (excluded from the timeline)' % (ev.get('t_ramp_s', np.nan), ev.get('t_hold_s', np.nan))),
            ('common time step [s]', COMMON_ANALYSIS_DT), ('common rows', len(tl['t_common'])),
            ('interpolation', 'linear between the two original samples around a row (joints unwrapped); orientation slerp'),
            ('max interpolation gap [s]', MAX_INTERPOLATION_GAP), ('commanded points', len(raw['cmd'])),
            ('commanded interval [ms]', '%.1f' % (np.median(np.diff(raw['cmd'][:, 1])) * 1000)), ('planned samples', len(raw['plan'])),
            ('actual source used', src['source']), ('source choice', src['reason']), ('x_real..rz_real', tl['real_note'])]
    for key, r in src['reports'].items():
        for k, v in r.items():
            rows.append(('%s: %s' % (r['source'], k), v))
    if src['xcheck']:
        rows.append(('cross-check controller vs /joint_states', 'median %.3f deg, max %.3f deg on %d samples' %
                     (src['xcheck']['median_deg'], src['xcheck']['max_deg'], src['xcheck']['common_samples'])))
    f = tl['flag']
    for k in ('VALID', 'INTERPOLATED', 'MISSING', 'INVALID'):
        rows.append(('rows %s' % k, int((f == k).sum())))
    rows.append(('best-fit lag [s] (reported only)', tl['lag']['lag_s']))
    pf = tl['lag'].get('period_fit')
    if pf:
        rows.append(('fitted controller playback period [ms] (report only; nominal 24)', '%.1f (with lag %.0f ms, RMS %.3f deg)'
                     % (pf['period_s'] * 1000, pf['lag_s'] * 1000, pf['rms_deg'])))
    rows.append(('timeline end', tl['end_note']))
    return rows


def error_rows(res):
    unit = lambda k: 'deg' if k.endswith('_deg') else 'mm'
    rows = [[k, unit(k), s['n'], s['max'], s['min'], s['mean'], s['rms'], s['std'], s['max_abs']] for k, s in res['tracking'].items()]
    for name, d in res.get('milestone_fk', {}).items():
        rows.append(['%s: reached pose - MY FK(reached joints), position' % name, 'mm', 1, d['pos_err_mm'], '', '', '', '', ''])
        rows.append(['%s: reached pose - MY FK(reached joints), rotation' % name, 'deg', 1, d['rot_err_deg'], '', '', '', '', ''])
    for k, v in res.get('axis', res.get('circle', {})).items():
        if isinstance(v, (float, int, np.floating)):
            rows.append([k, 'deg' if 'deg' in k else ('mm' if 'mm' in k else ''), 1, v, '', '', '', '', ''])
        elif isinstance(v, dict):
            for kk, vv in v.items():
                rows.append(['%s %s' % (k, kk), 'mm', 1, vv, '', '', '', '', ''])
    return rows


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# =============================================================== historical baseline (16 Nov real X run)
def historical_axis(run_dir, out_root):
    """Rebuild the 16 Nov real X run (old recording format) as an experiment folder, without changing its files:
    commanded = axis_move.with_ramp of its planned joints exactly as sent (old 0.5 s hold), actual = its /joint_states
    raw file (times already on the master clock relative to the goal; ROS stamps were not saved then), controller =
    its 3-sample raw_ctrl file (joints only). Milestones = the app values typed in that run."""
    import glob, re
    import axis_move as am
    move = sorted(glob.glob(os.path.join(run_dir, 'move_1_*')))[0]
    rep = open(os.path.join(move, 'report.txt')).read()
    top = open(os.path.join(run_dir, 'report.txt')).read()
    typed = re.findall(r'typed: ([-\d. ]+)\n', top)
    s_pose, s_joints, e_pose, e_joints = [np.array(v.split(), float) for v in typed[:4]]
    first_pose, first_joints = [np.array(v.split(), float) for v in re.search(
        r'target pose \(app\) : ([-\d. ]+)\napp joints \[deg\]  : ([-\d. ]+)', top).groups()]
    hp, Pl = read_csv(os.path.join(move, 'planned.csv'))
    Q = np.radians(Pl[:, 1:7])
    t_all, Q_all, t_ramp, t_hold = am.with_ramp(Pl[:, 0], Q, np.radians(s_joints), real=False)   # the 0.5 s hold it really had
    exp_dir = os.path.join(out_root, 'axis_X_historical_2026-11-16')
    raw_dir = os.path.join(exp_dir, 'dataset_raw')
    os.makedirs(raw_dir, exist_ok=True)
    meta = am.dataset_meta('axis', t_all, Q_all, True, t_ramp, t_hold, Pl[:, 0],
                           np.column_stack([Pl[:, 7:10], np.tile(s_pose[3:], (len(Pl), 1))]))
    hj, J = read_csv(glob.glob(os.path.join(run_dir, 'trace_x_*_raw.csv'))[0])
    hk, K = read_csv(glob.glob(os.path.join(run_dir, 'trace_x_*_raw_ctrl.csv'))[0])
    raw = [(t, np.nan, list(np.radians(q)), np.nan) for t, *q in J]
    ctrl = [(t, list(q), None) for t, *q in K]
    t_last = float(J[-1, 0])
    am.write_dataset_raw(raw_dir, meta, 0.0, float('nan'), raw, ctrl, dict(settle_end=t_last, outcome='arrived',
                                                                          note='HISTORICAL: rebuilt from the 16 Nov files'))
    with open(os.path.join(raw_dir, 'events.json')) as f:
        ev = json.load(f)
    ev['master_clock'] = 'time.monotonic(), saved relative to the goal (absolute t0 not saved in the old format)'
    ev['historical_source'] = os.path.relpath(run_dir, HERE)
    with open(os.path.join(raw_dir, 'events.json'), 'w') as f:
        json.dump(ev, f, indent=1)
    note = 'historical run: typed from the controller app after the arm stopped; capture time not recorded'
    ms = [dict(milestone='Axis_Start', experiment='axis_X', x_mm=s_pose[0], y_mm=s_pose[1], z_mm=s_pose[2], rx_deg=s_pose[3], ry_deg=s_pose[4],
               rz_deg=s_pose[5], **{'J%d_deg' % (j + 1): s_joints[j] for j in range(6)}, feedback_source='controller app (typed)',
               measured_or_calculated='measured', data_quality=note),
          dict(milestone='Axis_End', experiment='axis_X', x_mm=e_pose[0], y_mm=e_pose[1], z_mm=e_pose[2], rx_deg=e_pose[3], ry_deg=e_pose[4],
               rz_deg=e_pose[5], **{'J%d_deg' % (j + 1): e_joints[j] for j in range(6)}, feedback_source='controller app (typed)',
               measured_or_calculated='measured', data_quality=note)]
    write_milestones(os.path.join(exp_dir, 'milestones.csv'), ms)
    prof = re.search(r'profile: trapezoid ([\d.]+) mm/s, ([\d.]+) mm/s\^2', rep)
    info = dict(name='axis_X (historical 16 Nov 2026)', kind='axis', axis='X', dist_mm=100.0, real=True, historical=True,
                raw_dir='dataset_raw', vmax=float(prof.group(1)), amax=float(prof.group(2)), typed_start=first_pose.tolist(),
                typed_start_joints=first_joints.tolist(), source_run=os.path.relpath(run_dir, HERE),
                settings_found='profile trapezoid %s mm/s, %s mm/s^2 (from the run report); hold 0.5 s; commanded every 24 ms'
                               % (prof.group(1), prof.group(2)))
    with open(os.path.join(exp_dir, 'experiment.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return exp_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exp_dir', nargs='?', help='experiment folder (experiment.json + milestones.csv)')
    ap.add_argument('--historical-axis', metavar='RUN_DIR', help='rebuild an old real axis run as an experiment folder')
    ap.add_argument('--out-root', default=os.path.join(HERE, 'validation_results'), help='where --historical-axis writes')
    a = ap.parse_args()
    if a.historical_axis:
        a.exp_dir = historical_axis(a.historical_axis, a.out_root)
        print('historical experiment folder: %s' % a.exp_dir)
    if not a.exp_dir:
        ap.error('give an experiment folder or --historical-axis')
    build(a.exp_dir)


if __name__ == '__main__':
    main()
