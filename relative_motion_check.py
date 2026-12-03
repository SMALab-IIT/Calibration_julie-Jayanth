#!/usr/bin/env python3
"""relative_motion_check.py — SPEED-VARIATION experiment, axis moves: ONE axis at ONE speed level per command.

When MY model moves the tool +100 mm along X, Y or Z (the other two axes and the orientation held), how far does the
real robot really move, at each speed? Absolute offsets between MY model and the robot cancel in end - start.

Speed levels (--exp, trapezoid profile; --vmax / --amax override the preset):
    exp  vmax [mm/s]  amax [mm/s^2]
     1       50           100
     2       75           150
     3      100           200
     4      150           300

One command = one run:
  1. You jog the robot to the start pose and type the app values: --pose x y z rx ry rz --joints J1..J6. Those joints are
     the IK start (MY model: the 12-row DH of jaka_zu5_fk_validate.m via ik_goto_check). Each axis may have its own start.
  2. MY FK of the start joints = the model start; IK of it must return the joints (0.001 deg), else nothing moves.
  3. MODEL TRAJECTORY every --dt (default 0.008 s): trapezoid at vmax / amax, MY IK at every dt sample, each seeded with the
     previous one. Checked BEFORE anything moves: joint speed <= 90 deg/s, joint ranges, configuration jumps, sigma_min.
     Written in full to <tag>_<AXIS>_model_8ms.csv (time, pose, joints, joint speeds).
  4. STREAM CHECK: the 8 ms joint trajectory can NOT be streamed to the real controller at 8 ms (see stream_check()).
     What is sent instead is printed before the move: every 3rd point of the same 8 ms trajectory = one point per 24 ms
     (the same trapezoid on the same time grid, so no resampling or interpolation: a subset of the model points).
     After the move the points really sent (move/dataset_raw/commanded.csv) are compared with the 8 ms model.
  5. The move runs through model_move.py --move <AXIS> +100 --start-from joints (all of axis_move.py's checks, ghost,
     3 s Ctrl-C window, watchdog). The robot STOPS at the end pose: no return to the start. (Real arm: axis_move's end
     tail turns J6 by 0.5 deg after the rest and back again, so the driver can not end the move early; the arm ends at
     the end of the line.)
  6. ROBOT LOG every --dt: /joint_states resampled on the --dt grid over the whole task (ramp, hold, motion, rest,
     settling), pose = MY FK of the logged joints -> <tag>_<AXIS>_robot_8ms.csv (+ _raw.csv: every sample as received).
  7. You type the app end pose. Real move dx dy dz = app end - app start, error = move along the axis - 100 mm, off-axis
     drift, rotation change (geodesic). REACHED if |end - (start + 100 mm along the axis)| <= 0.5 mm and the rotation
     <= 0.1 deg.
  8. Summary (<tag>_<AXIS>_summary.json / .txt), plots (<tag>_<AXIS>_plots.png), the 20 ms dataset + workbook as before,
     and ONE ROW appended to speed_experiment_summary.csv (shared with relative_circle_check.py).
  9. "Run complete. Reset the robot manually to the start pose, then run the next experiment."

Outputs: relative_motion_results/<tag>/<AXIS>_<time>_<check|rviz|real>/   with <tag> = exp<N>_v<vmax>_a<amax>, e.g.
  exp2_v75_a150: report.txt, <tag>_<AXIS>_model_8ms.csv, <tag>_<AXIS>_robot_8ms.csv (+ _raw), <tag>_<AXIS>_summary.json/.txt,
  <tag>_<AXIS>_plots.png, experiment.json, events.csv, milestones.csv, dataset/ (20 ms dataset + workbook), move/.

Run (check first, nothing moves; then the real arm):
  python3 relative_motion_check.py --exp 2 --axis X --pose x y z rx ry rz --joints J1..J6 --check-only --real
  python3 relative_motion_check.py --exp 2 --axis X --pose x y z rx ry rz --joints J1..J6 --real
  (RViz mock arm: the same without --real in both. Check-only exits 2 only when it is a check for the real arm
   (--check-only --real) and the real run would be refused, e.g. Exp 4 without --real-cap-mms 150; a plain
   --check-only is the RViz check and the 100 mm/s real cap does not stop it.)
"""
import argparse
import csv
import datetime
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ik_goto_check as g
import ik_distance_check as d
import experiment_record as er
import m_in_rviz as mr

DIST_MM = 100.0
STEP_MM = 1.0                           # IK spacing of path_check() (kept: relative_circle_check uses it for q_S)
SELF_TOL_DEG = 1e-3                     # |IK(FK(q_real)) - q_real|
LIMIT_MARGIN_DEG = 5.0                  # WARN this close to a joint limit
JUMP_DEG = 5.0                          # configuration jump between two dt samples
JOINT_SPEED_LIMIT_DEGS = 90.0           # MoveIt joint_limits.yaml (the limit axis_move.py checks)
PASS_MM, PASS_DEG = 0.5, 0.1            # REACHED limits (unchanged)

EXPERIMENTS = {1: (50.0, 100.0), 2: (75.0, 150.0), 3: (100.0, 200.0), 4: (150.0, 300.0)}
DT_DEFAULT = 0.008

# ---- what the real driver can take (moveit_server.cpp + the 15-18 Nov measurements, see axis_move.py)
DRIVER_CYCLE_S = 0.008                  # controller servo cycle: a point is played in int(dt / 8 ms) whole cycles
DRIVER_SEND_S = (0.0082, 0.0084)        # servo_j sending time per point, measured (all points are sent in one burst)
SEND_DT_S = 0.024                       # = axis_move.DT_S: the point spacing model_move.py really sends (3 cycles)
REAL_TOOL_CAP_MMS = 100.0               # = axis_move.REAL_MAX_MMS: default tool speed cap on the real arm ("first real tests")
REAL_CAP_CEIL_MMS = 150.0               # = axis_move.REAL_CAP_CEIL_MMS: --real-cap-mms can not go above this
SERVO_LPF_HZ = 0.5                      # = axis_move.SERVO_LPF_HZ: moveit_server.cpp servo_move_use_joint_LPF(0.5)

SUMMARY_CSV = os.path.join(HERE, 'speed_experiment_summary.csv')
SUMMARY_HEAD = ['time', 'task', 'experiment', 'vmax_mms', 'amax_mms2', 'dt_s', 'send_dt_s', 'axis_or_plane', 'mode',
                'planned_duration_s', 'distance_or_radius_error_mm', 'closure_error_mm', 'closure_error_log_mm',
                'offaxis_or_out_of_plane_mm', 'orientation_change_deg', 'peak_joint_speed_model_degs', 'peak_joint',
                'peak_joint_speed_robot_degs', 'sent_vs_model_max_deg', 'result', 'run_folder']
REMINDER = 'Run complete. Reset the robot manually to the start pose, then run the next experiment.'


# =============================================================== speed level, dt, stream check (shared with circles)
def add_speed_args(ap):
    ap.add_argument('--exp', type=int, choices=sorted(EXPERIMENTS),
                    help='speed level: 1 = 50/100, 2 = 75/150, 3 = 100/200, 4 = 150/300 (mm/s, mm/s^2)')
    ap.add_argument('--vmax', type=float, help='override the preset speed [mm/s]')
    ap.add_argument('--amax', type=float, help='override the preset acceleration [mm/s^2]')
    ap.add_argument('--no-lpf-comp', action='store_true',
                    help='real arm: send the plan as it is (default: compensate the driver\'s %g Hz servo low-pass, see axis_move.py)'
                         % SERVO_LPF_HZ)
    ap.add_argument('--real-cap-mms', type=float, default=REAL_TOOL_CAP_MMS,
                    help='real arm tool-speed cap [mm/s] (default %%(default)s, at most %g). Exp 4 (150 mm/s) needs 150.' % REAL_CAP_CEIL_MMS)
    ap.add_argument('--dt', type=float, default=DT_DEFAULT,
                    help='time step of the model trajectory, the IK sampling and the robot log [s] (default %(default)s)')


def resolve_speed(a, ap):
    """a.vmax, a.amax from --exp (overridden by --vmax / --amax); a.tag = exp<N>_v<vmax>_a<amax> (custom_... without --exp)."""
    if a.exp is None and (a.vmax is None or a.amax is None):
        ap.error('give --exp 1|2|3|4 (or both --vmax and --amax)')
    pv, pa = EXPERIMENTS.get(a.exp, (None, None))
    a.vmax = a.vmax if a.vmax is not None else pv
    a.amax = a.amax if a.amax is not None else pa
    if a.vmax <= 0 or a.amax <= 0:
        ap.error('--vmax and --amax must be > 0')
    if not 0 < a.dt <= SEND_DT_S:
        ap.error('--dt must be > 0 and <= %g s' % SEND_DT_S)
    k = SEND_DT_S / a.dt
    if abs(k - round(k)) > 1e-6:
        ap.error('--dt must divide the %g s send step exactly (0.008, 0.012 or 0.024): the points sent are a subset of '
                 'the model points, never interpolated' % SEND_DT_S)
    a.send_step = int(round(k))
    if not 0 < a.real_cap_mms <= REAL_CAP_CEIL_MMS:
        ap.error('--real-cap-mms must be > 0 and <= %g' % REAL_CAP_CEIL_MMS)
    a.lpf_comp = 0.0 if a.no_lpf_comp else SERVO_LPF_HZ
    a.tag = '%s_v%g_a%g' % ('exp%d' % a.exp if a.exp is not None else 'custom', a.vmax, a.amax)
    a.dt_label = '%gms' % (a.dt * 1000)
    a.trace_hz = 1.0 / a.dt


def print_speed(a, what, T_planned, n_samples):
    print('\n================ SPEED EXPERIMENT ================')
    over = '' if a.exp is None or (a.vmax, a.amax) == EXPERIMENTS[a.exp] else ' (preset %g / %g overridden)' % EXPERIMENTS[a.exp]
    print('experiment      : %s%s' % ('Exp %d' % a.exp if a.exp is not None else 'custom', over))
    print('task            : %s' % what)
    print('vmax / amax     : %g mm/s / %g mm/s^2 (trapezoid)' % (a.vmax, a.amax))
    print('dt              : %g s (model trajectory, IK sampling, robot log)' % a.dt)
    print('planned duration: %.3f s of motion, %d model samples%s' % (T_planned, n_samples,
          ' (real arm: plus the ramp, the stream-out hold and the end rest that model_move.py adds, printed below)' if a.real else ''))
    print('results tag     : %s' % a.tag)


def stream_check(a):
    """Can the dt joint trajectory be streamed at dt? Prints the answer and what is sent instead. Returns True if the
    send grid differs from dt (it is then every send_step-th model point)."""
    print('\n---- STREAM CHECK: can the %g ms joint trajectory be sent to the robot at %g ms? ----' % (a.dt * 1000, a.dt * 1000))
    if a.send_step == 1:
        print('[PASS] --dt %g s = the send step: every model point is sent.' % a.dt)
        return False
    print('[NO]  The real driver can not take points every %g ms:' % (a.dt * 1000))
    print('      - moveit_server plays each point in int(dt / %g ms) whole controller cycles: %g ms points = %g cycle, and'
          % (DRIVER_CYCLE_S * 1000, a.dt * 1000, a.dt / DRIVER_CYCLE_S))
    print('        float rounding can make that 0 cycles (the reason the 24 ms points carry 25.6 ms stamps).')
    print('      - it sends every point with servo_j, %.1f-%.1f ms per point (measured 15/16 Nov), slower than a %g ms'
          % (DRIVER_SEND_S[0] * 1000, DRIVER_SEND_S[1] * 1000, a.dt * 1000))
    print('        playback, so the stream falls behind the arm. The 18 Nov run streamed at 8 ms: the points arrived 9-47 ms')
    print('        apart, the arm juddered and the emergency stop was pressed.')
    print('      WHAT IS SENT INSTEAD: every %s point of the same %g ms trajectory = one point every %g ms (3 controller'
          % (ordinal(a.send_step), a.dt * 1000, SEND_DT_S * 1000))
    print('      cycles). Same trapezoid, same IK, the duration rounded up to the %g ms grid, so the sent points ARE model'
          % (SEND_DT_S * 1000))
    print('      points (no resampling, no interpolation). The model trajectory and the robot log stay at %g ms. After the'
          % (a.dt * 1000))
    print('      move the points really sent are compared with the %g ms model (sent_vs_model_max_deg).' % (a.dt * 1000))
    return True


def ordinal(n):
    return {1: '1st', 2: '2nd', 3: '3rd'}.get(n, '%dth' % n)


def speed_cap_warning(a):
    """vmax above the real-arm cap. The cap is a REAL-arm limit only (the RViz mock arm runs up to 1000 mm/s).
    - check for the real arm (--check-only --real): [FAIL] and main() exits with code 2, so a
      `--check-only --real ... && ... --real` pair stops before a real run that model_move.py would refuse.
    - plain --check-only (no --real) is the check for an RViz run: [NOTE] only, exit code 0, so
      `--check-only ... && ...` (RViz) goes ahead. (25 Nov: plain check-only exited 2 and blocked every Exp 4 RViz run.)
    - --real run: [FAIL] (model_move.py refuses, nothing moves); RViz run: [NOTE]."""
    if a.vmax > a.real_cap_mms + 0.5:
        fix = ('add --real-cap-mms %g (at most %g) to BOTH the check-only and the --real command'
               % (min(REAL_CAP_CEIL_MMS, math.ceil(a.vmax)), REAL_CAP_CEIL_MMS))
        if a.real:
            print('[FAIL] vmax %g mm/s is above the %g mm/s real-arm tool-speed cap (--real-cap-mms, default %g "first real '
                  'tests"): with --real, model_move.py REFUSES this run (nothing moves). To run it, %s.'
                  % (a.vmax, a.real_cap_mms, REAL_TOOL_CAP_MMS, fix))
            if a.check_only:
                a.refuse_real = True
                print('       check-only (--real) ends with exit code 2 so that `&&` does not start the --real run.')
        else:
            print('[NOTE] vmax %g mm/s is above the %g mm/s real-arm cap. RViz mock arm (cap 1000 mm/s): this does not '
                  'matter, the run goes ahead (exit code 0). For a REAL run %s, and check with --check-only --real.'
                  % (a.vmax, a.real_cap_mms, fix))
        return True
    return False


def lpf_lead(Q, fc_hz, dt):
    """Same as axis_move.lpf_lead: the points to send so the driver's 1st-order low-pass outputs Q."""
    Q = np.asarray(Q, float)
    if fc_hz <= 0 or len(Q) < 3:
        return Q.copy()
    U = Q + np.gradient(Q, dt, axis=0) / (2 * math.pi * fc_hz)
    U[0], U[-1] = Q[0], Q[-1]
    return U


def lpf_report(a, Q):
    """Real arm (and its check-only): print what is really sent with the filter compensation. Q = the model at dt."""
    if a.lpf_comp <= 0:
        print('\n---- FILTER COMPENSATION: OFF (--no-lpf-comp). The driver\'s %g Hz servo low-pass then makes the arm lag ~0.3 s '
              'and cut inside curves (R 100: -1.2 / -2.7 / -4.7 / -9.7 mm at 50 / 75 / 100 / 150 mm/s).' % SERVO_LPF_HZ)
        return
    Qs = np.asarray(Q)[::a.send_step]
    U = lpf_lead(Qs, a.lpf_comp, SEND_DT_S)
    lead = np.degrees(np.abs(U - Qs)); vu = np.degrees(np.abs(np.diff(U, axis=0))) / SEND_DT_S
    tau = 1 / (2 * math.pi * a.lpf_comp)
    print('\n---- FILTER COMPENSATION (real arm, default; --no-lpf-comp turns it off) ----')
    print('      moveit_server.cpp filters every servo_j point with a %g Hz 1st-order joint low-pass (tau %.3f s). Without'
          % (SERVO_LPF_HZ, tau))
    print('      compensation the 23 Nov Exp 3 circles ran 3.5-5 mm inside the circle and were cancelled at the 5 mm limit.')
    print('      SENT = plan + %.3f s x joint speed (on the %g ms send grid), so the FILTERED arm follows the plan. The model,'
          % (tau, SEND_DT_S * 1000))
    print('      the checks, commanded.csv and the pass limits stay on the plan; the sent points go to move/dataset_raw/sent_servo_j.csv.')
    print('      lead max %.2f deg (J%d); joint speed of the sent points peak %.1f deg/s (limit 90) -> %s'
          % (lead.max(), int(lead.max(0).argmax()) + 1, vu.max(), 'PASS' if vu.max() <= 90 else 'FAIL'))


def child_args(a):
    """Extra model_move.py arguments for the real arm: filter compensation and the tool-speed cap."""
    if not a.real:
        return []
    return (['--lpf-comp', '%g' % a.lpf_comp] if a.lpf_comp > 0 else []) + ['--real-cap-mms', '%g' % a.real_cap_mms]


def mode_tag(a, mode):
    return mode + ('+lpf%g' % a.lpf_comp if mode == 'real' and a.lpf_comp > 0 else '')


def grid(L, a):
    """Time grid of one trapezoid segment: the duration rounded up to the send grid exactly as axis_move.plan_line /
    plan_circle do, then sampled every dt. Returns t, s (0..1), Tg."""
    T, sfun = mr.make_profile(L, 'trapezoid', a.vmax, a.amax, 6.0)
    Tg = math.ceil(T / SEND_DT_S) * SEND_DT_S
    t = np.arange(int(round(Tg / a.dt)) + 1) * a.dt
    s = sfun(t * T / Tg)
    s[-1] = 1.0
    return t, s, Tg


def ik_track(model, targets, q_seed, label):
    """MY IK on every target (4x4, mm), each seeded with the previous one. Returns (Q [rad], '') or (None, why)."""
    Q, q = [], q_seed.copy()
    for k, Tk in enumerate(targets):
        qn = g.ik_solve(model, Tk, q)
        qn = None if qn is None else g.nearest_in_limits(model, qn, q)
        if qn is None:
            return None, '%s: IK lost at sample %d' % (label, k)
        if np.degrees(np.abs(qn - q)).max() > JUMP_DEG:
            return None, '%s: configuration jump at sample %d (%.1f deg in one dt)' % (label, k, np.degrees(np.abs(qn - q)).max())
        Q.append(qn)
        q = qn
    return np.array(Q), ''


def joint_check(model, t, Q):
    """Before sending: joint speed (90 deg/s) and joint ranges on the dt trajectory. Prints, returns a dict."""
    Qd = np.degrees(Q)
    V = np.gradient(Qd, t, axis=0)
    pk = np.abs(V).max(0)
    j = int(np.argmax(pk))
    lo, hi = np.degrees(model.lim[:, 0]), np.degrees(model.lim[:, 1])
    marg = np.minimum(Qd - lo, hi - Qd).min(0)
    jm = int(np.argmin(marg))
    smin = min(g.sigma_min(model, q) for q in Q[::max(1, len(Q) // 200)])
    ok_v, ok_r = pk[j] <= JOINT_SPEED_LIMIT_DEGS, marg[jm] >= 0
    print('\n---- JOINT CHECK on the %d model samples (before anything is sent) ----' % len(t))
    print('[%s] peak joint speed %.2f deg/s on J%d (limit %g deg/s); per joint: %s'
          % ('PASS' if ok_v else 'WARN', pk[j], j + 1, JOINT_SPEED_LIMIT_DEGS, ' '.join('J%d %.1f' % (i + 1, v) for i, v in enumerate(pk))))
    if not ok_v:
        print('[WARN] the joint speed limit is exceeded: model_move.py will refuse the move. Lower --vmax.')
    print('[%s] joint ranges: closest %.1f deg to a limit (J%d)%s'
          % ('PASS' if marg[jm] >= LIMIT_MARGIN_DEG else 'WARN', marg[jm], jm + 1,
             '' if ok_r else ' -> OUT OF RANGE, model_move.py will refuse the move'))
    print('[%s] sigma_min %.4f (warn below %g, fail below %g)' % ('PASS' if smin >= g.SIGMA_WARN else 'WARN', smin, g.SIGMA_WARN, g.SIGMA_FAIL))
    return dict(V=V, peak=float(pk[j]), joint='J%d' % (j + 1), peak_all=pk, ok_speed=bool(ok_v), ok_range=bool(ok_r),
                margin=float(marg[jm]), sigma_min=float(smin))


def write_model_csv(path, t, Q, model, V, extra_head=(), extra=None):
    """The full model trajectory: time, pose (MY FK), joints, joint speeds, tool speed (+ extra columns)."""
    P = np.array([fk_pose(model, q) for q in Q])
    vt = np.linalg.norm(np.gradient(P[:, :3], t, axis=0), axis=1)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 'x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg'] + ['J%d_deg' % i for i in range(1, 7)]
                   + ['J%d_speed_degs' % i for i in range(1, 7)] + ['tool_speed_mms'] + list(extra_head))
        for k in range(len(t)):
            w.writerow(['%.6f' % t[k]] + ['%.6f' % v for v in P[k]] + ['%.6f' % v for v in np.degrees(Q[k])]
                       + ['%.6f' % v for v in V[k]] + ['%.6f' % vt[k]] + ([str(v) for v in extra[k]] if extra is not None else []))
    return P, vt


def read_csv_cols(path):
    with open(path) as f:
        r = list(csv.DictReader(f))
    if not r:
        return {}
    return {k: np.array([float(x[k]) if x[k] not in ('', None) else np.nan for x in r]) for k in r[0]}


def robot_log(trace_path, move_dir):
    """The dt robot log (= axis_move's trace, t = 0 when the goal was sent) + the motion start on that clock."""
    if not os.path.exists(trace_path):
        return None
    c = read_csv_cols(trace_path)
    if not c:
        return None
    ev_path = os.path.join(move_dir, 'dataset_raw', 'events.json')
    ev = json.load(open(ev_path)) if os.path.exists(ev_path) else {}
    rel = ev.get('events_rel_t0_s', {})
    m = c['measured'] > 0
    t = c['t_s']
    Qa = np.column_stack([c['J%d_act_deg' % i] for i in range(1, 7)])
    P = np.column_stack([c[k] for k in ('x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg')])
    # joint and tool speed from measured rows only, over 5 rows (40 ms at dt 8 ms): /joint_states repeats a value now and then
    w = 5
    V = np.full_like(Qa, np.nan)
    vt = np.full(len(t), np.nan)
    for k in range(w, len(t)):
        if m[k - w:k + 1].all():
            V[k] = (Qa[k] - Qa[k - w]) / (t[k] - t[k - w])
            vt[k] = np.linalg.norm(P[k, :3] - P[k - w, :3]) / (t[k] - t[k - w])
    pk = np.nanmax(np.abs(V), axis=0) if np.isfinite(V).any() else np.full(6, np.nan)
    return dict(t=t, m=m, Q=Qa, P=P, V=V, vt=vt, peak=float(np.nanmax(pk)) if np.isfinite(pk).any() else float('nan'),
                peak_all=pk, t_motion=float(rel.get('motion_start_cmd', 0.0)), events=ev, n=len(t), n_meas=int(m.sum()))


def sent_vs_model(move_dir, Q_model, send_step):
    """The motion points really sent (commanded.csv, phase 2) vs every send_step-th model point. Max |diff| [deg]."""
    p = os.path.join(move_dir, 'dataset_raw', 'commanded.csv')
    if not os.path.exists(p):
        return float('nan'), 'commanded.csv not found'
    c = read_csv_cols(p)
    sel = c['phase_code'] == 2
    S = np.column_stack([c['J%d_cmd_deg' % i] for i in range(1, 7)])[sel]
    dt_sent = float(np.median(np.diff(c['t_cmd_s'][sel]))) if sel.sum() > 1 else float('nan')
    M = np.degrees(Q_model[::send_step])
    if len(S) != len(M):
        return float('nan'), 'point count differs: %d sent, %d model points at the send step' % (len(S), len(M))
    dev = float(np.abs(S - M).max())
    txt = '%d motion points sent, %.0f ms apart; max |target sent - model| %.2e deg' % (len(S), dt_sent * 1000, dev)
    ps = os.path.join(move_dir, 'dataset_raw', 'sent_servo_j.csv')
    if os.path.exists(ps):                                  # --lpf-comp: servo_j got target + lead
        u = read_csv_cols(ps)
        U = np.column_stack([u['J%d_sent_deg' % i] for i in range(1, 7)])
        A = np.column_stack([c['J%d_cmd_deg' % i] for i in range(1, 7)])
        txt += ('; filter compensation on: servo_j points = target + lead, lead max %.2f deg (sent_servo_j.csv)'
                % float(np.abs(U - A).max()))
    return dev, txt


def append_summary(row):
    new = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(SUMMARY_HEAD)
        w.writerow([row.get(k, '') for k in SUMMARY_HEAD])
    print('summary table: one row appended to %s' % SUMMARY_CSV)


def fmt(v, f='%.6f'):
    if v is None:
        return ''
    if isinstance(v, (int, float, np.floating)):
        return f % v if math.isfinite(float(v)) else ''
    return str(v)


def write_summary(base, info, lines):
    with open(base + '_summary.json', 'w') as f:
        json.dump(info, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    with open(base + '_summary.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('summary: %s_summary.json / .txt' % base)


def parse_argv():
    """"x,y,z,..." (commas, as copied from the app) is accepted as well as "x y z ..."."""
    return [p for tok in sys.argv[1:] for p in (tok.split(',') if ',' in tok and not tok.startswith('--') else [tok]) if p != '']


# =============================================================== MY model
def fk_pose(model, q):
    return g.pose_row(model.fk(q)[0])


def self_check(model, q_real):
    """FK(q_real), then IK of it seeded with q_real: must give q_real back."""
    T = model.fk(q_real)[0]
    q_ik = g.ik_solve(model, T, q_real)
    if q_ik is None:
        return T, None, np.inf
    q_ik = g.nearest_in_limits(model, q_ik, q_real)
    return T, q_ik, float(np.degrees(np.abs(q_ik - q_real)).max()) if q_ik is not None else np.inf


def path_check(model, q_real, axis, dist):
    """IK every STEP_MM along the line from FK(q_real) (relative_circle_check uses its q_end = the radius point)."""
    T0 = model.fk(q_real)[0]
    ia = 'xyz'.index(axis)
    n = max(1, int(math.ceil(abs(dist) / STEP_MM)))
    q, smin, margin = q_real.copy(), g.sigma_min(model, q_real), np.inf
    lo, hi = model.lim[:, 0], model.lim[:, 1]
    for k in range(1, n + 1):
        Tk = T0.copy(); Tk[ia, 3] += dist * k / n
        qn = g.ik_solve(model, Tk, q)
        qn = None if qn is None else g.nearest_in_limits(model, qn, q)
        if qn is None:
            return dict(ok=False, why='IK lost the path at %.0f mm' % (dist * k / n))
        q = qn
        smin = min(smin, g.sigma_min(model, q))
        margin = min(margin, float(np.degrees(np.minimum(q - lo, hi - q)).min()))
    return dict(ok=smin >= g.SIGMA_FAIL and margin >= 0, why='', q_end=q, sigma_min=smin, limit_margin_deg=margin,
                warn=smin < g.SIGMA_WARN, joint_travel_deg=np.degrees(q - q_real))


def model_line(model, q0, axis, dist, a):
    """The dt model trajectory of the axis move. Returns ((t, Q, s_mm, Tg), '') or (None, why)."""
    ia = 'xyz'.index(axis)
    t, s, Tg = grid(abs(dist), a)
    T0 = model.fk(q0)[0]
    targets = []
    for sk in s:
        Tk = T0.copy(); Tk[ia, 3] += math.copysign(1.0, dist) * abs(dist) * sk
        targets.append(Tk)
    Q, why = ik_track(model, targets, q0, 'line')
    if Q is None:
        return None, why
    return (t, Q, abs(dist) * s, Tg), ''


# =============================================================== evaluation
def analyse(model, axis, dist, P_s, q_s, P_e, q_e):
    ia = 'xyz'.index(axis)
    D = P_e[:3] - P_s[:3]
    dm = fk_pose(model, np.radians(q_e))[:3] - fk_pose(model, np.radians(q_s))[:3]   # MY model, the joints REALLY reached
    rot = g.geodesic_deg(g.rpy_to_R(*P_s[3:]), g.rpy_to_R(*P_e[3:]))
    off = [k for k in range(3) if k != ia]
    target = np.zeros(3); target[ia] = dist
    end_err = float(np.linalg.norm(D - target))
    return dict(axis=axis.upper(), model_move=dist, real_move=float(D[ia]), real_norm=float(np.linalg.norm(D)),
                error=float(D[ia] - dist), drift1=float(D[off[0]]), drift2=float(D[off[1]]),
                drift_names='d%s d%s' % ('xyz'[off[0]], 'xyz'[off[1]]), offaxis=float(math.hypot(D[off[0]], D[off[1]])),
                rot_deg=rot, drpy=g.wrap180(P_e[3:] - P_s[3:]), model_reached=float(dm[ia]),
                real_minus_model_reached=float(D[ia] - dm[ia]), D=D, end_err=end_err,
                result='REACHED' if end_err <= PASS_MM and rot <= PASS_DEG else 'NOT REACHED')


def print_run(r):
    print('\n================ RESULT: %s %+g mm (app end - app start) ================' % (r['axis'], r['model_move']))
    print('  real move  dx %+.3f  dy %+.3f  dz %+.3f mm   |delta| %.3f mm' % (*r['D'], r['real_norm']))
    print('  along %s    %.3f mm   ERROR against %g mm: %+.3f mm' % (r['axis'], r['real_move'], r['model_move'], r['error']))
    print('  off-axis drift  %s = %+.3f, %+.3f mm  (|drift| %.3f mm)' % (r['drift_names'], r['drift1'], r['drift2'], r['offaxis']))
    print('  rotation change %.4f deg (drpy %s)' % (r['rot_deg'], g.f6(r['drpy'], '%+.4f')))
    print('  |end - (start + %g mm along %s)| %.3f mm -> %s (%g mm / %g deg)'
          % (r['model_move'], r['axis'], r['end_err'], r['result'], PASS_MM, PASS_DEG))
    print('  MY model, joints really reached: %.3f mm along %s -> real - model(reached) %+.3f mm'
          % (r['model_reached'], r['axis'], r['real_minus_model_reached']))


def plots(path, title, t, s_mm, P, V, vt, ia, lg, note):
    """Model (+ robot log if lg) plots of an axis move: moved distance, off-axis drift, joint speeds, tool speed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    held = [i for i in range(3) if i != ia]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(title)
    ax[0, 0].plot(t, s_mm, label='model (dt grid)')
    for h in held:
        ax[0, 1].plot(s_mm, (P[:, h] - P[0, h]) * 1000, label='model d%s' % 'xyz'[h])
    for j in range(6):
        ax[1, 0].plot(t, V[:, j], label='J%d model' % (j + 1))
    ax[1, 1].plot(t, vt, label='model')
    if lg is not None and lg['m'].any():
        m = lg['m']
        tr = lg['t'] - lg['t_motion']
        k0 = int(np.argmax(m))
        Pr = lg['P']
        sgn = 1.0 if s_mm[-1] >= 0 else -1.0
        moved = (Pr[:, ia] - Pr[k0, ia]) * sgn
        sel = m & (tr > -0.5)
        ax[0, 0].plot(tr[sel], moved[sel], '.', ms=2, label='robot (MY FK of /joint_states)')
        for h in held:
            ax[0, 1].plot(moved[sel], (Pr[sel, h] - Pr[k0, h]) * 1000, '.', ms=2, label='robot d%s' % 'xyz'[h])
        for j in range(6):
            ax[1, 0].plot(tr[sel], lg['V'][sel, j], '--', lw=0.8, label='J%d robot' % (j + 1))
        ax[1, 1].plot(tr[sel], lg['vt'][sel], '.', ms=2, label='robot')
    ax[0, 0].set(xlabel='time from motion start [s] (robot: command clock, the arm lags)', ylabel='moved along %s [mm]' % 'XYZ'[ia],
                 title='moved distance')
    ax[0, 1].set(xlabel='moved along %s [mm]' % 'XYZ'[ia], ylabel='held axes [um]', title='off-axis drift')
    ax[1, 0].set(xlabel='time from motion start [s]', ylabel='joint speed [deg/s]', title='joint speeds (limit %g deg/s)' % JOINT_SPEED_LIMIT_DEGS)
    ax[1, 1].set(xlabel='time from motion start [s]', ylabel='tool speed [mm/s]', title='tool speed')
    for x in ax.flat:
        x.grid(True, alpha=0.3)
        x.legend(fontsize=7, ncol=2)
    fig.text(0.01, 0.005, note, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# =============================================================== the run
def run(a, out_dir):
    model = g.DhModel(os.path.join(HERE, g.M_FILE))
    model.describe()
    ax = a.axis
    AX = ax.upper()
    ia = 'xyz'.index(ax)
    q_real = np.radians(a.joints)
    P_real = np.array(a.pose, float)
    base = os.path.join(out_dir, '%s_%s' % (a.tag, AX))
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')

    # ---- start: self check
    T, q_ik, dev = self_check(model, q_real)
    P_model = g.pose_row(T)
    print('\n================ START (typed in the command) ================')
    print('joints [deg]      : %s' % g.f6(a.joints))
    print('app pose          : %s' % g.f6(P_real))
    print('MY FK of joints   : %s' % g.f6(P_model))
    print('app - MY FK       : %s mm  |%.3f| mm (absolute offset of MY model here: cancels in end - start)'
          % (g.f6(P_real[:3] - P_model[:3], '%+.3f'), np.linalg.norm(P_real[:3] - P_model[:3])))
    print('IK(FK) - joints   : max %.2e deg -> %s (limit %g)' % (dev, 'PASS' if dev <= SELF_TOL_DEG else 'FAIL', SELF_TOL_DEG))
    if dev > SELF_TOL_DEG:
        print('[STOP] MY model\'s IK does not return the start joints. Nothing moves.')
        return

    # ---- model trajectory at dt, checks, stream check, model CSV
    res, why = model_line(model, q_real, ax, a.dist, a)
    if res is None:
        print('[STOP] model trajectory: %s. Nothing moves.' % why)
        return
    t, Q, s_mm, Tg = res
    print_speed(a, 'axis %s %+g mm (other two axes and the orientation held), one start, no return' % (AX, a.dist), Tg, len(t))
    jc = joint_check(model, t, Q)
    speed_cap_warning(a)
    resampled = stream_check(a)
    if a.real or a.check_only:
        lpf_report(a, Q)
    model_csv = base + '_model_%s.csv' % a.dt_label
    P, vt = write_model_csv(model_csv, t, Q, model, jc['V'], ['moved_mm'], [[fmt(v)] for v in s_mm])
    print('\nmodel trajectory: %s (%d rows, %g s apart, %.3f s)' % (model_csv, len(t), a.dt, t[-1]))
    held = [i for i in range(3) if i != ia]
    print('model hold error on the held axes %.3f um, orientation %.4f mdeg'
          % (float(np.abs(P[:, held] - P[0, held]).max() * 1000),
             max(g.geodesic_deg(g.rpy_to_R(*P[0, 3:]), g.rpy_to_R(*p[3:])) for p in P) * 1000))
    info = dict(task='axis', experiment=a.exp, tag=a.tag, axis=AX, dist_mm=a.dist, vmax_mms=a.vmax, amax_mms2=a.amax,
                dt_s=a.dt, send_dt_s=a.dt * a.send_step, send_every_nth_model_point=a.send_step, resampled_for_sending=resampled,
                mode=mode, planned_duration_s=float(Tg), model_samples=len(t), start_pose_app=list(P_real),
                start_joints=list(a.joints), peak_joint_speed_model_degs=jc['peak'], peak_joint=jc['joint'],
                peak_joint_speed_model_per_joint_degs=list(jc['peak_all']), joint_limit_margin_deg=jc['margin'],
                sigma_min=jc['sigma_min'], model_trajectory=os.path.basename(model_csv))

    if a.check_only:
        plots(base + '_plots.png', '%s %s %+g mm, %g mm/s, %g mm/s^2, dt %g s (model only, check)' % (a.tag, AX, a.dist, a.vmax, a.amax, a.dt),
              t, s_mm, P, jc['V'], vt, ia, None, 'check only: nothing moved')
        write_summary(base, info, ['%s axis %s %+g mm CHECK ONLY: nothing moved' % (a.tag, AX, a.dist),
                                   'vmax %g mm/s, amax %g mm/s^2, dt %g s, planned duration %.3f s' % (a.vmax, a.amax, a.dt, Tg),
                                   'peak joint speed (model) %.2f deg/s (%s)' % (jc['peak'], jc['joint'])])
        print('plots: %s_plots.png' % base)
        print('\nCheck only: nothing moved, no row added to the summary table. model_move.py repeats IK, limits, speeds, '
              'singularity and collisions on the points it sends before anything moves.')
        return

    # ---- the move (one move: the start -> the end pose, no return)
    cur_pose, cur_joints = P_real.copy(), np.array(a.joints, float)
    if not a.real:                                          # mock arm: place it at the start first (positioning only)
        if not d.move(a, cur_pose, cur_joints, q_real, 'place the mock arm at the start'):
            return
        cur_pose, cur_joints = d.read_arm(a, 'start', q_real)
    P_s, q_s = cur_pose.copy(), cur_joints.copy()
    exp = er.Experiment(out_dir, 'axis_%s_%s' % (AX, a.tag), 'axis', AX, a.real,
                        dict(dist_mm=a.dist, vmax=a.vmax, amax=a.amax, dir='', typed_start=list(P_s), typed_start_joints=list(q_s),
                             test='speed experiment (axis)', experiment=a.exp, tag=a.tag, dt_model_s=a.dt))
    exp.event('t_axis_start_reached')
    exp.milestone('Axis_Start', P_s, q_s, a.real)
    move_dir = os.path.join(out_dir, 'move')
    trace = base + '_robot_%s.csv' % a.dt_label
    print('\n---- Straight move %s %+g mm at %g mm/s, %g mm/s^2 (model_move.py --move, --start-from joints) ----'
          % (AX, a.dist, a.vmax, a.amax))
    cmd = [sys.executable, os.path.join(HERE, 'model_move.py'), '--joints', *['%.6f' % v for v in q_s],
           '--pose', *['%.4f' % v for v in P_s], '--move', AX, '%+g' % a.dist, '--start-from', 'joints',
           '--vmax', '%g' % a.vmax, '--amax', '%g' % a.amax, '--out-dir', move_dir,
           '--trace', trace, '--trace-hz', '%.6f' % a.trace_hz] + (['--real'] if a.real else []) + child_args(a)
    if a.status_ip:
        cmd += ['--status-ip', a.status_ip, '--status-port', str(a.status_port)]
    rc = d.run_child(cmd)
    d.trace_summary(trace)
    if rc:
        print('[STOP] model_move.py exit code %d: the move was refused or did not finish.' % rc)
        return
    P_e, q_e = d.read_arm(a, 'END pose (+%g mm along %s)' % (a.dist, AX), Q[-1])
    exp.milestone('Axis_End', P_e, q_e, a.real)
    exp.finish(os.path.join(move_dir, 'dataset_raw'), 'axis')
    r = analyse(model, ax, a.dist, P_s, q_s, P_e, q_e)
    print_run(r)

    # ---- robot log, the points sent, plots, summary, the shared table
    lg = robot_log(trace, move_dir)
    sv, sv_txt = sent_vs_model(move_dir, Q, a.send_step)
    print('\n---- points sent vs the %g ms model ----\n%s' % (a.dt * 1000, sv_txt))
    if lg is not None:
        print('robot log: %s\n  %d rows every %g s over %.2f s (whole task), %d with real feedback; pose = MY FK of the logged '
              'joints (the controller gives no pose at this rate)' % (trace, lg['n'], a.dt, lg['t'][-1], lg['n_meas']))
        print('peak joint speed: model %.2f deg/s (%s), robot %.2f deg/s' % (jc['peak'], jc['joint'], lg['peak']))
    plots(base + '_plots.png', '%s %s %+g mm, %g mm/s, %g mm/s^2, dt %g s, %s' % (a.tag, AX, a.dist, a.vmax, a.amax, a.dt, mode),
          t, s_mm, P, jc['V'], vt, ia, lg, 'app: error %+.3f mm | off-axis %.3f mm | rotation %.4f deg | %s'
          % (r['error'], r['offaxis'], r['rot_deg'], r['result']))
    print('plots: %s_plots.png' % base)
    info.update(end_pose_app=list(P_e), end_joints=list(q_e), dx_mm=r['D'][0], dy_mm=r['D'][1], dz_mm=r['D'][2],
                real_move_mm=r['real_move'], distance_error_mm=r['error'], offaxis_drift_mm=r['offaxis'],
                drift=dict(names=r['drift_names'], d1=r['drift1'], d2=r['drift2']), rotation_change_deg=r['rot_deg'],
                drpy_deg=list(r['drpy']), end_vs_target_mm=r['end_err'], result=r['result'],
                model_move_of_reached_joints_mm=r['model_reached'], real_minus_model_reached_mm=r['real_minus_model_reached'],
                peak_joint_speed_robot_degs=lg['peak'] if lg else None, sent_vs_model_max_deg=sv, sent_vs_model=sv_txt,
                robot_log=os.path.basename(trace))
    write_summary(base, info, [
        '%s  axis %s %+g mm  vmax %g mm/s  amax %g mm/s^2  dt %g s  (%s)' % (a.tag, AX, a.dist, a.vmax, a.amax, a.dt, mode),
        'planned duration %.3f s; sent every %s model point (%g ms)' % (Tg, ordinal(a.send_step), a.dt * a.send_step * 1000),
        'real move (app) dx %+.3f dy %+.3f dz %+.3f mm; along %s %.3f mm; error %+.3f mm' % (*r['D'], AX, r['real_move'], r['error']),
        'off-axis drift %s %+.3f %+.3f mm (|drift| %.3f mm); rotation change %.4f deg'
        % (r['drift_names'], r['drift1'], r['drift2'], r['offaxis'], r['rot_deg']),
        'result %s (|end - target| %.3f mm, limits %g mm / %g deg)' % (r['result'], r['end_err'], PASS_MM, PASS_DEG),
        'peak joint speed model %.2f deg/s (%s), robot %s deg/s' % (jc['peak'], jc['joint'], fmt(lg['peak'] if lg else None, '%.2f')),
        'sent vs model: %s' % sv_txt])
    append_summary(dict(time=datetime.datetime.now().isoformat(timespec='seconds'), task='axis',
                        experiment=a.exp if a.exp else 'custom', vmax_mms=a.vmax, amax_mms2=a.amax, dt_s=a.dt,
                        send_dt_s=a.dt * a.send_step, axis_or_plane=AX, mode=mode_tag(a, mode), planned_duration_s=fmt(Tg, '%.3f'),
                        distance_or_radius_error_mm=fmt(r['error']), offaxis_or_out_of_plane_mm=fmt(r['offaxis']),
                        orientation_change_deg=fmt(r['rot_deg']), peak_joint_speed_model_degs=fmt(jc['peak'], '%.3f'),
                        peak_joint=jc['joint'], peak_joint_speed_robot_degs=fmt(lg['peak'] if lg else None, '%.3f'),
                        sent_vs_model_max_deg=fmt(sv, '%.2e'), result=r['result'], run_folder=os.path.relpath(out_dir, HERE)))
    print('\n' + REMINDER)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='app pose x y z rx ry rz at the start (the robot is there now)')
    ap.add_argument('--joints', type=float, nargs=6, metavar='DEG', help='app joints J1..J6 at the start = the IK start')
    ap.add_argument('--axis', required=True, choices=['x', 'y', 'z'], type=str.lower, help='ONE axis per command')
    ap.add_argument('--dist', type=float, default=DIST_MM, help='move in MY model [mm] (default %(default)s)')
    add_speed_args(ap)
    ap.add_argument('--status-ip', metavar='IP', help='optional: also read the controller status stream (read-only) for the robot log')
    ap.add_argument('--status-port', type=int, default=10000)
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--check-only', action='store_true', help='model trajectory + checks + files, nothing moves')
    a = ap.parse_args(parse_argv())
    if a.pose is None or a.joints is None:
        ap.error('give --pose and --joints (the app values where the robot is now)')
    resolve_speed(a, ap)
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')
    out_dir = os.path.join(HERE, 'relative_motion_results', a.tag,
                           '%s_%s_%s' % (a.axis.upper(), datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S'), mode))
    os.makedirs(out_dir, exist_ok=True)
    rep = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0, sys.stdout = sys.stdout, g.Tee(sys.stdout, rep)
    try:
        print('================ SPEED EXPERIMENT, AXIS MOVE (%s) ================' % mode.upper())
        run(a, out_dir)
    except KeyboardInterrupt:
        print('\nFinished by the operator (Ctrl-C). The robot is wherever it stopped: read the app before the next command.')
    finally:
        print('\nSaved: %s' % out_dir)
        sys.stdout = out0
        rep.close()
    if getattr(a, 'refuse_real', False):
        sys.exit(2)


if __name__ == '__main__':
    main()
