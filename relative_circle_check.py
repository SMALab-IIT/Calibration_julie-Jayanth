#!/usr/bin/env python3
"""relative_circle_check.py — SPEED-VARIATION experiment, circles: ONE plane at ONE speed level per command.

The robot's pose is the circle CENTRE. MY model moves the tool along a line to the radius point S = C + R u and once round
a full circle back to S, IN ONE MOVE with no stop; how far from S does the real robot end, at each speed? Absolute offsets
between MY model and the robot cancel in end - centre. Same style and shared helpers as relative_motion_check.py.

Speed levels (--exp; --vmax / --amax override; the same vmax / amax for the radius line and the circle):
    exp  vmax [mm/s]  amax [mm/s^2]
     1       50           100
     2       75           150
     3      100           200
     4      150           300

One command = one run:
  1. You jog the robot to the centre pose of this plane and type the app values: --pose x y z rx ry rz --joints J1..J6.
     Those joints are the IK start. Each plane may have its own centre.
  2. C_model = MY FK of the joints; IK(C_model) must return the joints (0.001 deg), else nothing moves.
  3. MODEL TRAJECTORY every --dt (default 0.008 s): line C -> S along u (+X for XY and XZ, +Y for YZ), trapezoid, speed 0
     at S, then one full circle S -> S (CCW by default), trapezoid; orientation held (MY FK of the joints). MY IK on every
     dt sample, seeded with the previous one. Checked before anything moves: joint speed <= 90 deg/s, joint ranges, jumps,
     sigma_min, closure in joint space. Written in full to <tag>_<PLANE>_model_8ms.csv (time, pose, joints, speeds, part).
  4. STREAM CHECK (relative_motion_check.stream_check): the 8 ms trajectory can not be streamed at 8 ms to the real
     controller; every 3rd point of it (24 ms) is sent and that is printed before the move; afterwards the points sent
     are compared with the 8 ms model.
  5. One move: model_move.py --line-circle PLANE R (all of axis_move.py's checks, ghost, 3 s Ctrl-C window, watchdog;
     real arm: stream-out hold, end rest, J6 exit turn and its return). The robot STOPS at S: no move back to the centre.
  6. ROBOT LOG every --dt over the whole task: <tag>_<PLANE>_robot_8ms.csv (+ _raw.csv), pose = MY FK of the logged joints.
  7. You type the app end pose. delta = app end - app centre:
       radius error = |delta| - R, out-of-plane error = delta . n, direction error = angle(delta, u),
       orientation error = geodesic(centre, end), CLOSURE error = |end - (centre + R u)| (the circle starts and ends at
       S): REACHED if <= 0.5 mm and orientation <= 0.1 deg. Also from the robot log (MY FK): closure_log = the end of the
       lap (final rest, before the real arm's J6 exit turn) vs S = C + R u, and corner_cut = the closest the arm came to S
       at the line -> circle turn (the real arm rounds that corner, it does not stop at S).
  8. Summary (<tag>_<PLANE>_summary.json / .txt), plots (<tag>_<PLANE>_plots.png), the 20 ms dataset + workbook as before,
     and ONE ROW appended to speed_experiment_summary.csv (shared with relative_motion_check.py).
  9. "Run complete. Reset the robot manually to the start pose, then run the next experiment."

Outputs: relative_circle_results/<tag>/<PLANE>_<time>_<check|rviz|real>/ (tag = exp<N>_v<vmax>_a<amax>, e.g. exp2_v75_a150).

  python3 relative_circle_check.py --exp 2 --plane XY --pose x y z rx ry rz --joints J1..J6 --check-only --real
  python3 relative_circle_check.py --exp 2 --plane XY --pose x y z rx ry rz --joints J1..J6 --real
  (RViz mock arm: the same without --real in both. Check-only exits 2 only when it is a check for the real arm
   (--check-only --real) and the real run would be refused, e.g. Exp 4 without --real-cap-mms 150; a plain
   --check-only is the RViz check and the 100 mm/s real cap does not stop it.)
"""
import argparse
import datetime
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ik_goto_check as g
import ik_distance_check as d
import experiment_record as er
import relative_motion_check as rm

PLANES = {'XY': ((1, 0, 0), (0, 1, 0)), 'XZ': ((1, 0, 0), (0, 0, 1)), 'YZ': ((0, 1, 0), (0, 0, 1))}
RADIUS_MM = 100.0
JUMP_CIRCLE_DEG = 5.0                   # configuration jump between two dt samples
PASS_MM, PASS_DEG = rm.PASS_MM, rm.PASS_DEG


def plane_vectors(p):
    e1, e2 = (np.array(v, float) for v in PLANES[p])
    return e1, e2, np.cross(e1, e2)


# =============================================================== the dt model trajectory
def model_line_circle(model, q_real, plane, R, dirn, a):
    """Line C -> S then the full circle, every dt, MY IK seeded along the path (as axis_move.run_line_circle on its grid).
    Returns ((t, Q, part, phi, s_line, Tg1, Tg2, C, e1, e2, n), '') or (None, why). part: 0 line, 1 circle."""
    e1, e2, nrm = plane_vectors(plane)
    T0 = model.fk(q_real)[0]
    C = T0[:3, 3].copy()
    t1, s1, Tg1 = rm.grid(R, a)
    tg1 = []
    for sk in s1:
        Tk = T0.copy(); Tk[:3, 3] = C + e1 * R * sk
        tg1.append(Tk)
    Q1, why = rm.ik_track(model, tg1, q_real, 'line')
    if Q1 is None:
        return None, why
    t2, s2, Tg2 = rm.grid(2 * math.pi * R, a)
    phi = dirn * 2 * math.pi * s2
    tg2 = []
    for ph in phi:
        Tk = T0.copy(); Tk[:3, 3] = C + R * (e1 * math.cos(ph) + e2 * math.sin(ph))
        tg2.append(Tk)
    Q2, why = rm.ik_track(model, tg2, Q1[-1], 'circle')
    if Q2 is None:
        return None, why
    t = np.concatenate([t1, t1[-1] + t2[1:]])
    Q = np.vstack([Q1, Q2[1:]])
    part = np.r_[np.zeros(len(t1), int), np.ones(len(t2) - 1, int)]
    phi_all = np.r_[np.zeros(len(t1)), np.degrees(phi[1:])]
    s_line = np.r_[R * s1, np.full(len(t2) - 1, R)]
    return (t, Q, part, phi_all, s_line, Tg1, Tg2, C, e1, e2, nrm), ''


# =============================================================== evaluation
def evaluate(model, plane, R, P_c, q_c, P_e, q_e):
    e1, e2, nrm = plane_vectors(plane)
    D = P_e[:3] - P_c[:3]
    target = P_c[:3] + R * e1
    rot = g.geodesic_deg(g.rpy_to_R(*P_c[3:]), g.rpy_to_R(*P_e[3:]))
    Dm = rm.fk_pose(model, np.radians(q_e))[:3] - rm.fk_pose(model, np.radians(q_c))[:3]
    r = dict(plane=plane, D=D, radius_err=float(np.linalg.norm(D) - R), out_of_plane=float(D @ nrm),
             direction_err=math.degrees(math.atan2(np.linalg.norm(np.cross(D, e1)), D @ e1)), rot_deg=rot,
             drpy=g.wrap180(P_e[3:] - P_c[3:]), closure=float(np.linalg.norm(P_e[:3] - target)),
             model_radius_err=float(np.linalg.norm(Dm) - R), model_out_of_plane=float(Dm @ nrm),
             real_minus_model=float(np.linalg.norm(D) - np.linalg.norm(Dm)))
    r['result'] = 'REACHED' if r['closure'] <= PASS_MM and rot <= PASS_DEG else 'NOT REACHED'
    return r


def print_run(r, R):
    print('\n================ RESULT: plane %s, R %g mm (app end - app centre) ================' % (r['plane'], R))
    print('  delta = end - centre   : dx %+.3f  dy %+.3f  dz %+.3f mm   |delta| %.3f mm' % (*r['D'], np.linalg.norm(r['D'])))
    print('  radius error |delta|-R : %+.3f mm' % r['radius_err'])
    print('  closure |end - S|      : %.3f mm  (S = centre + R u, where the circle starts and ends)' % r['closure'])
    print('  out-of-plane delta.n   : %+.3f mm' % r['out_of_plane'])
    print('  direction error        : %.4f deg (angle between delta and u)' % r['direction_err'])
    print('  orientation error      : %.4f deg (drpy %s)' % (r['rot_deg'], g.f6(r['drpy'], '%+.4f')))
    print('  -> %s (closure <= %g mm and orientation <= %g deg)' % (r['result'], PASS_MM, PASS_DEG))
    print('  MY model, joints really reached: radius error %+.3f mm, out of plane %+.3f mm -> real - model %+.3f mm'
          % (r['model_radius_err'], r['model_out_of_plane'], r['real_minus_model']))


def log_closure(lg, C, e1, e2, nrm, R):
    """From the robot log (MY FK of the logged joints), defined like the app values:
      closure_log  = the end of the lap (final rest, before the real arm's J6 exit turn) vs S = C + R u
      corner_cut   = the closest the arm came to S at the line -> circle turn. The real arm does NOT stop at S: the
                     controller rounds the corner (18 Nov: at u = 98 mm it was already 14.6 mm into the circle).
      t_junction   = the time of that closest approach; radius / out-of-plane errors of the lap's end.
    C, e1, e2, nrm, R in mm (C = MY FK of the centre joints). Returns dict or None."""
    if lg is None or not lg['m'].any():
        return None
    m, t, P = lg['m'], lg['t'], lg['P'][:, :3]
    dd = P - C
    S = C + R * e1
    # the turn: from the line's second half (u > R/2) until a quarter of the circle (|e2 part| > R/2)
    out = np.where(m & (dd @ e1 > R / 2))[0]
    if not len(out):
        return None
    quarter = np.where(m & (t > t[out[0]]) & (np.abs(dd @ e2) > R / 2))[0]
    t_q = t[quarter[0]] if len(quarter) else t[out[-1]]
    turn = np.where(m & (t >= t[out[0]]) & (t <= t_q))[0]
    dS = np.linalg.norm(P[turn] - S, axis=1)
    kj = int(turn[np.argmin(dS)])
    # end of the lap = the final rest: J1..J5 settled on their last values (the J6 exit turn moves J6 only) and J6 not
    # yet turning -> works with and without the exit turn (the mock arm has none)
    Qa, meas = lg['Q'], np.where(m)[0]
    qf = Qa[meas[-1]]
    at = m & np.all(np.abs(Qa[:, :5] - qf[:5]) < 0.02, axis=1)
    moving = meas[~at[meas]]
    later = meas[meas > moving[-1]] if len(moving) else meas
    if not len(later):
        return None
    ka = int(later[0])                                               # first sample of the final rest
    rest = at & (t >= t[ka]) & (np.abs(Qa[:, 5] - Qa[ka, 5]) < 0.02)
    ke = int(np.where(rest)[0][-1])
    p_end = P[rest].mean(0)
    return dict(closure_log=float(np.linalg.norm(p_end - S)), corner_cut=float(dS.min()), t_junction=float(t[kj]),
                t_end=float(t[ke]), radius_err_log=float(math.hypot((p_end - C) @ e1, (p_end - C) @ e2) - R),
                out_of_plane_log=float((p_end - C) @ nrm), kj=kj)


def plots(path, title, t, part, P, V, C, e1, e2, nrm, R, lg, lc, note):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title)
    dm = P[:, :3] - C
    u, v = dm @ e1, dm @ e2
    circ = part == 1
    ax[0, 0].plot(u, v, label='model')
    ax[0, 1].plot(t[circ], (np.hypot(u, v)[circ] - R) * 1000, label='model')
    ax[1, 0].plot(t, (dm @ nrm) * 1000, label='model')
    for j in range(6):
        ax[1, 1].plot(t, V[:, j], label='J%d model' % (j + 1))
    if lg is not None and lg['m'].any():
        m = lg['m']
        tr = lg['t'] - lg['t_motion']
        dr = lg['P'][:, :3] - C
        ur, vr = dr @ e1, dr @ e2
        sel = m & (tr > -0.5)
        ax[0, 0].plot(ur[sel], vr[sel], '.', ms=2, label='robot (MY FK of /joint_states)')
        if lc is not None:
            on = sel & (np.arange(len(tr)) >= lc['kj'])
            ax[0, 1].plot(tr[on], (np.hypot(ur, vr)[on] - R) * 1000, '.', ms=2, label='robot (from its closest approach to S)')
        ax[1, 0].plot(tr[sel], (dr @ nrm)[sel] * 1000, '.', ms=2, label='robot')
        for j in range(6):
            ax[1, 1].plot(tr[sel], lg['V'][sel, j], '--', lw=0.8, label='J%d robot' % (j + 1))
    ax[0, 0].set(xlabel='along e1 from the centre [mm]', ylabel='along e2 [mm]', title='path in the plane')
    ax[0, 0].set_aspect('equal', 'datalim')
    ax[0, 1].set(xlabel='time from motion start [s] (robot: command clock, the arm lags)', ylabel='radius - R [um]', title='radial error on the circle')
    ax[1, 0].set(xlabel='time from motion start [s]', ylabel='out of plane [um]', title='out-of-plane error')
    ax[1, 1].set(xlabel='time from motion start [s]', ylabel='joint speed [deg/s]', title='joint speeds (limit %g deg/s)' % rm.JOINT_SPEED_LIMIT_DEGS)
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
    p = a.plane
    R = a.radius
    dirn = 1 if a.dir == 'ccw' else -1
    q_real = np.radians(a.joints)
    P_real = np.array(a.pose, float)
    base = os.path.join(out_dir, '%s_%s' % (a.tag, p))
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')

    T, q_ik, dev = rm.self_check(model, q_real)
    C_pose = g.pose_row(T)
    print('\n================ CENTRE (typed in the command) ================')
    print('joints [deg]      : %s' % g.f6(a.joints))
    print('app pose          : %s' % g.f6(P_real))
    print('C_model = MY FK   : %s' % g.f6(C_pose))
    print('app - C_model     : %s mm  |%.3f| mm (absolute offset of MY model: cancels in end - centre)'
          % (g.f6(P_real[:3] - C_pose[:3], '%+.3f'), np.linalg.norm(P_real[:3] - C_pose[:3])))
    print('IK(C_model) - joints: max %.2e deg -> %s (limit %g)' % (dev, 'PASS' if dev <= rm.SELF_TOL_DEG else 'FAIL', rm.SELF_TOL_DEG))
    if dev > rm.SELF_TOL_DEG:
        print('[STOP] MY model\'s IK does not return the centre joints. Nothing moves.')
        return

    res, why = model_line_circle(model, q_real, p, R, dirn, a)
    if res is None:
        print('[STOP] model trajectory: %s. Nothing moves.' % why)
        return
    t, Q, part, phi, s_line, Tg1, Tg2, C, e1, e2, nrm = res
    ua = 'XYZ'[int(np.argmax(np.abs(e1)))]
    print_speed_txt = 'plane %s: line centre -> S = C + %g mm along +%s, then one full circle %s back to S, one move, no return' \
                      % (p, R, ua, a.dir.upper())
    rm.print_speed(a, print_speed_txt, Tg1 + Tg2, len(t))
    print('                  (line %.3f s + circle %.3f s, the same vmax / amax for both)' % (Tg1, Tg2))
    jc = rm.joint_check(model, t, Q)
    closes = float(np.degrees(np.abs(Q[-1] - Q[np.argmax(part == 1) - 1])).max())
    print('[%s] the circle closes in joint space: end vs S joints %.2e deg' % ('PASS' if closes < 1e-3 else 'WARN', closes))
    rm.speed_cap_warning(a)
    resampled = rm.stream_check(a)
    if a.real or a.check_only:
        rm.lpf_report(a, Q)
    model_csv = base + '_model_%s.csv' % a.dt_label
    P, vt = rm.write_model_csv(model_csv, t, Q, model, jc['V'], ['part', 'phi_deg', 'line_mm'],
                               [['line' if pk == 0 else 'circle', rm.fmt(ph), rm.fmt(sl)] for pk, ph, sl in zip(part, phi, s_line)])
    print('\nmodel trajectory: %s (%d rows, %g s apart, %.3f s)' % (model_csv, len(t), a.dt, t[-1]))
    dm = P[:, :3] - C
    on_c = part == 1
    print('model deviation from the circle: radial %.3f um, out of plane %.3f um'
          % (np.abs(np.hypot(dm[on_c] @ e1, dm[on_c] @ e2) - R).max() * 1000, np.abs(dm @ nrm).max() * 1000))
    info = dict(task='circle', experiment=a.exp, tag=a.tag, plane=p, radius_mm=R, dir=a.dir, u_axis=ua, vmax_mms=a.vmax,
                amax_mms2=a.amax, dt_s=a.dt, send_dt_s=a.dt * a.send_step, send_every_nth_model_point=a.send_step,
                resampled_for_sending=resampled, mode=mode, planned_duration_s=float(Tg1 + Tg2), line_s=float(Tg1),
                circle_s=float(Tg2), model_samples=len(t), centre_pose_app=list(P_real), centre_joints=list(a.joints),
                centre_model_mm=list(C), peak_joint_speed_model_degs=jc['peak'], peak_joint=jc['joint'],
                peak_joint_speed_model_per_joint_degs=list(jc['peak_all']), joint_limit_margin_deg=jc['margin'],
                sigma_min=jc['sigma_min'], joint_space_closure_deg=closes, model_trajectory=os.path.basename(model_csv))
    if a.check_only:
        plots(base + '_plots.png', '%s %s R %g, %g mm/s, %g mm/s^2, dt %g s (model only, check)' % (a.tag, p, R, a.vmax, a.amax, a.dt),
              t, part, P, jc['V'], C, e1, e2, nrm, R, None, None, 'check only: nothing moved')
        rm.write_summary(base, info, ['%s circle %s R %g mm CHECK ONLY: nothing moved' % (a.tag, p, R),
                                      'vmax %g mm/s, amax %g mm/s^2, dt %g s, planned duration %.3f s (line %.3f + circle %.3f)'
                                      % (a.vmax, a.amax, a.dt, Tg1 + Tg2, Tg1, Tg2),
                                      'peak joint speed (model) %.2f deg/s (%s)' % (jc['peak'], jc['joint'])])
        print('plots: %s_plots.png' % base)
        print('\nCheck only: nothing moved, no row added to the summary table. model_move.py repeats every check on the '
              'points it sends, with collisions.')
        return

    cur_pose, cur_joints = P_real.copy(), np.array(a.joints, float)
    if not a.real:                                          # mock arm: place it at the centre first (positioning only)
        if not d.move(a, cur_pose, cur_joints, q_real, 'place the mock arm at the centre'):
            return
        cur_pose, cur_joints = d.read_arm(a, 'centre', q_real)
    P_c, q_c = cur_pose.copy(), cur_joints.copy()
    exp = er.Experiment(out_dir, 'circle_%s_%s' % (p, a.tag), 'circle', p, a.real,
                        dict(radius_mm=R, radius_nominal_mm=R, vmax=a.vmax, amax=a.amax, dir=a.dir, phi0=0.0, centre_mm=list(C),
                             line_then_circle=True, test='speed experiment (circle, one move)', experiment=a.exp, tag=a.tag,
                             dt_model_s=a.dt))
    exp.event('t_centre_reached')
    exp.milestone('Circle_Centre', P_c, q_c, a.real)
    move_dir = os.path.join(out_dir, 'move')
    trace = base + '_robot_%s.csv' % a.dt_label
    print('\n---- One move: line to S, then the circle, at %g mm/s, %g mm/s^2 (model_move.py --line-circle) ----' % (a.vmax, a.amax))
    cmd = [sys.executable, os.path.join(HERE, 'model_move.py'), '--joints', *['%.6f' % v for v in q_c],
           '--pose', *['%.4f' % v for v in P_c], '--line-circle', p, '%.6f' % R, '--dir', a.dir,
           '--vmax', '%g' % a.vmax, '--amax', '%g' % a.amax, '--out-dir', move_dir,
           '--trace', trace, '--trace-hz', '%.6f' % a.trace_hz] + (['--real'] if a.real else []) + rm.child_args(a)
    if a.status_ip:
        cmd += ['--status-ip', a.status_ip, '--status-port', str(a.status_port)]
    rc = d.run_child(cmd)
    d.trace_summary(trace)
    if rc:
        print('[STOP] model_move.py exit code %d: the move was refused or did not finish.' % rc)
        return
    P_e, q_e = d.read_arm(a, 'END pose (back at the radius point S)', Q[-1])
    exp.milestone('Circle_End', P_e, q_e, a.real)
    exp.finish(os.path.join(move_dir, 'dataset_raw'), 'circle')
    r = evaluate(model, p, R, P_c, q_c, P_e, q_e)
    print_run(r, R)

    lg = rm.robot_log(trace, move_dir)
    lc = log_closure(lg, C, e1, e2, nrm, R)
    sv, sv_txt = rm.sent_vs_model(move_dir, Q, a.send_step)
    print('\n---- points sent vs the %g ms model ----\n%s' % (a.dt * 1000, sv_txt))
    if lg is not None:
        print('robot log: %s\n  %d rows every %g s over %.2f s (whole task), %d with real feedback; pose = MY FK of the logged '
              'joints (the controller gives no pose at this rate)' % (trace, lg['n'], a.dt, lg['t'][-1], lg['n_meas']))
        print('peak joint speed: model %.2f deg/s (%s), robot %.2f deg/s' % (jc['peak'], jc['joint'], lg['peak']))
    if lc is not None:
        print('robot log (MY FK): closure %.3f mm (end of the lap, t %.2f s, vs S = C + R u), radius error %+.3f mm, out of '
              'plane %+.3f mm; corner cut at S %.3f mm (closest approach at t %.2f s: the arm does not stop at S)'
              % (lc['closure_log'], lc['t_end'], lc['radius_err_log'], lc['out_of_plane_log'], lc['corner_cut'], lc['t_junction']))
    plots(base + '_plots.png', '%s %s R %g, %g mm/s, %g mm/s^2, dt %g s, %s' % (a.tag, p, R, a.vmax, a.amax, a.dt, mode),
          t, part, P, jc['V'], C, e1, e2, nrm, R, lg, lc,
          'app: radius error %+.3f mm | closure %.3f mm | out of plane %+.3f mm | orientation %.4f deg | %s'
          % (r['radius_err'], r['closure'], r['out_of_plane'], r['rot_deg'], r['result']))
    print('plots: %s_plots.png' % base)
    info.update(end_pose_app=list(P_e), end_joints=list(q_e), dx_mm=r['D'][0], dy_mm=r['D'][1], dz_mm=r['D'][2],
                radius_error_mm=r['radius_err'], closure_error_mm=r['closure'], out_of_plane_mm=r['out_of_plane'],
                direction_error_deg=r['direction_err'], orientation_error_deg=r['rot_deg'], drpy_deg=list(r['drpy']),
                result=r['result'], model_radius_error_mm=r['model_radius_err'], model_out_of_plane_mm=r['model_out_of_plane'],
                real_minus_model_mm=r['real_minus_model'], peak_joint_speed_robot_degs=lg['peak'] if lg else None,
                closure_error_log_mm=lc['closure_log'] if lc else None, corner_cut_at_S_mm=lc['corner_cut'] if lc else None, radius_error_log_mm=lc['radius_err_log'] if lc else None,
                out_of_plane_log_mm=lc['out_of_plane_log'] if lc else None, sent_vs_model_max_deg=sv, sent_vs_model=sv_txt,
                robot_log=os.path.basename(trace))
    rm.write_summary(base, info, [
        '%s  circle %s R %g mm %s  vmax %g mm/s  amax %g mm/s^2  dt %g s  (%s)' % (a.tag, p, R, a.dir.upper(), a.vmax, a.amax, a.dt, mode),
        'planned duration %.3f s (line %.3f + circle %.3f); sent every %s model point (%g ms)'
        % (Tg1 + Tg2, Tg1, Tg2, rm.ordinal(a.send_step), a.dt * a.send_step * 1000),
        'app: radius error %+.3f mm, closure %.3f mm, out of plane %+.3f mm, direction %.4f deg, orientation %.4f deg'
        % (r['radius_err'], r['closure'], r['out_of_plane'], r['direction_err'], r['rot_deg']),
        'result %s (closure <= %g mm, orientation <= %g deg)' % (r['result'], PASS_MM, PASS_DEG),
        'robot log (MY FK): closure %s mm, radius error %s mm, corner cut at S %s mm'
        % (rm.fmt(lc['closure_log'] if lc else None, '%.3f'), rm.fmt(lc['radius_err_log'] if lc else None, '%+.3f'),
           rm.fmt(lc['corner_cut'] if lc else None, '%.3f')),
        'peak joint speed model %.2f deg/s (%s), robot %s deg/s' % (jc['peak'], jc['joint'], rm.fmt(lg['peak'] if lg else None, '%.2f')),
        'sent vs model: %s' % sv_txt])
    rm.append_summary(dict(time=datetime.datetime.now().isoformat(timespec='seconds'), task='circle',
                           experiment=a.exp if a.exp else 'custom', vmax_mms=a.vmax, amax_mms2=a.amax, dt_s=a.dt,
                           send_dt_s=a.dt * a.send_step, axis_or_plane=p, mode=rm.mode_tag(a, mode), planned_duration_s=rm.fmt(Tg1 + Tg2, '%.3f'),
                           distance_or_radius_error_mm=rm.fmt(r['radius_err']), closure_error_mm=rm.fmt(r['closure']),
                           closure_error_log_mm=rm.fmt(lc['closure_log'] if lc else None),
                           offaxis_or_out_of_plane_mm=rm.fmt(r['out_of_plane']), orientation_change_deg=rm.fmt(r['rot_deg']),
                           peak_joint_speed_model_degs=rm.fmt(jc['peak'], '%.3f'), peak_joint=jc['joint'],
                           peak_joint_speed_robot_degs=rm.fmt(lg['peak'] if lg else None, '%.3f'),
                           sent_vs_model_max_deg=rm.fmt(sv, '%.2e'), result=r['result'], run_folder=os.path.relpath(out_dir, HERE)))
    print('\n' + rm.REMINDER)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='app pose NOW = the circle centre (commas or spaces)')
    ap.add_argument('--joints', type=float, nargs=6, metavar='DEG', help='app joints NOW = the IK start')
    ap.add_argument('--circle', action='store_true', help='(accepted for the task wording; this script always runs circles)')
    ap.add_argument('--plane', required=True, type=str.upper, choices=list(PLANES), help='ONE plane per command')
    ap.add_argument('--radius', type=float, default=RADIUS_MM, help='R [mm] (default %(default)s)')
    ap.add_argument('--dir', default='ccw', choices=['ccw', 'cw'], type=str.lower, help='about e1 x e2 (default ccw)')
    rm.add_speed_args(ap)
    ap.add_argument('--status-ip', metavar='IP', help='optional: also read the controller status stream (read-only) for the robot log')
    ap.add_argument('--status-port', type=int, default=10000)
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--check-only', action='store_true', help='model trajectory + checks + files, nothing moves')
    a = ap.parse_args(rm.parse_argv())
    if a.pose is None or a.joints is None:
        ap.error('give --pose and --joints (the app values where the robot is now = the centre)')
    if a.radius <= 0:
        ap.error('--radius must be > 0')
    rm.resolve_speed(a, ap)
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')
    out_dir = os.path.join(HERE, 'relative_circle_results', a.tag,
                           '%s_%s_%s' % (a.plane, datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S'), mode))
    os.makedirs(out_dir, exist_ok=True)
    rep = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0, sys.stdout = sys.stdout, g.Tee(sys.stdout, rep)
    try:
        print('================ SPEED EXPERIMENT, CIRCLE (%s) ================' % mode.upper())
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
