#!/usr/bin/env python3
"""ik_circle_complete_check.py — does the robot trace the COMPLETE circle MY model commands, in ONE continuous move?

The circle maths are the ones in XY/XZ/YZ_CIRCLE.m:
  p(phi) = C + R (e1 cos(phi) + e2 sin(phi)),   phi = phi0 + dir * 360 deg * s,  s = 0 .. 1 (trapezoid / quintic profile)
  plane XY: e1 = x, e2 = y (z constant)    normal +Z
  plane XZ: e1 = x, e2 = z (y constant)    normal -Y   (e1 x e2, as in the .m)
  plane YZ: e1 = y, e2 = z (x constant)    normal +X
  dir = +1 CCW / -1 CW about that normal. Orientation fixed: R0 from the centre rpy, R = Rz Ry Rx.
  DH table + tcp: the 12-row table of the .m files (read from Jaka_zu5_fk_validate6.m), unchanged.

Why this file exists: with the circle cut into joint moves between points, 0 -> 360 deg started and ended at the SAME
pose, so the joint move was 0 deg and the arm did not move. Now the whole circle is ONE trajectory (axis_move.py /
model_move.py --circle): the path is solved by IK every 24 ms, checked, then sent to the controller as one motion with
no stop on the way. The app is read only at the start point and at the end (= the start point again).

Flow (CASE 2: every move sends only MY model's IK, and each stage starts where the arm REALLY is)
  0. Plan (nothing moves): IK of the desired centre (--centre, default = --pose) and of the circle points (every --step
     deg, table only), walked along the arc in 2 deg steps. Checks: IK converged, joints in limits, no joint jump > 20 deg
     in one fine step (= configuration flip), no singularity. Any FAIL = nothing moves.
  1. CENTRE: ONE move to MY IK of the desired centre (no retry, no correction), then read the app. The pose the arm
     REALLY reached is the circle centre from here on (desired - reached is reported). The plan is redone around it.
  2. ALONG THE RADIUS: from the reached centre to the start point C + R e1(phi0). When that is along X, Y or Z (phi0 =
     0 / 90 / 180 / 270) it is a straight line of MY IK (model_move.py --move), traced at 125 Hz; otherwise one joint
     move. Then read the app = the REACHED start point (reached - planned is reported).
  3. CIRCLE (--radius-source reached, default): R = the radius the arm REALLY moved (in-plane distance reached centre ->
     reached start), phi0 = its direction, centre = the reached centre moved into the plane of the reached start
     (reported), orientation of the reached start: the first circle point IS the reached start. --radius-source nominal
     keeps --radius about the reached centre. ONE call of model_move.py --circle, once round and back to it. Real arm:
     a hold until moveit_server has sent every point, the lap, a 1 s rest, a 0.5 deg J6 turn (so the driver cannot end the
     goal early), then J6 turned back by a separate small move. model_move.py checks
     every sample (limits, joint speed, tool speed, singularity, collisions, deviation from the circle), shows the ghost
     in RViz, waits 3 s for Ctrl-C, then moves, traced at 125 Hz. Then the app is read once, at the end.
  4. Report: centre (reached - desired), start point (reached - planned), CLOSURE (end reading - reached start: the
     target pose of a full lap), and the circle fit through the executed path (radius, centre shift from the REACHED
     centre, plane tilt, flatness, direction, orientation) next to the same fit through the planned path.

  What the executed path is: the joints the controller reports while moving, put through MY model. It shows how well the
  arm followed the planned circle, but it is the model answering itself. The test against the controller is the app pose
  at the start and at the end (closure). For the physical circle, also measure the tool tip (dial gauge, laser tracker).

Run
  RViz mock arm (demo.launch.py running; the "app" values are read from the mock arm):
    python3 ik_circle_complete_check.py --pose X Y Z RX RY RZ --joints J1 .. J6 --plane XY --radius 100 --dir ccw
  Real arm (moveit_server running), you type the app values after the start point and at the end:
    python3 ik_circle_complete_check.py --pose ... --joints ... --plane XY --radius 50 --real
  Plan and check only, nothing moves:
    python3 ik_circle_complete_check.py --pose ... --joints ... --plane XY --radius 100 --check-only
  Slower / faster circle (trapezoid, default 50 mm/s and 100 mm/s^2; the real arm is capped at 100 mm/s):
    python3 ik_circle_complete_check.py ... --vmax 30 --amax 60
  All three planes in turn (XY, XZ, YZ; same centre, each starts from where the arm is after the one before):
    python3 ik_circle_complete_check.py --pose ... --joints ... --all-planes --radius 50 [--real]

  Real arm, recorded from the very start of the move: add --status-ip 192.168.0.50 (READ-ONLY controller status
  stream, port 10000; /joint_states is silent while moveit_server streams the trajectory). jaka_status_reader.py
Outputs: circle_check_results/<time>_<plane>_R<r>_<rviz|real|check>/   (one folder per plane)
  report.txt, attempts.csv (every positioning move and the circle: target, joints sent, reading, errors),
  points.csv (start and end readings), summary.csv,
  trace_<plane>_radial_<time>.csv = the move along the radius (same columns), radial_move/ = its model_move report,
  trace_<plane>_<time>.csv = the real joint feedback of the circle move every 8 ms = 125 Hz (ramp, circle, settling):
    t_s, measured (1 real feedback, 0 = blank: none arrived), J1..J6 actual + commanded, MY FK pose, planned pose,
    errors, tool speed, src_gap_ms; trace_<plane>_<time>_raw.csv = every raw feedback sample,
  circle_move/ (report.txt, planned.csv, executed.csv of the one continuous move, written by model_move.py)
"""
import argparse
import csv
import datetime
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import subprocess

import ik_distance_check as d
import ik_goto_check as g
import experiment_record as er

PLANES = {'XY': ([1, 0, 0], [0, 1, 0]), 'XZ': ([1, 0, 0], [0, 0, 1]), 'YZ': ([0, 1, 0], [0, 0, 1])}
JUMP_FAIL_DEG = 20.0                      # sudden joint jump while walking the arc in fine steps = configuration flip
POINT_WARN_DEG = 50.0                     # joint change between neighbour POINTS: warn (a long joint move, curved tool path)
SUB_DEG, SUB_MM = 2.0, 5.0                # walk step along the arc [deg] and from the centre out to the start [mm]
CONFIG_DEG = 5.0                          # execution IK vs planned IK differs more = another configuration -> stop
PASS_MM = 0.5                             # radius error limit for PASS (choose before the test)
CENTRE_TOL_MM, START_TOL_MM, TOL_DEG, MAX_ATTEMPTS = 1.0, 1.0, 0.1, 3
CLOSE_TOL_MM = 1.0                        # end of the lap vs the start (app readings) for PASS
VMAX_MMS, AMAX_MMS2, T_END_S = 50.0, 100.0, 6.0   # circle profile, same defaults as axis_move.py
PLAN_STEP_DEG = 90.0                      # spacing of the points in the plan table only; the arm moves in ONE motion


# =============================================================== geometry + IK
def circle_points(C, R, plane, direction, phi0, step, close):
    e1, e2 = (np.array(v, float) for v in PLANES[plane])
    n = int(round(360.0 / step))
    ks = list(range(n)) + ([n] if close else [])
    phis = [phi0 + direction * k * step for k in ks]
    pts = [C + R * (e1 * math.cos(math.radians(p)) + e2 * math.sin(math.radians(p))) for p in phis]
    return phis, pts, e1, e2


def radial_chain(C, p, R, rpy):
    n = max(1, int(math.ceil(R / SUB_MM)))
    return [np.hstack([C + (p - C) * (i / n), rpy]) for i in range(1, n + 1)]


def arc_chain(C, R, e1, e2, phi_a, phi_b, rpy):
    n = max(1, int(math.ceil(abs(phi_b - phi_a) / SUB_DEG)))
    out = []
    for i in range(1, n + 1):
        ph = math.radians(phi_a + (phi_b - phi_a) * i / n)
        out.append(np.hstack([C + R * (e1 * math.cos(ph) + e2 * math.sin(ph)), rpy]))
    return out


def walk(model, q0, poses):
    """IK along a chain of poses, each seeded from the one before. Returns (q at the last pose, largest
    joint step between consecutive poses [deg]), or (None, ...) if IK fails on the way."""
    q, big = q0, 0.0
    for pose in poses:
        qn = g.ik_solve(model, g.pose_T(pose), q)
        qn = None if qn is None else g.nearest_in_limits(model, qn, q)
        if qn is None:
            return None, big
        big = max(big, np.degrees(np.abs(qn - q)).max())
        q = qn
    return q, big


def ik_seeded(model, pose, seed):
    q = g.ik_solve(model, g.pose_T(pose), seed)
    return None if q is None else g.nearest_in_limits(model, q, seed)


def pose_error(target, real):
    dp = np.asarray(real[:3]) - np.asarray(target[:3])
    return dp, float(np.linalg.norm(dp)), g.geodesic_deg(g.pose_T(target)[:3, :3], g.pose_T(real)[:3, :3])


# =============================================================== 0. plan
def plan(model, a):
    """IK for the centre and every point (model only), with all checks. Returns the plan, or None (FAIL)."""
    centre = np.array(a.centre, float)
    C, R0rpy = centre[:3], centre[3:]
    q_now = np.radians(a.joints)
    print('\n================ STEP 0: plan (nothing moves) ================')
    print('actual pose now (app) : %s\nactual joints now     : %s' % (g.f6(a.pose), g.f6(a.joints)))
    print('desired centre        : %s%s' % (g.f6(centre), '' if a.centre_given else '  (= the actual pose now)'))
    print('MY FK of the actual joints vs the actual pose: %.3f mm  (the model vs controller offset here)'
          % np.linalg.norm(np.array(a.pose[:3]) - model.fk(q_now)[0][:3, 3]))
    q_c = ik_seeded(model, centre, q_now)
    if q_c is None:
        sols = g.ik_all(model, g.pose_T(centre), q_now)
        if not sols:
            print('[FAIL] IK found no solution for the centre.')
            return None
        q_c = sols[0]
        print('(IK seeded with the actual joints did not converge; using the IK solution closest to them)')
    print('q_centre [deg]        : %s   (q_centre - actual joints: %s)'
          % (g.f6(np.degrees(q_c), '%.4f'), g.f6(np.degrees(q_c - q_now), '%+.4f')))

    phis, pts, e1, e2 = circle_points(C, a.radius, a.plane, a.direction, a.phi0, a.step, a.close)
    print('\nplane %s (constant %s), R = %g mm, %s, phi0 = %g deg, step %g deg, %d points (point 1 = the start point)'
          % (a.plane, 'xyz'[int(np.argmax(np.abs(np.cross(e1, e2))))], a.radius, 'CCW' if a.direction > 0 else 'CW',
             a.phi0, a.step, len(pts)))
    print('orientation held at the centre rpy %s (R = Rz Ry Rx)' % g.f6(R0rpy))
    print('last point (phi %g deg) = back at the start point at the end of the lap. These points are the plan table only: the arm '
          'does NOT stop at them, it runs the whole circle in one motion.' % phis[-1])
    print('\n  #   phi[deg]   target x y z [mm]               IK J1..J6 [deg]%s pos err   sigma  joint move from previous [deg]' % (' ' * 40))
    nfail, nwarn, Q, q_prev, phi_prev = 0, 0, [], q_c, None
    for k, (phi, p) in enumerate(zip(phis, pts)):
        chain = radial_chain(C, p, a.radius, R0rpy) if phi_prev is None else arc_chain(C, a.radius, e1, e2, phi_prev, phi, R0rpy)
        q, sub = walk(model, q_prev, chain)
        if q is None:
            print('  %-2d %8.1f   %s   [FAIL] IK lost the solution on the way here (outside the workspace or the limits)'
                  % (k + 1, phi, g.f6(p, '%9.2f')))
            nfail += 1
            break
        err = np.linalg.norm(model.fk(q)[0][:3, 3] - p)
        sig = g.sigma_min(model, q)
        dq = np.degrees(np.abs(q - q_prev))
        flags = []
        if err > 1e-3:
            flags.append('IK not converged'); nfail += 1
        if sub > JUMP_FAIL_DEG:
            flags.append('FAIL configuration flip: %.1f deg in one %s step' % (sub, '%g deg' % SUB_DEG if phi_prev is not None else '%g mm' % SUB_MM)); nfail += 1
        if dq.max() > POINT_WARN_DEG:
            flags.append('warn: J%d moves %.1f deg from the previous point' % (dq.argmax() + 1, dq.max())); nwarn += 1
        if sig < g.SIGMA_FAIL:
            flags.append('FAIL singular'); nfail += 1
        elif sig < g.SIGMA_WARN:
            flags.append('warn: near singular'); nwarn += 1
        print('  %-2d %8.1f   %s   %s  %.1e  %.4f  %6.2f  %s' % (k + 1, phi, g.f6(p, '%9.2f'), g.f6(np.degrees(q), '%8.2f'),
                                                               err, sig, dq.max(), ('[%s]' % '; '.join(flags)) if flags else ''))
        Q.append(q)
        q_prev, phi_prev = q, phi
    if g.sigma_min(model, q_c) < g.SIGMA_FAIL:
        print('[FAIL] the centre itself is singular (sigma_min %.4f).' % g.sigma_min(model, q_c)); nfail += 1
    print('\nCHECKS: %d failure(s), %d warning(s)  (flip = > %g deg in one fine step along the arc; point-to-point > %g deg = warn;'
          ' sigma_min warn %g / fail %g)' % (nfail, nwarn, JUMP_FAIL_DEG, POINT_WARN_DEG, g.SIGMA_WARN, g.SIGMA_FAIL))
    if nfail:
        print('RESULT: NOT runnable as set. Try a smaller radius, another phi0 / plane, or another centre pose.')
        return None
    print('RESULT: all points reachable in one configuration.')
    print('Note: the circle is one continuous trajectory (model_move.py --circle); its 24 ms samples are checked again there, with collisions and speeds.')
    return dict(centre=centre, C=C, R0rpy=R0rpy, q_c=q_c, phis=phis, pts=pts, Q=Q, e1=e1, e2=e2)


# =============================================================== moves
class Run:
    """Everything measured, for the report and the CSV files."""

    def __init__(self, a, model, pl, out_dir):
        self.a, self.model, self.pl = a, model, pl
        self.cur_pose, self.cur_joints = np.array(a.pose, float), np.array(a.joints, float)
        self.log = []                  # every move
        self.centre = None             # final (stage result dict)
        self.start = None
        self.circle_end = None         # the reading at the end of the circle (log entry)
        self.circle_rc = None          # exit code of model_move.py --circle
        self.circle_dir = os.path.join(out_dir, 'circle_move')
        self.out_dir = out_dir
        self.exp = er.Experiment(out_dir, 'circle_%s' % a.plane, 'circle', a.plane, a.real,
                                 dict(radius_mm=a.radius, vmax=a.vmax, amax=a.amax, dir=a.dir, phi0=a.phi0, profile=a.profile,
                                      desired_centre=list(a.centre), typed_pose=list(a.pose), typed_joints=list(a.joints),
                                      source_run=os.path.relpath(out_dir, HERE)))
        self.trace = os.path.join(out_dir, 'trace_%s_%s.csv' % (a.plane, datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')))

    def go(self, stage, attempt, target, q, label):
        """One joint move + one reading, logged. Returns the reading, or None when the move did not complete."""
        if not d.move(self.a, self.cur_pose, self.cur_joints, q, label):
            return None
        return self.read(stage, attempt, target, q, label)

    def read(self, stage, attempt, target, q, label):
        """One reading of the arm after a move, logged."""
        pose, joints = d.read_arm(self.a, label, q)
        dp, ep, er = pose_error(target, pose)
        jerr = float(np.abs(joints - np.degrees(q)).max())
        self.log.append(dict(stage=stage, attempt=attempt, target=np.array(target), q=np.degrees(q), pose=pose,
                             joints=joints, dp=dp, pos_err=ep, rot_err=er, joint_err=jerr))
        print('  %s attempt %d: error dx %+.3f dy %+.3f dz %+.3f |d| %.3f mm, rot %.4f deg, max|J real - sent| %.4f deg'
              % (stage, attempt, *dp, ep, er, jerr))
        self.cur_pose, self.cur_joints = pose, joints
        return pose, joints

    def circle(self, target, q_end):
        """ONE continuous circle from the start point just reached (model_move.py --circle), then one reading.
        q_end = the joints the circle ends at (= the start point joints). Returns the reading, or None."""
        a, pl = (getattr(self, 'a_circle', None) or self.a), self.pl
        os.makedirs(self.circle_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, 'model_move.py'),
               '--joints', *['%.6f' % v for v in self.cur_joints], '--pose', *['%.4f' % v for v in self.cur_pose],
               '--circle', a.plane, '%.6f' % a.radius, '--centre', *['%.6f' % v for v in pl['centre']],
               '--dir', a.dir, '--phi0=%.9f' % a.phi0, '--laps', '1',      # '=' form: a negative value is not an option
               '--profile', a.profile, '--vmax', '%g' % a.vmax, '--amax', '%g' % a.amax, '--tend', '%g' % a.tend,
               '--out-dir', self.circle_dir, '--trace', self.trace, '--start-from', 'joints'] + (['--real'] if a.real else [])
        if getattr(a, 'status_ip', None):              # read-only controller stream for the trace (see jaka_status_reader.py)
            cmd += ['--status-ip', a.status_ip, '--status-port', str(a.status_port)]
        print('\n---- circle: ONE continuous move, %g deg from phi0 = %g, %s ----'
              % (360.0, a.phi0, 'trapezoid %g mm/s, %g mm/s^2' % (a.vmax, a.amax) if a.profile == 'trapezoid' else 'quintic %g s' % a.tend))
        sys.stdout.flush()
        p, cancelled = subprocess.Popen(cmd, stdin=subprocess.DEVNULL), False   # its own "type the pose" prompt is skipped
        while True:
            try:
                rc = p.wait()
                break
            except KeyboardInterrupt:                                           # the same Ctrl-C cancels model_move
                cancelled = True
                print('\n(Ctrl-C: waiting for model_move to stop the arm)', flush=True)
        if cancelled:
            raise KeyboardInterrupt
        self.circle_rc = rc
        d.trace_summary(self.trace)
        if not os.path.exists(os.path.join(self.circle_dir, 'executed.csv')):
            print('model_move.py exit code %d: the circle was refused, or cancelled in the preview. The arm did not move round the circle.' % rc)
            return None
        if rc:
            print('model_move.py exit code %d: the circle did not finish (stalled, off the circle or stopped). Reading where the arm is.' % rc)
        return self.read('circle', 1, target, q_end, 'END of the circle (back at the start point)')


def execute(a, model, pl, run):
    """CASE 2, steps 1-3 on the arm: every move sends only MY model's IK, and each stage starts where the arm REALLY is.
    Positioning moves (centre, radius) give ONE milestone each and no continuous data; only the circle is recorded.
    Fills `run` (run.pl becomes the plan around the REACHED centre); returns when done, refused or stopped."""
    ex = run.exp
    # 1. centre: ONE move to MY IK of the desired centre. The pose the arm REALLY reaches becomes the circle centre.
    print('\n================ STEP 1: CENTRE = one move to MY IK of the desired centre (no retry, no correction) ================')
    ex.event('t_centre_positioning_start')
    if run.go('centre', 1, pl['centre'], pl['q_c'], 'CENTRE (reached pose = the circle centre)') is None:
        return
    ex.event('t_centre_reached')
    ex.milestone('Circle_Centre', run.cur_pose, run.cur_joints, a.real)
    run.centre = dict(run.log[-1], attempts=1, status='reached pose used as the circle centre')
    print('  -> circle centre = the REACHED pose %s (desired - reached: %.3f mm, %.4f deg; reported, not corrected)'
          % (g.f6(run.cur_pose), run.centre['pos_err'], run.centre['rot_err']))
    a2 = argparse.Namespace(**vars(a))
    a2.centre, a2.pose, a2.joints, a2.centre_given = list(run.cur_pose), list(run.cur_pose), list(run.cur_joints), True
    print('\nRe-plan around the REACHED centre:')
    pl2 = plan(model, a2)
    if pl2 is None:
        print('[STOP] the circle around the reached centre does not pass the checks. Not moved further.')
        return
    run.pl = pl2
    # 2. along the radius: centre -> start point (phi0). Positioning: a straight line of MY IK when the radius is along
    #    X, Y or Z, else one joint move. NO continuous data; only the reached pose is kept (Circle_Radius_Start).
    S = np.hstack([pl2['pts'][0], pl2['R0rpy']])
    u = (pl2['pts'][0] - pl2['C']) / a.radius
    k = int(np.argmax(np.abs(u)))
    print('\n================ STEP 2: along the radius, centre -> start point (phi0 = %g deg), positioning only ================' % a.phi0)
    ex.event('t_radius_positioning_start')
    if abs(abs(u[k]) - 1.0) < 1e-9:
        ok = d.move_line(a, run.cur_pose, run.cur_joints, 'xyz'[k], math.copysign(a.radius, u[k]), os.path.join(run.out_dir, 'radial_move'))
    else:
        print('phi0 = %g deg: the radius is not along X, Y or Z, so this is ONE joint move to MY IK of the start point.' % a.phi0)
        q, _ = walk(model, np.radians(run.cur_joints), radial_chain(pl2['C'], pl2['pts'][0], a.radius, pl2['R0rpy']))
        ok = q is not None and d.move(a, run.cur_pose, run.cur_joints, q, 'radial move to the start point')
    if not ok:
        print('[STOP] the move along the radius was refused or did not finish.')
        return
    run.read('start point', 1, S, pl2['Q'][0], 'START POINT (reached pose = where the circle starts)')
    ex.event('t_radius_start_reached')
    ex.milestone('Circle_Radius_Start', run.cur_pose, run.cur_joints, a.real)
    run.start = dict(run.log[-1], attempts=1, status='reached pose = where the circle starts and must end')
    # radius-start check BEFORE the circle, and the circle's radius
    pr, C = np.array(run.cur_pose[:3], float), pl2['C']
    e1, e2 = (np.array(v, float) for v in PLANES[a.plane])
    nrm = np.cross(e1, e2)
    dv = pr - C
    R_moved, off = math.hypot(dv @ e1, dv @ e2), float(dv @ nrm)
    print('\n---- RADIUS-START CHECK (before the circle) ----')
    print('  reached start - reached centre: in-plane radius %.3f mm (nominal R = %g, %+.3f), out of plane %+.3f mm, '
          'reached start - planned first point (nominal R) %.3f mm'
          % (R_moved, a.radius, R_moved - a.radius, off, np.linalg.norm(pr - pl2['pts'][0])))
    a3 = argparse.Namespace(**vars(a))
    if a.radius_source == 'reached':
        # the circle uses the radius the arm REALLY moved: centre = the reached centre moved into the plane of the reached
        # start (out-of-plane shift reported), R = the in-plane distance, phi0 = the direction of the reached start, and
        # the orientation of the reached start. Its first point is then exactly the reached start.
        a3.radius, a3.phi0 = R_moved, math.degrees(math.atan2(dv @ e2, dv @ e1))
        C3 = C + nrm * off
        a3.centre = [*C3, *run.cur_pose[3:]]
        print('  -> circle R = %.3f mm (the radius moved), phi0 = %.3f deg, centre %s (reached centre shifted %+.3f mm along '
              'the plane normal into the plane of the reached start), orientation of the reached start'
              % (a3.radius, a3.phi0, ' '.join('%.3f' % v for v in C3), off))
    else:
        C3 = C
        if np.linalg.norm(pr - pl2['pts'][0]) > PASS_MM:
            print('  [WARN] more than %g mm: the ramp at the start of the circle move closes it (model_move refuses > 1 deg '
                  'of joints). It is the radial positioning error, kept in the report.' % PASS_MM)
    a3.pose, a3.joints, a3.centre_given = list(run.cur_pose), list(run.cur_joints), True
    if a.radius_source == 'reached':
        print('\nRe-plan with the radius moved:')
        pl3 = plan(model, a3)
        if pl3 is None:
            print('[STOP] the circle with the radius moved does not pass the checks. Not moved further.')
            return
        run.pl = pl3
        print('  planned first circle point - reached start: %.4f mm' % np.linalg.norm(pl3['pts'][0] - pr))
    run.a_circle = a3
    # 3. ONE continuous circle about the reached centre, from the reached start point back to it (the experiment)
    print('\n================ STEP 3: CIRCLE about the REACHED centre, ONE continuous move, back to the reached start ================')
    run.circle_reading = run.circle(np.array(run.start['pose'], float), np.radians(run.start['q']))
    if run.circle_reading is not None:
        run.circle_end = run.log[-1]
        ex.milestone('Circle_End', run.cur_pose, run.cur_joints, a.real)
    ex.finish(os.path.join(run.circle_dir, 'dataset_raw'), 'circle',
              dict(centre_mm=list(map(float, C3)), radius_mm=float(a3.radius), radius_nominal_mm=float(a.radius),
                   radius_source='radius moved from the reached centre' if a.radius_source == 'reached' else 'nominal',
                   phi0_used=float(a3.phi0), centre_shift_out_of_plane_mm=off if a.radius_source == 'reached' else 0.0))


# =============================================================== 4. report
def fit_circle(P):
    """Least-squares plane (SVD) + circle in that plane (Kasa). P: N x 3 [mm]. Returns centre, radius, normal, residuals."""
    m = P.mean(0)
    _, _, Vt = np.linalg.svd(P - m)
    u, v, n = Vt[0], Vt[1], Vt[2]
    x, y = (P - m) @ u, (P - m) @ v
    A = np.column_stack([2 * x, 2 * y, np.ones(len(P))])
    sol = np.linalg.lstsq(A, x**2 + y**2, rcond=None)[0]
    c = m + sol[0] * u + sol[1] * v
    r = math.sqrt(sol[2] + sol[0]**2 + sol[1]**2)
    return c, r, n, (P - m) @ n


def stage_table(title, entries):
    print('\n---- %s ----' % title)
    print('  attempt   dx[mm]   dy[mm]   dz[mm]  |d|[mm]  rot[deg]  max|J real-sent|[deg]')
    for e in entries:
        print('  %-7d %+8.3f %+8.3f %+8.3f  %7.3f  %8.4f  %8.4f' % (e['attempt'], *e['dp'], e['pos_err'], e['rot_err'], e['joint_err']))


def path_fit(P, pl, a, label):
    """Circle fit through a path (N x 3 [mm]): prints and returns the numbers."""
    cax = int(np.argmax(np.abs(np.cross(pl['e1'], pl['e2']))))
    c, r, nrm, resid = fit_circle(P)
    tilt = math.degrees(math.acos(min(1.0, abs(nrm @ np.cross(pl['e1'], pl['e2'])))))
    dev = P[:, cax] - pl['C'][cax]
    ang = np.array([math.degrees(math.atan2((p - c) @ pl['e2'], (p - c) @ pl['e1'])) for p in P])
    rel = np.degrees(np.unwrap(np.radians(ang - ang[0])))
    return dict(c=c, r=r, tilt=tilt, flat_max=float(np.abs(dev).max()), flat_range=float(dev.max() - dev.min()),
                plane_fit=float(np.abs(resid).max()), turn=float(rel[-1]), rad_max=float(np.abs(np.linalg.norm(P - c, axis=1) - r).max()),
                cax=cax, label=label)


def analyse(run):
    a, model, pl = (getattr(run, 'a_circle', None) or run.a), run.model, run.pl
    print('\n================ STEP 4: compare (real - model) ================')
    if run.centre:
        stage_table('CENTRE: reached - desired (%s; the circle is planned about the reached pose)' % run.centre['status'], [e for e in run.log if e['stage'] == 'centre'])
    if run.start:
        stage_table('START POINT: reached - planned (end of the move along the radius)',
                    [e for e in run.log if e['stage'] == 'start point'])
    if run.circle_end:
        stage_table('END OF THE CIRCLE: reading vs the REACHED start point (after one continuous lap)', [e for e in run.log if e['stage'] == 'circle'])

    res = {}
    for name, st in (('centre', run.centre), ('start', run.start)):
        if st:
            res.update({'%s_err_mm' % name: st['pos_err'], '%s_rot_deg' % name: st['rot_err'],
                        '%s_attempts' % name: st['attempts'], '%s_status' % name: st['status']})
    rows = []
    for name, e in (('start', run.start), ('end', run.circle_end)):
        if e:
            rows.append([name, *e['target'][:3], *e['pose'], *e['joints'], e['pos_err'], e['rot_err'], e['joint_err']])
    if run.circle_end:
        res.update(end_err_mm=run.circle_end['pos_err'], end_rot_deg=run.circle_end['rot_err'])

    # ---- closure: a full lap must bring the tool back to where it started
    if run.circle_end and run.start:
        back = np.array(run.circle_end['pose'][:3]) - np.array(run.start['pose'][:3])
        rot_back = g.geodesic_deg(g.pose_T(run.start['pose'])[:3, :3], g.pose_T(run.circle_end['pose'])[:3, :3])
        jback = np.abs(np.array(run.circle_end['joints']) - np.array(run.start['joints']))
        print('\n---- CLOSURE: end of the circle vs the start point (both readings from the app) ----')
        print('  end - start: dx %+.3f dy %+.3f dz %+.3f mm, |d| %.3f mm, rot %.4f deg, largest joint %.4f deg'
              % (*back, np.linalg.norm(back), rot_back, jback.max()))
        print('  (a full lap returns to the same point: any |d| here is the repeatability of the return, or the arm did not finish the lap)')
        res.update(repeat_mm=float(np.linalg.norm(back)), repeat_deg=rot_back, repeat_joint_deg=float(jback.max()))

    # ---- the path: executed (controller joints through MY model) vs planned
    ex_path, pl_path = os.path.join(run.circle_dir, 'executed.csv'), os.path.join(run.circle_dir, 'planned.csv')
    fit_e = None
    E = np.genfromtxt(ex_path, delimiter=',', names=True) if os.path.exists(ex_path) else None
    if E is not None:
        on = E['on_circle'] > 0.5
        P = np.column_stack([E['x_mm'], E['y_mm'], E['z_mm']])[on]
        if len(P) < 10:
            print('\n[WARN] only %d executed samples flagged on the circle: no circle fit (see the dataset for the full path).' % len(P))
            E = None
    if E is not None:
        fit_e = path_fit(P, pl, a, 'executed')
        fit_p = None
        if os.path.exists(pl_path):
            Pp = np.genfromtxt(pl_path, delimiter=',', names=True)
            fit_p = path_fit(np.column_stack([Pp['x_mm'], Pp['y_mm'], Pp['z_mm']]), pl, a, 'planned')
        print('\n---- circle fit through the EXECUTED path (%d samples, controller joints through MY model) ----' % on.sum())
        print('                 commanded     planned    executed   executed-commanded')
        print('  radius [mm]   %10.3f  %10s  %10.3f   %+10.3f  (%+.3f %%)'
              % (a.radius, '%.3f' % fit_p['r'] if fit_p else '-', fit_e['r'], fit_e['r'] - a.radius, 100 * (fit_e['r'] - a.radius) / a.radius))
        for j, n_ in enumerate('xyz'):
            print('  centre %s      %10.3f  %10s  %10.3f   %+10.3f' % (n_, pl['C'][j], '%.3f' % fit_p['c'][j] if fit_p else '-', fit_e['c'][j], fit_e['c'][j] - pl['C'][j]))
        print('  fitted plane tilt vs the commanded plane: %.4f deg' % fit_e['tilt'])
        print('  largest radial deviation of the executed points from the fitted circle: %.3f mm' % fit_e['rad_max'])
        print('\n---- flatness: constant coordinate %s ----' % 'xyz'[fit_e['cax']])
        print('  max |%s - centre %s| %.3f mm, range %.3f mm; distance from the best-fit plane: max %.3f mm'
              % ('xyz'[fit_e['cax']], 'xyz'[fit_e['cax']], fit_e['flat_max'], fit_e['flat_range'], fit_e['plane_fit']))
        want = 360.0 * a.direction
        same_dir = bool(np.sign(fit_e['turn']) == np.sign(want))
        print('\n---- direction and angle turned about the fitted centre ----')
        print('  commanded %+.1f deg, executed %+.2f deg  -> %s' % (want, fit_e['turn'], 'as commanded (%s)' % ('CCW' if a.direction > 0 else 'CW') if same_dir else 'REVERSED'))
        print('\n---- orientation: largest change along the circle: %.4f deg (should be about 0) ----' % (E['ori_mdeg'][on].max() / 1000.0))
        print('  worst on the circle (model, controller joints): radial %.3f um | out of plane %.3f um'
              % (np.abs(E['radial_um'][on]).max(), np.abs(E['plane_um'][on]).max()))
        res.update(radius=fit_e['r'], r_err=fit_e['r'] - a.radius, r_pct=100 * (fit_e['r'] - a.radius) / a.radius,
                   cx=fit_e['c'][0] - pl['C'][0], cy=fit_e['c'][1] - pl['C'][1], cz=fit_e['c'][2] - pl['C'][2], tilt=fit_e['tilt'],
                   flat_max=fit_e['flat_max'], flat_range=fit_e['flat_range'], turn_deg=fit_e['turn'], direction_ok=same_dir,
                   rot=E['ori_mdeg'][on].max() / 1000.0, radial_max_um=float(np.abs(E['radial_um'][on]).max()),
                   plane_max_um=float(np.abs(E['plane_um'][on]).max()))
    else:
        print('\nNo executed path: the circle was not run, so no circle fit.')

    # ---- result
    why = []
    if not run.circle_end:
        why.append('the circle was not run')
    else:
        if run.circle_rc:
            why.append('model_move.py did not finish the circle (exit code %d)' % run.circle_rc)
        if 'r_err' in res and abs(res['r_err']) > a.pass_mm:
            why.append('radius error %+.3f mm > %g' % (res['r_err'], a.pass_mm))
        if 'direction_ok' in res and not res['direction_ok']:
            why.append('direction REVERSED')
        if 'repeat_mm' in res and res['repeat_mm'] > a.close_tol:
            why.append('closure %.3f mm > %g' % (res['repeat_mm'], a.close_tol))
    res['result'] = 'PASS' if not why else 'FAIL'
    print('\n================ RESULT: %s ================' % res['result'])
    if 'radius' in res:
        print('radius %.3f mm vs commanded %g (error %+.3f mm, pass limit %g mm)' % (res['radius'], a.radius, res['r_err'], a.pass_mm))
    for name, st in (('centre', run.centre), ('start point', run.start)):
        if st:
            print('%-12s reached vs %s: %.3f mm, %.4f deg (%s)' % (name, 'desired' if name == 'centre' else 'planned', st['pos_err'], st['rot_err'], st['status']))
    if 'repeat_mm' in res:
        print('%-12s closure     : %.3f mm, %.4f deg (end of the lap vs the start point, pass limit %g mm)' % ('circle', res['repeat_mm'], res['repeat_deg'], a.close_tol))
    for w in why:
        print('  FAIL: %s' % w)
    print('How to read it:')
    print('  radius wrong                 -> link lengths in the DH table or the TCP are off (or the arm did not follow the path)')
    print('  radius right, centre shifted -> a constant offset (base or TCP position), not a scale error')
    print('  flatness or tilt large       -> a joint zero or an axis direction differs')
    print('  closure |d| large            -> the arm does not return to the same point (repeatability / backlash), or it stopped short')
    print('  executed path is the controller joints through MY model: it says the arm followed the plan, not that MY model is right')
    return rows, res


def write_csvs(out_dir, run, rows, res):
    a = run.a
    f6 = lambda v: ['%.6f' % x for x in v]
    with open(os.path.join(out_dir, 'attempts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['move', 'stage', 'attempt', 'target_x', 'target_y', 'target_z', 'target_rx', 'target_ry', 'target_rz'] +
                   ['sent_J%d' % i for i in range(1, 7)] + ['real_x', 'real_y', 'real_z', 'real_rx', 'real_ry', 'real_rz'] +
                   ['real_J%d' % i for i in range(1, 7)] + ['dx_mm', 'dy_mm', 'dz_mm', 'pos_err_mm', 'rot_err_deg', 'max_joint_err_deg'])
        for i, e in enumerate(run.log):
            w.writerow([i + 1, e['stage'], e['attempt']] + f6(e['target']) + f6(e['q']) + f6(e['pose']) + f6(e['joints']) +
                       f6(e['dp']) + f6([e['pos_err'], e['rot_err'], e['joint_err']]))
    with open(os.path.join(out_dir, 'points.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point', 'target_x', 'target_y', 'target_z', 'real_x', 'real_y', 'real_z', 'real_rx', 'real_ry', 'real_rz'] +
                   ['real_J%d' % i for i in range(1, 7)] + ['pos_err_mm', 'rot_err_deg', 'max_joint_err_deg'])
        for r in rows:
            w.writerow([r[0]] + f6(r[1:]))
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['plane', 'R_mm', 'dir', 'phi0', 'profile', 'vmax', 'amax', 'tend', 'centre_tol_mm', 'start_tol_mm', 'tol_deg', 'max_attempts'] + list(res))
        w.writerow([a.plane, a.radius, 'CCW' if a.direction > 0 else 'CW', a.phi0, a.profile, a.vmax, a.amax, a.tend, a.centre_tol, a.start_tol, a.tol_deg,
                    a.max_attempts] + [('%.6f' % v) if isinstance(v, float) else v for v in res.values()])


# =============================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='ACTUAL pose x y z rx ry rz from the app, now')
    ap.add_argument('--joints', type=float, nargs=6, metavar='DEG', help='ACTUAL J1..J6 from the app, now')
    ap.add_argument('--centre', type=float, nargs=6, metavar='V', help='desired circle centre pose (default = --pose)')
    ap.add_argument('--plane', default='XY', choices=list(PLANES), type=str.upper)
    ap.add_argument('--all-planes', action='store_true', help='run XY, then XZ, then YZ (same centre; stops at the first one that does not finish)')
    ap.add_argument('--radius', type=float, default=100.0, help='R [mm]; 50-100 for the first real run')
    ap.add_argument('--dir', default='ccw', choices=['ccw', 'cw'], type=str.lower)
    ap.add_argument('--phi0', type=float, default=0.0, help='start angle [deg]')
    ap.add_argument('--step', type=float, default=PLAN_STEP_DEG,
                    help='spacing of the points in the PLAN table only [deg] (default 90); the arm runs the whole circle in one motion')
    ap.add_argument('--profile', default='trapezoid', choices=['trapezoid', 'quintic'], help='speed profile round the circle')
    ap.add_argument('--vmax', type=float, default=VMAX_MMS, help='trapezoid cruise speed [mm/s] (real arm capped at 100)')
    ap.add_argument('--amax', type=float, default=AMAX_MMS2, help='trapezoid acceleration [mm/s^2]')
    ap.add_argument('--tend', type=float, default=T_END_S, help='quintic duration of the lap [s]')
    ap.add_argument('--close-tol', type=float, default=CLOSE_TOL_MM, help='PASS needs |end reading - start reading| within this [mm]')
    ap.add_argument('--centre-tol', type=float, default=CENTRE_TOL_MM, help='not used since case 2 (the reached centre is used as it is); kept for old commands')
    ap.add_argument('--start-tol', type=float, default=START_TOL_MM, help='not used since case 2; kept for old commands')
    ap.add_argument('--tol-deg', type=float, default=TOL_DEG, help='orientation tolerance for both [deg]')
    ap.add_argument('--max-attempts', type=int, default=MAX_ATTEMPTS, help='not used since case 2 (one move per stage); kept for old commands')
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--status-ip', metavar='IP', help='trace from the controller status stream too (READ-ONLY TCP port '
                    '10000, nothing is sent): records from the very start of the move. Real arm: 192.168.0.50')
    ap.add_argument('--status-port', type=int, default=10000, help='--status-ip port (default %(default)s)')
    ap.add_argument('--check-only', action='store_true', help='plan and check, nothing moves')
    ap.add_argument('--radius-source', default='reached', choices=['reached', 'nominal'],
                    help='circle radius: reached (default) = the radius the arm really moved from the reached centre to the '
                         'reached start, so the circle starts exactly there; nominal = --radius about the reached centre')
    ap.add_argument('--pass-mm', type=float, default=PASS_MM, help='PASS if |radius error| <= this [mm]')
    a = ap.parse_args()
    if a.real and (a.pose is None or a.joints is None):
        ap.error('--real needs --pose and --joints from the controller app')
    if a.radius <= 0 or not 0 < a.step <= 360 or a.max_attempts < 1:
        ap.error('radius must be > 0, step between 0 and 360 deg, max-attempts >= 1')
    a.pose = a.pose if a.pose is not None else g.EXAMPLE_POSE
    a.joints = a.joints if a.joints is not None else g.EXAMPLE_JOINTS
    a.centre_given = a.centre is not None
    a.centre = a.centre if a.centre is not None else a.pose
    a.direction = 1 if a.dir == 'ccw' else -1
    a.close = True                                   # the plan table always ends back at phi0 (360 deg)
    planes = list(PLANES) if a.all_planes else [a.plane]
    for i, plane in enumerate(planes):
        a.plane = plane
        if len(planes) > 1:
            print('\n######################## PLANE %s (%d of %d) ########################' % (plane, i + 1, len(planes)))
        run, stopped = run_plane(a)
        if stopped:
            if i + 1 < len(planes):
                print('Stopped: the remaining plane(s) %s are not run.' % ', '.join(planes[i + 1:]))
            break
        if a.check_only:
            continue
        if run is None or getattr(run, 'circle_reading', None) is None:
            if i + 1 < len(planes):
                print('The %s circle did not complete: the remaining plane(s) %s are not run.' % (plane, ', '.join(planes[i + 1:])))
            break
        a.pose, a.joints = list(run.cur_pose), list(run.cur_joints)   # the next plane starts where this one ended


def run_plane(a):
    """One plane: plan, centre, start point, ONE circle, report. Returns (run, stopped_by_operator)."""
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')
    out_dir = os.path.join(HERE, 'circle_check_results', '%s_%s_R%g_%s' % (
        datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S'), a.plane, a.radius, mode))
    os.makedirs(out_dir, exist_ok=True)
    rep = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0, sys.stdout = sys.stdout, g.Tee(sys.stdout, rep)
    run, stopped = None, False
    try:
        print('================ IK CIRCLE CHECK (%s) ================' % mode.upper())
        model = g.DhModel(os.path.join(HERE, g.M_FILE))
        model.describe()
        pl = plan(model, a)
        if pl is not None and not a.check_only:
            run = Run(a, model, pl, out_dir)
            try:
                execute(a, model, pl, run)
            except KeyboardInterrupt:
                stopped = True
                print('\nStopped by the operator. Reporting what was measured so far.')
        if run is not None and run.log:
            rows, res = analyse(run)
            write_csvs(out_dir, run, rows, res)
    finally:
        print('\nSaved: %s' % out_dir)
        sys.stdout = out0
        rep.close()
    return run, stopped


if __name__ == '__main__':
    main()