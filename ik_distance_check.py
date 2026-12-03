#!/usr/bin/env python3
"""ik_distance_check.py — does the robot really move the distance MY model commands?

Flow (CASE 2: the move starts where the arm REALLY is)
  1. Start pose: the pose and J1..J6 from the controller app. MY model's IK gives q_start.
  2. Move to start: the robot goes to q_start, you read the app = the REACHED start. It lands a little away from the
     typed pose (MY model vs the controller's); that IK positioning error is reported and NOT carried into the move.
  3. The move: start target = the reached start, end target = reached start + the offset (x+100: x + 100 mm,
     y z and the orientation held). Only MY model's IK goes to the arm:
       --axis/--all-axes : model_move.py --move, a straight line from the reached pose (IK of every 24 ms point),
                           traced at 125 Hz from the start of the move
       --ends            : one joint move to MY IK of the end target (only the two end points are measured)
     then you read the app again = the real end.
  4. Compare the moved distance three ways:
       commanded = end target - start target (= exactly the offset)
       model     = FK(q_end) - FK(q_start)
       real      = app end - app start
     plus the distance error (mm, %, per axis), the end offset (real - target), the orientation change and the joint
     travel (real vs IK). The start offset is 0 by definition.
  5. Repeat: the robot returns to q_start for each new end pose (--all-axes: X, then Y, then Z, each from a fresh
     reached start) and a summary table builds up. Ctrl+C (or Enter at a prompt) finishes.

Moves go through model_move.py (--goto / --move), with all its checks, the RViz ghost and the 3 s Ctrl-C window.

Run
  RViz mock arm first (demo.launch.py running). The "app" values are read from the mock arm:
    python3 ik_distance_check.py --pose X Y Z RX RY RZ --joints J1 .. J6 --ends x+100 x+200 x+250
  Real arm (moveit_server running, the arm jogged to the start pose). You type the app values:
    python3 ik_distance_check.py --pose X Y Z RX RY RZ --joints J1 .. J6 --real
  IK and warnings only, nothing moves:
    python3 ik_distance_check.py --pose ... --joints ... --ends x+100 --check-only
  STRAIGHT moves (model_move.py --move: one trajectory = ramp, hold, a straight line computed by MY model) with
  the real joint feedback traced at 125 Hz (every 8 ms) for the whole move:
    python3 ik_distance_check.py --pose ... --joints ... --axis x --dist 100 200 250 [--real]
    python3 ik_distance_check.py --pose ... --joints ... --all-axes --dist 100 [--real]
  (--ends moves stay joint moves, as before.)
  Real arm, recorded from the very start of the move: add --status-ip 192.168.0.50 (READ-ONLY controller status
  stream, port 10000; /joint_states is silent while moveit_server streams the trajectory). jaka_status_reader.py

Outputs: distance_check_results/<time>_<rviz|real|check>/  report.txt, summary.csv,
  trace_<axis>_<time>.csv per straight move (t_s, J1..J6 actual + commanded, MY FK pose, planned pose,
  errors, tool speed, src_gap_ms, measured = 1 real feedback / 0 blank) + trace_<axis>_<time>_raw.csv (every raw
  sample, not resampled), move_<n>_<axis><dist>/ = model_move.py's own report.txt, planned.csv, executed.csv

The controller computes its pose from its own encoders and model, so this compares MY model's distances
with the controller's. For the physical distance, also measure the tool tip (tape, dial gauge, laser).
"""
import argparse
import csv
import datetime
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VMAX_MMS, AMAX_MMS2 = 50.0, 100.0      # = axis_move.py defaults used by model_move.py --move (trapezoid)
sys.path.insert(0, HERE)
import ik_goto_check as g
import experiment_record as er

WARN_JOINT_DEG = 120.0                   # IK start -> end: warn if a joint changes by more than this
REACHED_WARN_DEG = 0.5                   # app joints vs the joints sent: warn (arm stopped short, or a typing slip)


def parse_end(text, start):
    """'x+100', 'Y -50' (added to the start target) or six numbers -> end pose. None = could not read it."""
    t = text.strip().replace(',', ' ')
    m = re.fullmatch(r'([xyzXYZ])\s*([+-]?)\s*([0-9.]+)', t)
    try:
        if m:
            end = start.copy()
            end['xyz'.index(m.group(1).lower())] += float(m.group(2) + m.group(3))
            return end
        v = [float(x) for x in t.split()]
    except ValueError:
        return None
    return np.array(v) if len(v) == 6 else None


def ask_six(text):
    """Six numbers from the keyboard. Enter or end of input = finish."""
    while True:
        try:
            line = input(text).strip()
        except EOFError:
            line = ''
        if not line:
            raise KeyboardInterrupt
        try:
            v = [float(x) for x in line.replace(',', ' ').split()]
        except ValueError:
            v = []
        if len(v) == 6:
            print('typed: %s' % g.f6(v))
            return np.array(v)
        print('Expected 6 numbers, try again.')


def solve_end(model, pose_end, q_seed):
    q = g.ik_solve(model, g.pose_T(pose_end), q_seed)
    return None if q is None else g.nearest_in_limits(model, q, q_seed)


def move(a, cur_pose, cur_joints, q_goal, what):
    """model_move.py --goto from the last known pose and joints. False = no motion or it stopped short."""
    goal = np.degrees(q_goal)
    big = np.abs(goal - cur_joints).max()
    print('\n---- %s: joint move, largest joint %.3f deg ----' % (what, big))
    if big < g.NOMOVE_DEG and a.real:
        print('Already there, nothing to move.')
        return True
    cmd = [sys.executable, os.path.join(HERE, 'model_move.py'), '--joints', *['%.6f' % v for v in cur_joints],
           '--pose', *['%.4f' % v for v in cur_pose], '--goto', *['%.6f' % v for v in goal]] + (['--real'] if a.real else [])
    rc = run_child(cmd)
    if big < g.NOMOVE_DEG:                                                    # mock arm: model_move only placed it
        return True
    if rc:
        print('model_move.py exit code %d: the move was refused or did not finish.' % rc)
    return rc == 0


def run_child(cmd):
    """model_move.py as a child process. Its own "type the pose" prompt is skipped; the same Ctrl-C cancels it."""
    sys.stdout.flush()
    p, cancelled = subprocess.Popen(cmd, stdin=subprocess.DEVNULL), False
    while True:
        try:
            rc = p.wait()
            break
        except KeyboardInterrupt:
            cancelled = True
            print('\n(Ctrl-C: waiting for model_move to stop the arm)', flush=True)
    if cancelled:
        raise KeyboardInterrupt
    return rc


def move_line(a, cur_pose, cur_joints, axis, dist, out_dir, trace=None):
    """Straight move along one axis from the pose the arm is at (model_move.py --move): ONE trajectory = ramp to q0, hold,
    the line. All of axis_move.py's checks and its watchdog apply; the real joint feedback is traced at 125 Hz."""
    print('\n---- Straight move: %s %+g mm (model_move.py --move, one trajectory: ramp, hold, line) ----' % (axis.upper(), dist))
    cmd = [sys.executable, os.path.join(HERE, 'model_move.py'), '--joints', *['%.6f' % v for v in cur_joints],
           '--pose', *['%.4f' % v for v in cur_pose], '--move', axis.upper(), '%+g' % dist,
           '--out-dir', out_dir, '--start-from', 'joints'] + (['--trace', trace] if trace else []) + (['--real'] if a.real else [])
    if trace and getattr(a, 'status_ip', None):        # read-only controller stream for the trace (see jaka_status_reader.py)
        cmd += ['--status-ip', a.status_ip, '--status-port', str(a.status_port)]
    rc = run_child(cmd)
    if rc:
        print('model_move.py exit code %d: the straight move was refused or did not finish.' % rc)
    if trace:
        trace_summary(trace)
    return rc == 0


def trace_summary(path):
    """Short summary of a trace CSV for this report (the full stats are in model_move's own report). Blank rows
    (measured = 0: no real feedback there) are counted, never used."""
    if not os.path.exists(path):
        print('trace: none written (the move did not start)')
        return
    with open(path) as f:
        r = list(csv.DictReader(f))
    col = lambda k: np.array([float(x[k]) if x[k] != '' else np.nan for x in r])
    m = col('measured') > 0 if 'measured' in r[0] else np.ones(len(r), bool)
    t = col('t_s')
    mx = lambda k: np.nanmax(col(k)[m]) if m.any() else float('nan')
    print('trace: %s | %d rows over %.2f s (%.0f Hz) | measured %d, blank %d | worst pos err %.3f mm, ori %.4f deg | '
          'peak tool %.1f mm/s | feedback gap max %.1f ms'
          % (os.path.basename(path), len(r), t[-1], 1.0 / np.median(np.diff(t)), int(m.sum()), int((~m).sum()),
             mx('pos_err_mm'), mx('ori_err_deg'), mx('tool_speed_mms'), np.nanmax(col('src_gap_ms'))))
    if (~m).any():
        print('[WARN] trace: %d rows have no real feedback (blank); see the NO FEEDBACK lines above.' % int((~m).sum()))


def read_arm(a, label, q_sent):
    """The app values on the real arm; on the mock arm /joint_states + the URDF tool tip."""
    if a.real:
        print('\nThe robot has stopped at the %s. Read the controller app (Enter or Ctrl+C = finish).' % label)
        pose, joints = ask_six('  pose   x y z rx ry rz : '), ask_six('  joints J1..J6        : ')
    else:
        pose, joints = g.read_mock_after()
        print('\n%s (SIMULATION, read from the mock arm): pose %s | joints %s' % (label, g.f6(pose), g.f6(joints)))
    off = np.abs(joints - np.degrees(q_sent)).max()
    if off > REACHED_WARN_DEG:
        print('[WARN] the joints differ from the joints sent by %.3f deg: the arm stopped short, or a value was mistyped.' % off)
    return pose, joints


def compare(model, s_t, e_t, q_s, q_e, s_r, e_r, j_s, j_e):
    """Prints the comparison, returns the summary row."""
    p_st, p_et, p_sr, p_er = s_t[:3], e_t[:3], s_r[:3], e_r[:3]
    Fs, Fe = model.fk(q_s)[0], model.fk(q_e)[0]
    cmd, mod, real = p_et - p_st, Fe[:3, 3] - Fs[:3, 3], p_er - p_sr
    dc, dm, dr = np.linalg.norm(cmd), np.linalg.norm(mod), np.linalg.norm(real)

    print('\n================ MOVED DISTANCE ================')
    print('            %12s %12s %12s %12s' % ('commanded', 'model', 'real', 'real-cmd'))
    for i, n in enumerate('xyz'):
        print('  d%s [mm]   %12.3f %12.3f %12.3f %+12.3f' % (n, cmd[i], mod[i], real[i], real[i] - cmd[i]))
    print('  length    %12.3f %12.3f %12.3f %+12.3f' % (dc, dm, dr, dr - dc))
    err, pct = dr - dc, 100.0 * (dr - dc) / dc
    print('Distance error (real - commanded): %+.3f mm = %+.3f %%' % (err, pct))

    print('\n---- pose offsets (real - target; start target = the reached start, so start = 0 by definition) ----')
    res = {}
    for name, t, r in (('start', s_t, s_r), ('end', e_t, e_r)):
        d = r[:3] - t[:3]
        ang = g.geodesic_deg(g.pose_T(t)[:3, :3], g.pose_T(r)[:3, :3])
        res[name] = np.linalg.norm(d)
        print('  %-5s dx %+.3f  dy %+.3f  dz %+.3f  |d| %.3f mm   rotation %.4f deg' % (name, *d, res[name], ang))

    Rs, Re = g.pose_T(s_r)[:3, :3], g.pose_T(e_r)[:3, :3]
    rot_r, rot_c, rot_m = (g.geodesic_deg(Rs, Re), g.geodesic_deg(g.pose_T(s_t)[:3, :3], g.pose_T(e_t)[:3, :3]),
                           g.geodesic_deg(Fs[:3, :3], Fe[:3, :3]))
    print('\n---- orientation change, end vs start (about 0 for a pure axis move) ----')
    print('  commanded %.4f deg | model %.4f deg | real %.4f deg | real rx ry rz change %s deg'
          % (rot_c, rot_m, rot_r, g.f6(g.wrap180(e_r[3:] - s_r[3:]), '%+.4f')))

    print('\n---- joint travel [deg] ----')
    print('  joint        IK       real    real-IK')
    ik, rj = np.degrees(q_e - q_s), j_e - j_s
    for i in range(6):
        print('  J%d    %9.3f  %9.3f  %+9.4f' % (i + 1, ik[i], rj[i], rj[i] - ik[i]))
    return dict(cmd=dc, model=dm, real=dr, err=err, pct=pct, ex=real[0] - cmd[0], ey=real[1] - cmd[1], ez=real[2] - cmd[2],
                off_s=res['start'], off_e=res['end'], rot=rot_r, joint=np.abs(rj - ik).max())


def show_summary(rows):
    print('\n================ SUMMARY ================')
    print('  # commanded[mm]  model[mm]   real[mm] error[mm] error[%]  start off  end off  rot[deg]')
    for k, r in enumerate(rows):
        print(' %2d %12.3f %10.3f %10.3f %+9.3f %+8.3f %10.3f %8.3f %9.4f'
              % (k + 1, r['cmd'], r['model'], r['real'], r['err'], r['pct'], r['off_s'], r['off_e'], r['rot']))


def write_summary(path, rows):
    keys = ['cmd', 'model', 'real', 'err', 'pct', 'ex', 'ey', 'ez', 'off_s', 'off_e', 'rot', 'joint']
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['trial', 'commanded_mm', 'model_mm', 'real_mm', 'error_mm', 'error_pct', 'error_x_mm', 'error_y_mm', 'error_z_mm',
                    'start_offset_mm', 'end_offset_mm', 'rotation_change_deg', 'max_joint_travel_error_deg',
                    'ik_start_positioning_err_mm', 'trace_csv'])
        for k, r in enumerate(rows):
            w.writerow([k + 1] + ['%.6f' % r[n] for n in keys] + ['%.6f' % r.get('ik_start', float('nan')), r.get('trace', '')])


def run(a, out_dir, rows):
    model = g.DhModel(os.path.join(HERE, g.M_FILE))
    model.describe()
    s_t, q_ctrl = np.array(a.pose), np.radians(a.joints)
    print('\n================ START POSE ================')
    print('target pose (app) : %s\napp joints [deg]  : %s' % (g.f6(s_t), g.f6(a.joints)))
    sols = g.ik_all(model, g.pose_T(s_t), q_ctrl)
    if not sols:
        sys.exit('IK found no solution inside the limits for the start pose.')
    q_s = sols[0]
    print('q_start [deg]     : %s  (closest of %d IK solutions, sigma_min %.4f)'
          % (g.f6(np.degrees(q_s), '%.4f'), len(sols), g.sigma_min(model, q_s)))
    print('q_start - app     : %s' % g.f6(np.degrees(q_s - q_ctrl), '%+.4f'))
    if g.sigma_min(model, q_s) < g.SIGMA_FAIL:
        sys.exit('The start pose is at a singularity, model_move.py would refuse it. Pick another pose.')

    cur_pose, cur_joints, ends, n = s_t.copy(), np.array(a.joints, float), list(a.ends or []), 0
    while True:
        print('\n' + '=' * 70)
        if a.ends is not None:
            if not ends:
                return
            text = ends.pop(0)
            print('End pose: %s' % text)
        else:
            try:
                text = input('End pose (x+100, or x y z rx ry rz; Enter or Ctrl+C = finish): ')
            except EOFError:
                text = ''
            if not text.strip():
                return
        e_t = parse_end(text, s_t)
        if e_t is None:
            print('Could not read that. Examples: x+100   z-50   -163 443.5 799.7 -166.3 83.3 -69.4')
            continue
        if np.linalg.norm(e_t[:3] - s_t[:3]) < 1e-6:
            print('The end position equals the start position, there is no distance to measure.')
            continue
        q_e = solve_end(model, e_t, q_s)
        if q_e is None:
            print('IK found no solution inside the limits for this end pose (seeded from q_start).')
            continue
        Fe = model.fk(q_e)[0]
        travel = np.degrees(q_e - q_s)
        print('target end pose   : %s' % g.f6(e_t))
        print('q_end [deg]       : %s  (sigma_min %.4f)' % (g.f6(np.degrees(q_e), '%.4f'), g.sigma_min(model, q_e)))
        print('q_end - q_start   : %s' % g.f6(travel, '%+.3f'))
        print('Check: MY FK(q_end) vs target = %.2e mm' % np.linalg.norm(e_t[:3] - Fe[:3, 3]))
        if np.abs(travel).max() > WARN_JOINT_DEG:
            print('[WARN] J%d changes by %.1f deg (more than %g): this is a large swing, watch it in the RViz ghost.'
                  % (np.abs(travel).argmax() + 1, np.abs(travel).max(), WARN_JOINT_DEG))
        if a.check_only:
            print('(preview from the typed pose. On a run the line starts at the pose the arm REALLY reaches (case 2), '
                  'which is within a few tenths of a mm of this one.)')
            continue

        n += 1
        print('\n================ TRIAL %d ================' % n)
        line = re.fullmatch(r'([xyz])([+-][0-9.]+)', text.strip().lower()) if a.lines else None
        exp = None
        if line:                                       # one experiment = one straight move: milestones + its motion data
            ax = line.group(1).upper()
            exp = er.Experiment(os.path.join(out_dir, 'axis_%s_trial%d' % (ax, n)), 'axis_%s' % ax, 'axis', ax, a.real,
                                dict(dist_mm=float(line.group(2)), vmax=VMAX_MMS, amax=AMAX_MMS2, dir='', typed_start=list(s_t),
                                     typed_start_joints=list(a.joints), source_run=os.path.relpath(out_dir, HERE)))
            exp.event('t_positioning_start')
        if not move(a, cur_pose, cur_joints, q_s, 'Move to start'):
            return
        s_r, j_s = read_arm(a, 'start', q_s)
        cur_pose, cur_joints = s_r, j_s
        if exp:                                        # MILESTONE only: the positioning move itself is not recorded
            exp.event('t_axis_start_reached')
            exp.milestone('Axis_Start', s_r, j_s, a.real)
        # CASE 2: the move starts where the arm REALLY is (the reading just taken), the end = that reading + the offset.
        # Everything sent from here is MY model's IK of poses on that line; nothing is corrected on the way.
        ik_off = np.linalg.norm(s_r[:3] - s_t[:3])
        print('\n---- CASE 2: start = the REACHED pose, end = reached + offset ----')
        print('  IK move to the typed pose landed %.3f mm away (dx %+.3f dy %+.3f dz %+.3f): that is the error of the IK '
              'positioning, it is NOT carried into the line.' % (ik_off, *(s_r[:3] - s_t[:3])))
        e2 = parse_end(text, s_r) if re.fullmatch(r'\s*[xyzXYZ]\s*[+-]?\s*[0-9.]+\s*', text) else e_t
        q_s2 = solve_end(model, s_r, np.radians(j_s))          # = model_move's q0: MY IK of the reached pose
        q_e2 = solve_end(model, e2, q_s2) if q_s2 is not None else None
        if q_s2 is None or q_e2 is None:
            print('IK found no solution for the reached start or for its end pose. Stopping.')
            return
        print('  start target (reached): %s\n  end target            : %s' % (g.f6(s_r), g.f6(e2)))
        print('  MY IK(reached) - reached joints: %s deg (the ramp before the line)' % g.f6(np.degrees(q_s2) - j_s, '%+.4f'))
        trace = ''
        if line:                                       # the EXPERIMENTAL motion: straight move, continuous data recorded
            stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
            trace = os.path.join(out_dir, 'trace_%s_%s.csv' % (line.group(1), stamp))
            move_dir = os.path.join(out_dir, 'move_%d_%s%s' % (n, line.group(1), line.group(2)))
            ok = move_line(a, cur_pose, cur_joints, line.group(1), float(line.group(2)), move_dir, trace)
        else:                                          # --ends without --axis: one joint move to MY IK of the end
            ok = move(a, cur_pose, cur_joints, q_e2, 'Move to end')
        if not ok:
            return
        e_r, j_e = read_arm(a, 'end', q_e2)
        cur_pose, cur_joints = e_r, j_e
        if exp:
            exp.milestone('Axis_End', e_r, j_e, a.real)
            exp.finish(os.path.join(move_dir, 'dataset_raw'), 'axis')
        rows.append(compare(model, s_r, e2, q_s2, q_e2, s_r, e_r, j_s, j_e))
        rows[-1]['ik_start'] = ik_off
        rows[-1]['trace'] = os.path.basename(trace) if trace and os.path.exists(trace) else ''
        write_summary(os.path.join(out_dir, 'summary.csv'), rows)
        show_summary(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='start pose x y z rx ry rz from the app')
    ap.add_argument('--joints', type=float, nargs=6, metavar='DEG', help='J1..J6 from the app at the start pose')
    ap.add_argument('--ends', nargs='+', metavar='END', help='end poses like x+100 y-50; without it you are asked each time')
    ap.add_argument('--axis', choices=['x', 'y', 'z'], type=str.lower, help='straight move along this axis (with --dist)')
    ap.add_argument('--dist', type=float, nargs='+', metavar='MM', help='straight-move distance(s) [mm], e.g. 100 or 100 200 250')
    ap.add_argument('--all-axes', action='store_true', help='straight moves along X, then Y, then Z (with --dist)')
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--status-ip', metavar='IP', help='trace from the controller status stream too (READ-ONLY TCP port '
                    '10000, nothing is sent): records from the very start of the move. Real arm: 192.168.0.50')
    ap.add_argument('--status-port', type=int, default=10000, help='--status-ip port (default %(default)s)')
    ap.add_argument('--check-only', action='store_true', help='IK and warnings only, nothing moves')
    a = ap.parse_args()
    if a.real and (a.pose is None or a.joints is None):
        ap.error('--real needs --pose and --joints from the controller app')
    if (a.axis or a.all_axes) and not a.dist:
        ap.error('--axis / --all-axes need --dist')
    if a.axis and a.all_axes:
        ap.error('give --axis or --all-axes, not both')
    if a.dist and not (a.axis or a.all_axes):
        ap.error('--dist needs --axis or --all-axes')
    if a.ends and (a.axis or a.all_axes):
        ap.error('give --ends (joint moves) or --axis / --all-axes (straight moves), not both')
    a.lines = [(ax, d) for ax in ('xyz' if a.all_axes else (a.axis or '')) for d in (a.dist or [])]
    if a.lines:
        a.ends = ['%s%+g' % (ax, d) for ax, d in a.lines]
    a.pose = a.pose if a.pose is not None else g.EXAMPLE_POSE
    a.joints = a.joints if a.joints is not None else g.EXAMPLE_JOINTS
    mode = 'check' if a.check_only else ('real' if a.real else 'rviz')
    out_dir = os.path.join(HERE, 'distance_check_results', datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S') + '_' + mode)
    os.makedirs(out_dir, exist_ok=True)
    rep = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0, sys.stdout = sys.stdout, g.Tee(sys.stdout, rep)
    rows = []
    try:
        print('================ IK DISTANCE CHECK (%s) ================' % mode.upper())
        run(a, out_dir, rows)
    except KeyboardInterrupt:
        print('\nFinished by the operator.')
        if rows:
            show_summary(rows)
    finally:
        print('\nSaved: %s' % out_dir)
        sys.stdout = out0
        rep.close()


if __name__ == '__main__':
    main()
