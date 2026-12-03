#!/usr/bin/env python3
"""ik_goto_check.py — test MY model's IK on the robot: pose -> IK -> move -> read the app -> compare.

Step by step
  1. Read the controller app: a pose (x y z rx ry rz) and J1..J6 for that SAME pose.
  2. IK in MY model (DH table + tcp read from the .m file, default Jaka_zu5_fk_validate6.m). All IK
     solutions are searched, the one closest to the controller joints is chosen. MY FK on the IK joints
     is checked against the target pose: that error must be ~0 (it proves the IK solved).
  3. The IK joints go to the robot through model_move.py --goto q1..q6 (with --run), or the command is
     printed (without --run).
  4. Read the controller app again once the robot stops: the new pose and the new joints.
  5. Compare (real - model): position error vs the target pose, rotation error (rpy + geodesic), joint
     difference (real vs IK joints sent, and vs the old controller joints), MY FK on the real joints vs
     the real pose.

Run
  python3 ik_goto_check.py --pose X Y Z RX RY RZ --joints J1 .. J6            # steps 1-2, prints the command,
                                                                              #   then asks for step 4
  python3 ik_goto_check.py --pose ... --joints ... --run                      # RViz mock arm (demo.launch.py)
  python3 ik_goto_check.py --pose ... --joints ... --run --real               # REAL arm (moveit_server)
  python3 ik_goto_check.py --pose ... --joints ... --after-pose ... --after-joints ...   # step 5 only

  With --run and no --real the mock arm moves, and step 4 is read from /joint_states (+ URDF FK as the
  "app pose"), because there is no controller app in simulation.

Outputs: ik_goto_results/<time>_<rviz|real|manual>/  report.txt, result.csv

Note: the controller reports its pose from its own encoders and its own model, so a small error here
means MY model agrees with the controller's model, not that the tool tip is physically there.
"""
import argparse
import csv
import datetime
import math
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# =============================================================== SETTINGS (edit here)
M_FILE = 'Jaka_zu5_fk_validate6.m'       # MY model: DH, tcp, limits_deg are read from this file
# default = the x_movement_start pose (well away from singularities). The .m example pose
# (42.015 171.127 584.783 -7.469 -10.185 -88.673 / -0.001 -0.258 147.441 115.466 100.270 -0.001) is close to a
# singularity (sigma_min 0.005): there IK turns 0.2 mm of model error into ~1 deg of joints, and model_move refuses it.
EXAMPLE_POSE = [-263.034, 443.503, 799.764, -166.283, 83.279, -69.381]      # app pose  (x y z mm, rx ry rz deg)
EXAMPLE_JOINTS = [-241.525, 32.674, 73.671, 66.636, 68.484, 90.985]         # app joints at that pose (deg)
PASS_MM, PASS_DEG = 0.5, 0.1             # real pose vs target: PASS limits, chosen before the test
IK_TOL = 1e-10                           # IK converged: |pos err [m], rot err [rad]|
N_SEEDS = 300                            # random IK starts, to find every IK solution (branches)
SIGMA_WARN, SIGMA_FAIL = 0.05, 0.01       # sigma_min(J): same limits as the .m files and model_move.py
NOMOVE_DEG = 1e-3                        # IK joints this close to the controller joints = nothing to move


# =============================================================== MY model, from the .m
def _num(x):
    """one MATLAB number, plain or with pi (for example -pi/2)"""
    if not re.fullmatch(r'[-+0-9.eE*/() pi]+', x):
        sys.exit('Cannot read the number %r in the .m file' % x)
    return float(eval(x, {'__builtins__': {}}, {'pi': math.pi}))


def _matrix(text, name):
    """MATLAB 'name = [ ... ];' -> numpy array (comments and '...' removed)."""
    m = re.search(r'^\s*%s\s*=\s*\[(.*?)\]' % name, text, re.S | re.M)
    if not m:
        sys.exit('%s not found in the .m file' % name)
    rows = []
    for line in m.group(1).split('\n'):
        line = line.split('%')[0].replace('...', '')
        for part in line.split(';'):
            v = [_num(x) for x in part.replace(',', ' ').split()]
            if v:
                rows.append(v)
    return np.array(rows)


class DhModel:
    """X-first DH row: A = Rx(alpha) Tx(a) Rz(theta) Tz(d), columns alpha | a | theta_off | d | joint (0 = fixed)."""

    def __init__(self, path):
        text = open(path).read()
        self.path = path
        self.DH = _matrix(text, 'DH')
        self.tcp = _matrix(text, 'tcp').ravel()
        self.lim = np.radians(_matrix(text, 'limits_deg'))
        assert self.DH.shape[1] == 5 and self.tcp.size == 3 and self.lim.shape == (6, 2)

    def fk(self, q):
        """q [rad] -> T base->TCP (position in mm), joint z axes, points on them [mm]."""
        T, Z, O = np.eye(4), [], []
        for alpha, a, th, d, j in self.DH:
            if j > 0:
                th = th + q[int(j) - 1]
            ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(th), math.sin(th)
            T = T @ np.array([[ct, -st, 0, a], [ca * st, ca * ct, -sa, -sa * d], [sa * st, sa * ct, ca, ca * d], [0, 0, 0, 1]])
            if j > 0:
                Z.append(T[:3, 2].copy()); O.append(T[:3, 3].copy())
        Tt = np.eye(4); Tt[:3, 3] = self.tcp
        return T @ Tt, Z, O

    def describe(self):
        print('MY model from %s: A = Rx(alpha) Tx(a) Rz(theta) Tz(d)' % os.path.basename(self.path))
        print('   alpha [rad]     a [mm]  theta0     d [mm]  joint')
        for alpha, a, th, d, j in self.DH:
            print('  %+9.5f  %10.5f  %+7.4f  %9.3f   %s' % (alpha, a, th, d, 'J%d' % j if j else 'fixed'))
        print('tcp [mm] %s' % self.tcp)
        print('limits [deg] %s' % '  '.join('J%d %g..%g' % (i + 1, *np.degrees(r)) for i, r in enumerate(self.lim)))


# =============================================================== maths
def rpy_to_R(rx, ry, rz):
    """R = Rz(rz) Ry(ry) Rx(rx), the JAKA convention, angles in deg."""
    r, p, y = np.radians([rx, ry, rz])
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def R_to_rpy(R):
    return np.degrees([math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])), math.atan2(R[1, 0], R[0, 0])])


def rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-9:
        return v / 2
    if a > math.pi - 1e-6:                       # 180 deg: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        return ax * a
    return a / (2 * math.sin(a)) * v


def geodesic_deg(Ra, Rb):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def pose_T(p):
    T = np.eye(4); T[:3, :3] = rpy_to_R(*p[3:6]); T[:3, 3] = p[:3]
    return T


def pose_row(T):
    return np.hstack([T[:3, 3], R_to_rpy(T[:3, :3])])


def pose_err(model, q, Tt):
    T = model.fk(q)[0]
    return np.hstack([(Tt[:3, 3] - T[:3, 3]) / 1000.0, rotvec(Tt[:3, :3] @ T[:3, :3].T)])


# =============================================================== IK
def sigma_min(model, q):
    T, Z, O = model.fk(q)
    J = np.array([np.hstack([np.cross(z, (T[:3, 3] - o) / 1000.0), z]) for z, o in zip(Z, O)]).T
    return np.linalg.svd(J, compute_uv=False)[-1]


def ik_solve(model, Tt, q0, iters=200):
    """Damped least squares (Levenberg-Marquardt) on MY model, error in m and rad. Returns q or None."""
    q, lam = q0.copy(), 1e-3
    e = pose_err(model, q, Tt); n = np.linalg.norm(e)
    for _ in range(iters):
        if n < IK_TOL:
            return q
        T, Z, O = model.fk(q)
        J = np.array([np.hstack([np.cross(z, (T[:3, 3] - o) / 1000.0), z]) for z, o in zip(Z, O)]).T
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        qn = q + dq
        en = pose_err(model, qn, Tt); nn = np.linalg.norm(en)
        if nn < n:
            q, e, n, lam = qn, en, nn, max(lam / 10, 1e-12)
        else:
            lam *= 10
            if lam > 1e6:
                return None
    return q if n < IK_TOL else None


def nearest_in_limits(model, q, ref):
    """Each joint: the q + k*360 deg inside the limits closest to ref (same pose, other turn). None = no fit."""
    out = q.copy()
    for i in range(6):
        cands = [q[i] + 2 * math.pi * k for k in range(-3, 4)]
        cands = [c for c in cands if model.lim[i, 0] - 1e-9 <= c <= model.lim[i, 1] + 1e-9]
        if not cands:
            return None
        out[i] = min(cands, key=lambda c: abs(c - ref[i]))
    return out


def ik_all(model, Tt, q_ref, seed=0):
    """Every IK solution found (seed = controller joints + random starts), mapped into the limits nearest q_ref."""
    rng = np.random.default_rng(seed)
    starts = [q_ref] + [rng.uniform(model.lim[:, 0], model.lim[:, 1]) for _ in range(N_SEEDS)]
    sols = []
    for s in starts:
        q = ik_solve(model, Tt, s)
        if q is None:
            continue
        q = nearest_in_limits(model, q, q_ref)
        if q is None:
            continue
        if not any(np.abs(q - p).max() < 1e-6 for p in sols):
            sols.append(q)
    sols.sort(key=lambda q: np.abs(q - q_ref).max())
    return sols


# =============================================================== input / output
def ask_six(text):
    try:
        line = input(text).strip()
    except EOFError:
        line = ''
    if not line:
        return None
    v = [float(x) for x in line.replace(',', ' ').split()]
    if len(v) != 6:
        sys.exit('Expected 6 numbers.')
    return np.array(v)


class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, x):
        for f in self.f:
            f.write(x)

    def flush(self):
        for f in self.f:
            f.flush()


def f6(v, fmt='%.3f'):
    return ' '.join(fmt % x for x in v)


# =============================================================== steps
def step2_ik(model, pose, q_ctrl):
    print('\n================ STEP 2: IK in MY model ================')
    Tt = pose_T(pose)
    T_ctrl = model.fk(q_ctrl)[0]
    print('Target pose (app)          : %s' % f6(pose))
    print('MY FK of controller joints : %s' % f6(pose_row(T_ctrl)))
    print('  -> start model error |p| = %.3f mm, rot %.4f deg (MY model vs controller at this posture)'
          % (np.linalg.norm(pose[:3] - T_ctrl[:3, 3]), geodesic_deg(T_ctrl[:3, :3], Tt[:3, :3])))

    sig = sigma_min(model, q_ctrl)
    if sig >= SIGMA_WARN:
        status = 'OK'
    elif sig >= SIGMA_FAIL:
        status = 'WARN: close to a singularity, move is ALLOWED, IK joints can differ from the controller'
    else:
        status = 'FAIL zone: at a singularity, model_move.py will refuse the move; pick another pose'
    print('Singularity check sigma_min(J) = %.4f  -> %s' % (sig, status))
    if sig < SIGMA_FAIL:
        sys.exit('STOPPED: singularity FAIL. Pick another pose.')

    sols = ik_all(model, Tt, q_ctrl)
    if not sols:
        sys.exit('IK found no solution inside the limits for this pose.')
    print('\nIK solutions found inside the limits: %d (one per arm configuration: shoulder / elbow / wrist)' % len(sols))
    print('  #   J1..J6 [deg]%s  max|q - controller| [deg]' % (' ' * 52))
    for k, q in enumerate(sols):
        print('  %d   %s   %10.4f%s' % (k + 1, f6(np.degrees(q), '%9.3f'), np.degrees(np.abs(q - q_ctrl)).max(), '   <- chosen' if k == 0 else ''))
    q_ik = sols[0]
    T_ik = model.fk(q_ik)[0]
    dp = np.linalg.norm(pose[:3] - T_ik[:3, 3]); dr = geodesic_deg(T_ik[:3, :3], Tt[:3, :3])
    print('\nChosen IK joints [deg]     : %s' % f6(np.degrees(q_ik), '%.4f'))
    print('Controller joints [deg]    : %s' % f6(np.degrees(q_ctrl), '%.4f'))
    print('IK - controller [deg]      : %s' % f6(np.degrees(q_ik - q_ctrl), '%+.4f'))
    print('Check: MY FK(IK joints) vs target = %.2e mm, %.2e deg  -> %s'
          % (dp, dr, 'OK (IK solved)' if dp < 1e-3 and dr < 1e-4 else 'NOT ~0, IK did not solve'))
    return q_ik, len(sols), dp, dr


def step3_move(a, q_ctrl, q_ik):
    print('\n================ STEP 3: send the IK joints to the robot ================')
    cmd = [sys.executable, os.path.join(HERE, 'model_move.py'), '--joints', *['%.4f' % v for v in np.degrees(q_ctrl)],
           '--pose', *['%.3f' % v for v in a.pose], '--goto', *['%.4f' % v for v in np.degrees(q_ik)]]
    if a.real:
        cmd.append('--real')
    print('Command:\n  python3 model_move.py %s' % ' '.join(cmd[2:]))
    big = np.degrees(np.abs(q_ik - q_ctrl)).max()
    if big < NOMOVE_DEG:
        print('IK joints equal the controller joints (%.5f deg): the robot is already there, nothing to move.' % big)
        return 'none'
    if not a.run:
        print('Not run (no --run). Run it in another terminal (add --real for the real arm), then come back here.')
        return 'manual'
    print('Running it now (%s) ...\n%s' % ('REAL ARM' if a.real else 'RViz mock arm', '-' * 70), flush=True)
    p, cancelled = subprocess.Popen(cmd, stdin=subprocess.DEVNULL), False   # its own "type the app pose" prompt is skipped
    while True:
        try:
            rc = p.wait(); break
        except KeyboardInterrupt:                                # Ctrl-C reaches model_move too: it cancels the move
            cancelled = True
            print('\n(Ctrl-C passed to model_move, waiting for it to stop)', flush=True)
    print('-' * 70 + '\nmodel_move.py exit code %d' % rc)
    return 'moved' if rc == 0 and not cancelled else 'failed'    # model_move also exits 0 when cancelled in the preview


def read_mock_after():
    """Simulation stand-in for step 4: mock /joint_states and the URDF tool tip of them."""
    import rclpy
    import rviz_axis_check as rac
    rclpy.init()
    node = rac.AxisCheck()
    try:
        node.wait_for(lambda: node.urdf is not None and node.js is not None, 15, '/robot_description and /joint_states')
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.05)
        q = np.array([node.js[j] for j in rac.ARM_JOINTS])
        T = rac.UrdfChain(node.urdf, rac.BASE, rac.TOOL).fk(dict(zip(rac.ARM_JOINTS, q)))[0].copy()
        T[:3, 3] *= 1000.0
        return pose_row(T), np.degrees(q)
    finally:
        node.destroy_node(); rclpy.shutdown()


def step5_compare(model, pose, q_ctrl, q_ik, new_pose, new_joints, a):
    print('\n================ STEP 5: compare (real - model) ================')
    q_new = np.radians(new_joints)
    Tt, Tr = pose_T(pose), pose_T(new_pose)
    out = {}
    print('\n---- position: real pose vs target pose [mm] ----')
    print('        target        real     real-target')
    d = new_pose[:3] - pose[:3]
    for i, n in enumerate('xyz'):
        print('  %s %11.3f %11.3f %+11.4f' % (n, pose[i], new_pose[i], d[i]))
    out['pos_err_mm'] = np.linalg.norm(d)
    print('  |dp| = %.4f mm' % out['pos_err_mm'])

    print('\n---- rotation: real vs target [deg] ----')
    print('        target        real     real-target')
    dr = wrap180(new_pose[3:] - pose[3:])
    for i, n in enumerate(['rx', 'ry', 'rz']):
        print('  %s %10.3f %11.3f %+11.4f' % (n, pose[3 + i], new_pose[3 + i], dr[i]))
    out['rot_err_deg'] = geodesic_deg(Tt[:3, :3], Tr[:3, :3])
    print('  geodesic angle = %.4f deg' % out['rot_err_deg'])

    print('\n---- joints [deg] ----')
    print('  joint   old ctrl     IK sent      real    real-IK   real-old')
    for i in range(6):
        print('  J%d   %9.3f  %9.3f  %9.3f  %+8.4f  %+8.4f' % (i + 1, np.degrees(q_ctrl[i]), np.degrees(q_ik[i]), new_joints[i],
                                                           new_joints[i] - np.degrees(q_ik[i]), new_joints[i] - np.degrees(q_ctrl[i])))
    out['joint_vs_ik_deg'] = np.abs(new_joints - np.degrees(q_ik)).max()
    out['joint_vs_old_deg'] = np.abs(new_joints - np.degrees(q_ctrl)).max()

    print('\n---- MY FK on the real joints vs the real pose ----')
    Tf = model.fk(q_new)[0]
    print('  real pose      : %s' % f6(new_pose))
    print('  MY FK(real q)  : %s' % f6(pose_row(Tf)))
    out['fk_real_mm'] = np.linalg.norm(new_pose[:3] - Tf[:3, 3])
    out['fk_real_deg'] = geodesic_deg(Tf[:3, :3], Tr[:3, :3])
    print('  error          : %.4f mm, %.4f deg' % (out['fk_real_mm'], out['fk_real_deg']))

    ok = out['pos_err_mm'] <= a.pass_mm and out['rot_err_deg'] <= a.pass_deg
    print('\n================ RESULT: %s ================' % ('PASS' if ok else 'FAIL'))
    print('real vs target %.4f mm, %.4f deg (pass limit %g mm, %g deg)' % (out['pos_err_mm'], out['rot_err_deg'], a.pass_mm, a.pass_deg))
    print('How to read it:')
    print('  real-IK joints ~0 and real vs target large -> MY model (DH / tcp / joint zeros) differs from the controller.')
    print('  real-IK joints NOT ~0                       -> the robot did not reach the joints sent (servo, stopped early).')
    print('  MY FK(real q) error ~ real vs target error  -> the same model error, seen from the other side.')
    print('  Repeat at other poses: an error that changes with the posture is model error.')
    out['result'] = 'PASS' if ok else 'FAIL'
    return out


# =============================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pose', type=float, nargs=6, default=EXAMPLE_POSE, metavar='V', help='x y z rx ry rz from the app')
    ap.add_argument('--joints', type=float, nargs=6, default=EXAMPLE_JOINTS, metavar='DEG', help='J1..J6 from the app, same pose')
    ap.add_argument('--m-file', default=M_FILE, help='the .m file holding MY model (DH, tcp, limits_deg)')
    ap.add_argument('--run', action='store_true', help='step 3: run model_move.py --goto (mock arm unless --real)')
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--after-pose', type=float, nargs=6, metavar='V', help='step 4: new app pose (skips the prompt)')
    ap.add_argument('--after-joints', type=float, nargs=6, metavar='DEG', help='step 4: new app joints (skips the prompt)')
    ap.add_argument('--pass-mm', type=float, default=PASS_MM)
    ap.add_argument('--pass-deg', type=float, default=PASS_DEG)
    a = ap.parse_args()
    a.pose = np.array(a.pose)
    mode = 'real' if a.real else ('rviz' if a.run else 'manual')
    out_dir = os.path.join(HERE, 'ik_goto_results', datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S') + '_' + mode)
    os.makedirs(out_dir, exist_ok=True)
    rep = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0 = sys.stdout; sys.stdout = Tee(out0, rep)
    try:
        model = DhModel(os.path.join(HERE, a.m_file) if not os.path.isabs(a.m_file) else a.m_file)
        print('================ IK GOTO CHECK (%s) ================' % mode.upper())
        model.describe()
        print('\n================ STEP 1: controller app ================')
        print('pose   [mm, deg] : %s' % f6(a.pose))
        print('joints [deg]     : %s' % f6(a.joints))
        q_ctrl = np.radians(a.joints)
        bad = [i + 1 for i in range(6) if not model.lim[i, 0] <= q_ctrl[i] <= model.lim[i, 1]]
        if bad:
            sys.exit('Controller joints outside MY model limits: J%s' % ', J'.join(map(str, bad)))

        q_ik, nsol, ik_dp, ik_dr = step2_ik(model, a.pose, q_ctrl)
        moved = step3_move(a, q_ctrl, q_ik)
        if moved == 'failed':
            print('The move did not complete, so there is nothing to compare.')
            return 1

        print('\n================ STEP 4: read the controller app again ================')
        if a.after_pose is not None and a.after_joints is not None:
            new_pose, new_joints, src = np.array(a.after_pose), np.array(a.after_joints), 'typed on the command line'
        elif moved == 'moved' and not a.real:
            new_pose, new_joints = read_mock_after()
            src = 'SIMULATION: mock /joint_states + URDF tool tip (no controller app)'
        else:
            print('Once the robot has stopped, copy the app values (Enter = stop here).')
            new_pose = ask_six('  new pose   x y z rx ry rz : ')
            new_joints = ask_six('  new joints J1..J6        : ') if new_pose is not None else None
            if new_pose is None or new_joints is None:
                print('Nothing typed: stopped after step 3. Run again with --after-pose / --after-joints.')
                return 0
            src = 'typed from the app'
        print('source : %s' % src)
        print('pose   : %s' % f6(new_pose))
        print('joints : %s' % f6(new_joints))

        r = step5_compare(model, a.pose, q_ctrl, q_ik, new_pose, new_joints, a)
        with open(os.path.join(out_dir, 'result.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['quantity', 'x_or_J1', 'y_or_J2', 'z_or_J3', 'rx_or_J4', 'ry_or_J5', 'rz_or_J6'])
            w.writerow(['target_pose'] + ['%.4f' % v for v in a.pose])
            w.writerow(['controller_joints_old'] + ['%.4f' % v for v in a.joints])
            w.writerow(['ik_joints_sent'] + ['%.6f' % v for v in np.degrees(q_ik)])
            w.writerow(['real_pose_after'] + ['%.4f' % v for v in new_pose])
            w.writerow(['real_joints_after'] + ['%.4f' % v for v in new_joints])
            w.writerow(['myfk_real_joints'] + ['%.4f' % v for v in pose_row(model.fk(np.radians(new_joints))[0])])
            w.writerow([])
            w.writerow(['ik_solutions', nsol]); w.writerow(['ik_check_mm', '%.3e' % ik_dp]); w.writerow(['ik_check_deg', '%.3e' % ik_dr])
            for k, v in r.items():
                w.writerow([k, v if isinstance(v, str) else '%.6f' % v])
            w.writerow(['step4_source', src])
        return 0
    finally:
        print('\nSaved: %s' % out_dir)
        sys.stdout = out0; rep.close()


if __name__ == '__main__':
    sys.exit(main())
