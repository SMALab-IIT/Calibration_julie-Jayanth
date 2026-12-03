#!/usr/bin/env python3
"""fk_compare.py — same controller joints into two models, both compared with the real robot pose.

  MY model    : jaka_zu5_fk_validate.m ported 1:1 (12-row X-first DH, A = Rx(alpha) Tx(a) Rz(theta) Tz(d),
                URDF values: alpha 1.5708, fixed turns exactly 90 deg, -0.01185 mm joint_4 y offset, tcp [-10.687 1.676 153.578] mm)
  URDF model  : the model MoveIt and axis_move.py use (jaka_zu5.urdf.xacro, Link_0 -> tool_tip, with
                -1.185E-05 m at joint_4 and 1.5708 in the rotations)
  REAL        : x y z rx ry rz shown in the controller app for the same joints

Error = Real - FK, like the .m: position per axis and norm, RPY per angle (wrapped), and the geodesic
rotation angle with its axis (FK tool frame and base frame). R = Rz(rz) Ry(ry) Rx(rx), the JAKA convention.

    python3 fk_compare.py                                    # the poses in SETTINGS
    python3 fk_compare.py --joints <J1..J6> --pose <x y z rx ry rz>
    python3 fk_compare.py --no-plot                          # text only

Outputs: fk_compare_results/<time>/  report.txt, poses.csv, <name>.png (both arms + real TCP frame)

Both models are what the controller believes too: it reports the pose from its own encoders and its own
model, so a small error here means the models agree with the controller, not that the tool is there.
"""
import argparse
import csv
import datetime
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m_in_rviz as m
import rviz_axis_check as rac

# =============================================================== SETTINGS (edit here)
# name, J1..J6 [deg], x y z [mm] rx ry rz [deg], all from the controller app at the same moment
POSES = [
    ('example_m', [-0.001, -0.258, 147.441, 115.466, 100.270, -0.001], [42.015, 171.127, 584.783, -7.469, -10.185, -88.673]),
    ('x_movement_start', [-241.525, 32.674, 73.671, 66.636, 68.484, 90.985], [-263.034, 443.503, 799.764, -166.283, 83.279, -69.381]),
]

# ---- MY model, from jaka_zu5_fk_validate.m: alpha | a | theta_offset | d | jointIdx (0 = fixed)
DH = np.array([                                  # your 12-row table = the URDF, same as the .m files
    [0,        0,        0,            120.15, 1],   # 1  Joint 1 (origin z 120.15)
    [1.5708,   0,        0,              0,    2],   # 2  Joint 2 (rotation only, as URDF rx)
    [0,      430,        0,              0,    3],   # 3  Joint 3 (move x 430, then rotate)
    [0,        0,        math.pi/2,      0,    0],   # 4  Fixed, turn so x points along the old y
    [0,       -0.01185, -math.pi/2,      0,    0],   # 5  Fixed, J4 y offset, then turn back
    [0,      368.5,      0,           -114,    4],   # 6  Joint 4 (move x 368.5, z -114, then rotate)
    [0,        0,        math.pi/2,      0,    0],   # 7  Fixed, turn so x points along the old y
    [0,     -113.5,     -math.pi/2,      0,    0],   # 8  Fixed, move y -113.5, then turn back
    [1.5708,   0,        0,              0,    5],   # 9  Joint 5 (rotation only)
    [0,        0,        math.pi/2,      0,    0],   # 10 Fixed, turn so x points along the old y
    [0,      107,       -math.pi/2,      0,    0],   # 11 Fixed, move y +107, then turn back
    [-1.5708,  0,        0,              0,    6]])  # 12 Joint 6 (rotation only) -> flange (Link_6)
TCP_MM = np.array([-10.687, 1.676, 153.578])
LIMITS_DEG = np.array([[-360, 360], [-85, 265], [-175, 175], [-85, 265], [-360, 360], [-360, 360]])
XACRO = ('jaka_zu5_moveit_config', 'config/jaka_zu5.urdf.xacro')


# =============================================================== MY model (the .m, 1:1)
def fkine_points(q):
    """base -> TCP [mm]; pts = origin of every DH frame, last column = TCP."""
    pts = np.zeros((3, len(DH) + 2))
    T = np.eye(4)
    for i, (alpha, a, theta, d, j) in enumerate(DH):
        if j > 0:
            theta = theta + q[int(j) - 1]
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
        T = T @ np.array([[ct, -st, 0, a], [ca * st, ca * ct, -sa, -sa * d], [sa * st, sa * ct, ca, ca * d], [0, 0, 0, 1]])
        pts[:, i + 1] = T[:3, 3]
    Tt = np.eye(4); Tt[:3, 3] = TCP_MM
    T = T @ Tt
    pts[:, -1] = T[:3, 3]
    return pts, T


def R2rpy(R):
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        return np.array([math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], sy), math.atan2(R[1, 0], R[0, 0])])
    return np.array([math.atan2(-R[1, 2], R[1, 1]), math.atan2(-R[2, 0], sy), 0.0])      # gimbal lock


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# =============================================================== URDF model
def urdf_chain(path):
    if path:
        xml = open(path).read()
    else:
        from ament_index_python.packages import get_package_share_directory
        x = os.path.join(get_package_share_directory(XACRO[0]), XACRO[1])
        xml = subprocess.run(['xacro', x], capture_output=True, text=True, check=True).stdout
    return rac.UrdfChain(xml, rac.BASE, rac.TOOL)


def urdf_points(chain, q):
    """base -> tool_tip [mm]; pts = base, joint origins, tool tip."""
    T, _, O = chain.fk(dict(zip(rac.ARM_JOINTS, q)))
    T = T.copy(); T[:3, 3] *= 1000
    return np.column_stack([np.zeros(3)] + [o * 1000 for o in O] + [T[:3, 3]]), T


# =============================================================== compare
def errors(T, p_real, rpy_real, R_real):
    """Real - FK: position [mm], norm, rpy [deg], geodesic angle [deg], axis in tool and base frame."""
    e_p = p_real - T[:3, 3]
    rpy = np.degrees(R2rpy(T[:3, :3]))
    R_err = T[:3, :3].T @ R_real
    v = np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]]) / 2
    ang = math.atan2(np.linalg.norm(v), (np.trace(R_err) - 1) / 2)
    ax = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-12 else np.zeros(3)
    return dict(p=T[:3, 3], rpy=rpy, e_p=e_p, e_pn=np.linalg.norm(e_p), e_rpy=wrap180(rpy_real - rpy),
                ang=math.degrees(ang), ax_tool=ax, ax_base=T[:3, :3] @ ax)


def compare(name, q_deg, pose, chain):
    q_deg, pose = np.asarray(q_deg, float), np.asarray(pose, float)
    q = np.radians(q_deg)
    p_real, rpy_real = pose[:3], pose[3:]
    R_real = rac.rpy_to_R(*np.radians(rpy_real))
    pts_my, T_my = fkine_points(q)
    pts_u, T_u = urdf_points(chain, q)
    E = {'MY': errors(T_my, p_real, rpy_real, R_real), 'URDF': errors(T_u, p_real, rpy_real, R_real)}

    print('\n' + '=' * 78)
    print('%s   (error = Real - FK)' % name)
    print('=' * 78)
    print('joints [deg]: %s' % ' '.join('%9.3f' % v for v in q_deg))
    for j in range(6):
        lo, hi = LIMITS_DEG[j]
        ul, uh = np.degrees(chain.limits[rac.ARM_JOINTS[j]])
        if not lo <= q_deg[j] <= hi:
            print('WARNING: J%d = %.2f deg is outside the .m limits [%d, %d]' % (j + 1, q_deg[j], lo, hi))
        if not ul <= q_deg[j] <= uh:
            print('WARNING: J%d = %.2f deg is outside the URDF limits [%.1f, %.1f]' % (j + 1, q_deg[j], ul, uh))
    print('\n%-4s %11s %11s %11s %13s %13s' % ('', 'Real', 'MY model', 'URDF', 'MY error', 'URDF error'))
    for i, n in enumerate(['X', 'Y', 'Z']):
        print('%-4s %11.3f %11.3f %11.3f %+13.3f %+13.3f  mm' % (n, p_real[i], E['MY']['p'][i], E['URDF']['p'][i], E['MY']['e_p'][i], E['URDF']['e_p'][i]))
    for i, n in enumerate(['Rx', 'Ry', 'Rz']):
        print('%-4s %11.3f %11.3f %11.3f %+13.3f %+13.3f  deg' % (n, rpy_real[i], E['MY']['rpy'][i], E['URDF']['rpy'][i], E['MY']['e_rpy'][i], E['URDF']['e_rpy'][i]))
    print('\n%-34s %13s %13s' % ('', 'MY model', 'URDF'))
    print('%-34s %13.3f %13.3f' % ('position error |e_p| [mm]', E['MY']['e_pn'], E['URDF']['e_pn']))
    print('%-34s %13.4f %13.4f' % ('rotation error, geodesic [deg]', E['MY']['ang'], E['URDF']['ang']))
    for k in ('MY', 'URDF'):
        print('rotation error axis %-4s  tool [%6.3f %6.3f %6.3f]  base [%6.3f %6.3f %6.3f]' % ((k,) + tuple(E[k]['ax_tool']) + tuple(E[k]['ax_base'])))
    d = np.linalg.norm(T_my[:3, 3] - T_u[:3, 3]) * 1000
    dr = math.degrees(rac.rot_angle(T_my[:3, :3].T @ T_u[:3, :3])) * 1000
    print('\nMY model vs URDF, same joints: %.3f um, %.4f mdeg  (DH and URDF use the same numbers)' % (d, dr))
    better = 'MY model' if E['MY']['e_pn'] < E['URDF']['e_pn'] else 'URDF'
    print('closer to the real position: %s, by %.3f um' % (better, abs(E['MY']['e_pn'] - E['URDF']['e_pn']) * 1000))
    print('\nFK rotation matrix, MY model:'); print(np.array2string(T_my[:3, :3], precision=6, suppress_small=True))
    print('Real rotation matrix (from RPY):'); print(np.array2string(R_real, precision=6, suppress_small=True))
    print('Homogeneous transform T, MY model (TCP):'); print(np.array2string(T_my, precision=4, suppress_small=True))
    return dict(name=name, q=q_deg, pose=pose, E=E, d_um=d, pts_my=pts_my, pts_u=pts_u, T_my=T_my, T_u=T_u, R_real=R_real)


def plot(r, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # three flat views: this machine's matplotlib can not load the 3D projection (mixed system / pip install)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (i, j), view in zip(axs, ((0, 1), (0, 2), (1, 2)), ('top (X-Y)', 'front (X-Z)', 'side (Y-Z)')):
        ax.plot(r['pts_my'][i], r['pts_my'][j], 'r-o', lw=2.5, label='MY model')
        ax.plot(r['pts_u'][i], r['pts_u'][j], 'b--s', lw=1.2, ms=4, label='URDF')
        ax.plot(0, 0, 's', ms=10, c='g')
        for p, R, ls in ((r['T_my'][:3, 3], r['T_my'][:3, :3], '-'), (r['pose'][:3], r['R_real'], '--')):
            for k, c in enumerate('rgb'):
                ax.plot([p[i], p[i] + 120 * R[i, k]], [p[j], p[j] + 120 * R[j, k]], color=c, ls=ls, lw=2)
        ax.plot(r['pose'][i], r['pose'][j], 'o', ms=8, mfc='c', mec='k', label='real TCP')
        ax.set_xlabel('XYZ'[i] + ' (mm)'); ax.set_ylabel('XYZ'[j] + ' (mm)'); ax.set_title(view)
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(True)
    axs[0].legend(fontsize=8)
    fig.suptitle('%s: MY %.3f mm / %.4f deg | URDF %.3f mm / %.4f deg  (solid = MY FK, dashed = real)'
                 % (r['name'], r['E']['MY']['e_pn'], r['E']['MY']['ang'], r['E']['URDF']['e_pn'], r['E']['URDF']['ang']))
    fig.savefig(path, dpi=120, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--joints', type=float, nargs=6, metavar='DEG', help='J1..J6 from the controller app')
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='x y z rx ry rz from the controller app')
    ap.add_argument('--name', default='pose', help='name for --joints / --pose')
    ap.add_argument('--urdf', help='URDF file instead of building jaka_zu5.urdf.xacro')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()
    if (a.joints is None) != (a.pose is None):
        ap.error('give --joints and --pose together')
    poses = [(a.name, a.joints, a.pose)] if a.joints else POSES

    out = os.path.join(HERE, 'fk_compare_results', datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    report = open(os.path.join(out, 'report.txt'), 'w')
    out0 = sys.stdout; sys.stdout = m.Tee(out0, report)
    try:
        chain = urdf_chain(a.urdf)
        print('MY model: 12-row DH (URDF values) from jaka_zu5_fk_validate.m, tcp %s mm' % TCP_MM)
        print('URDF    : %s, %s -> %s' % (a.urdf or XACRO[1], rac.BASE, rac.TOOL))
        res = [compare(n, q, p, chain) for n, q, p in poses]
        print('\n' + '=' * 78 + '\nSUMMARY\n' + '=' * 78)
        print('%-20s %12s %12s %12s %12s %10s' % ('pose', 'MY mm', 'MY deg', 'URDF mm', 'URDF deg', 'MY-URDF um'))
        for r in res:
            print('%-20s %12.3f %12.4f %12.3f %12.4f %10.3f' % (r['name'], r['E']['MY']['e_pn'], r['E']['MY']['ang'],
                                                            r['E']['URDF']['e_pn'], r['E']['URDF']['ang'], r['d_um']))
        with open(os.path.join(out, 'poses.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name'] + ['J%d_deg' % i for i in range(1, 7)] + ['x', 'y', 'z', 'rx', 'ry', 'rz']
                       + ['%s_%s' % (k, c) for k in ('my', 'urdf') for c in ('ex_mm', 'ey_mm', 'ez_mm', 'e_mm', 'rot_deg')] + ['my_vs_urdf_um'])
            for r in res:
                w.writerow([r['name']] + ['%.3f' % v for v in r['q']] + ['%.3f' % v for v in r['pose']]
                           + ['%.6f' % v for k in ('MY', 'URDF') for v in (*r['E'][k]['e_p'], r['E'][k]['e_pn'], r['E'][k]['ang'])]
                           + ['%.6f' % r['d_um']])
        if not a.no_plot:
            for r in res:
                plot(r, os.path.join(out, '%s.png' % r['name']))
        print('\nSaved: %s' % out)
    finally:
        sys.stdout = out0; report.close()


if __name__ == '__main__':
    main()
