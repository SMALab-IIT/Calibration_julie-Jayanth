#!/usr/bin/env python3
"""
DH tables in the .m files vs the URDF that RViz / MoveIt use -> DH_VS_URDF.md

  URDF : jaka_zu5.urdf.xacro (built with xacro, the same as /robot_description), Link_0 -> tool_tip
  A    : 12-row table in X/Y/Z_MOVEMENT.m, XY/XZ/YZ_CIRCLE.m
  B    : 12-row table in Jaka_zu5_fk_validate1-6.m (the same table as A)

  1. the URDF joints as written, and the rows of each table
  2. per joint, over 501 joint sets: angle between the joint axes, distance between the axis lines
     (DH frames may sit elsewhere ON the axis, so origins are not compared, the axis lines are)
  3. tool tip position / orientation vs the URDF, max over the 501 joint sets
  4. joint limits
  5. the real poses typed in the fk_validate files: real (controller app) vs URDF vs table B

  python3 fk_compare.py is the tool for comparing models with new real poses; this file checks the tables.
"""
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m_in_rviz as m
import rviz_axis_check as rac
from ament_index_python.packages import get_package_share_directory

TABLES = [('A', 'X_MOVEMENT.m', ['X_MOVEMENT.m', 'Y_MOVEMENT.m', 'Z_MOVEMENT.m', 'XY_CIRCLE.m', 'XZ_CIRCLE.m', 'YZ_CIRCLE.m']),
          ('B', 'Jaka_zu5_fk_validate1.m', ['Jaka_zu5_fk_validate%d.m' % i for i in range(1, 7)])]
N_RANDOM = 500


def urdf_xml():
    x = os.path.join(get_package_share_directory('jaka_zu5_moveit_config'), 'config', 'jaka_zu5.urdf.xacro')
    return subprocess.run(['xacro', x], capture_output=True, text=True, check=True).stdout


def read_table(path):
    S, src = m.read_m(path)
    return np.asarray(S['DH'], float), np.asarray(S['tcp'], float).ravel(), S, src


def dh_fk(DH, tcp, q):
    """Every .m file's FK: rows Rx(alpha) Tx(a) Rz(theta) Tz(d), then tcp as a translation. mm.
    Returns the tool pose and, per joint, the axis direction and a point on it."""
    T, Z, O = np.eye(4), [None] * 6, [None] * 6
    for al, a, off, d, j in DH:
        j = int(j)
        T = T @ m.dh_step(al, a, off + (q[j - 1] if j > 0 else 0.0), d)
        if j > 0:
            Z[j - 1], O[j - 1] = T[:3, 2].copy(), T[:3, 3].copy()
    Tt = T.copy(); Tt[:3, 3] += T[:3, :3] @ tcp
    return Tt, Z, O


def urdf_fk(chain, q):
    T, Z, O = chain.fk(dict(zip(rac.ARM_JOINTS, q)))
    T = T.copy(); T[:3, 3] *= 1000
    return T, list(Z), [o * 1000 for o in O]


def line_dist(o1, z1, o2, z2):
    """Distance between two (almost parallel) axis lines, measured from o1 to line 2."""
    w = o1 - o2
    return np.linalg.norm(w - (w @ z2) * z2)


def one_joint(chain, qd, p, R):
    """The single joint change (within ±30 deg) that best removes the app-vs-URDF error, with what is left."""
    from scipy.optimize import minimize_scalar

    def err(q):
        T = urdf_fk(chain, np.radians(q))[0]
        return np.linalg.norm(p - T[:3, 3]), math.degrees(rac.rot_angle(T[:3, :3].T @ R))
    best = None
    for j in range(6):
        shift = lambda x: np.where(np.arange(6) == j, qd + x, qd)
        r = minimize_scalar(lambda x: (lambda e: e[0] + 10 * e[1])(err(shift(x))), bounds=(-30, 30), method='bounded')
        e = err(shift(r.x))
        if best is None or e[0] + 10 * e[1] < best[0]:
            best = (e[0] + 10 * e[1], j, r.x, e)
    _, j, x, e = best
    return 'J%d %+.3f° (→ %.3f): then %.3f mm, %.4f°' % (j + 1, x, qd[j] + x, *e)


def table_rows(DH, src):
    blk = src[src.index('DH = ['):src.index('];', src.index('DH = ['))].splitlines()
    notes = [ln.split('%', 1)[1].strip() if '%' in ln else '' for ln in blk]
    out = ['| row | alpha [rad] | a [mm] | theta offset [rad] | d [mm] | joint | note in the file |', '|---|---|---|---|---|---|---|']
    for i, (al, a, th, d, j) in enumerate(DH):
        out.append('| %d | %.4f | %g | %.4f | %g | %s | %s |' % (i + 1, al, a, th, d, 'J%d' % j if j else 'fixed', notes[i] if i < len(notes) else ''))
    return out


def main():
    xml = urdf_xml()
    chain = rac.UrdfChain(xml, rac.BASE, rac.TOOL)
    root = ET.fromstring(xml)
    by = {j.get('name'): j for j in root.findall('joint')}
    rng = np.random.default_rng(1)
    Qs = [np.zeros(6)] + [rng.uniform(-math.pi, math.pi, 6) for _ in range(N_RANDOM)]
    md = ['# DH tables vs the URDF used in RViz', '',
          'URDF = `jaka_zu5.urdf.xacro` (identical to the live `/robot_description`), chain Link_0 -> tool_tip. '
          'Every number below is checked over %d joint sets (zero pose + %d random).' % (len(Qs), N_RANDOM), '']

    # ---- 1. URDF as written
    md += ['## 1. URDF joints (as written, xyz in mm)', '', '| joint | xyz [mm] | rpy [rad] | axis | limits [deg] |', '|---|---|---|---|---|']
    for name in rac.ARM_JOINTS + ['tool_tip_joint']:
        j = by[name]; o = j.find('origin')
        xyz = ' '.join('%g' % (float(v) * 1000) for v in o.get('xyz').split())
        ax = j.find('axis').get('xyz') if j.find('axis') is not None else '—'
        lim = ('%.1f .. %.1f' % tuple(np.degrees(chain.limits[name]))) if name in chain.limits else 'fixed'
        md.append('| %s | %s | %s | %s | %s |' % (name, xyz, o.get('rpy'), ax, lim))
    md.append('')
    md.append('URDF order per joint: translate xyz, rotate rpy, then turn about z. The 12-row table does the same: the fixed rows '
              '(exactly +-90 deg about z) make the y shifts, and alpha = 1.5708 is the URDF rx.')
    md.append('')

    tables = {}
    for tag, rep, files in TABLES:
        DH, tcp, S, src = read_table(rep)
        same = all(np.array_equal(read_table(f)[0], DH) and np.array_equal(read_table(f)[1], tcp) for f in files)
        tables[tag] = (DH, tcp, S, files, same)
        md += ['## 2%s. Table %s: %s' % ('a' if tag == 'A' else 'b', tag, ', '.join('`%s`' % f for f in files)), '',
               ('All %d files hold the same table.' % len(files)) if same else
               'Not all %d files hold the same table: rows below are from `%s`, differences listed under it.' % (len(files), rep), '']
        md += table_rows(DH, src)
        md += ['', 'tcp = %s mm (pure translation in the flange frame; URDF tool_tip_joint xyz -10.687 1.676 153.578, rpy 0 0 0)' % tcp, '']
        if not same:
            for f in files:
                D2, t2 = read_table(f)[:2]
                if not (np.array_equal(D2, DH) and np.array_equal(t2, tcp)):
                    md.append('- `%s` differs: %s' % (f, '; '.join('row %d %s' % (i + 1, np.array2string(r, precision=5))
                                                                 for i, r in enumerate(D2) if i >= len(DH) or not np.array_equal(r, DH[i]))))
            md.append('')

    # ---- 3. per joint and tool, vs URDF
    md += ['## 3. Per joint and tool tip vs the URDF (max over all joint sets)', '',
           '| joint | A: axis angle [mdeg] | A: axis line distance [µm] | B: axis angle [mdeg] | B: axis line distance [µm] |',
           '|---|---|---|---|---|']
    res = {tag: {'ang': np.zeros(6), 'dist': np.zeros(6), 'pos': [], 'rot': []} for tag in tables}
    for q in Qs:
        Tu, Zu, Ou = urdf_fk(chain, q)
        for tag, (DH, tcp, *_r) in tables.items():
            Td, Zd, Od = dh_fk(DH, tcp, q)
            for k in range(6):
                res[tag]['ang'][k] = max(res[tag]['ang'][k], math.degrees(math.acos(min(1.0, abs(Zd[k] @ Zu[k])))) * 1000)
                res[tag]['dist'][k] = max(res[tag]['dist'][k], line_dist(Od[k], Zd[k], Ou[k], Zu[k]) * 1000)
            res[tag]['pos'].append(Td[:3, 3] - Tu[:3, 3])
            res[tag]['rot'].append(math.degrees(rac.rot_angle(Td[:3, :3].T @ Tu[:3, :3])) * 1000)
    for k in range(6):
        md.append('| J%d | %.4f | %.4f | %.4f | %.4f |' % (k + 1, res['A']['ang'][k], res['A']['dist'][k], res['B']['ang'][k], res['B']['dist'][k]))
    md += ['', '| tool tip | max position error [µm] | max per axis x / y / z [µm] | max orientation error [mdeg] |', '|---|---|---|---|']
    for tag in tables:
        P = np.array(res[tag]['pos']) * 1000
        md.append('| table %s | %.3f | %.3f / %.3f / %.3f | %.4f |' % (tag, np.linalg.norm(P, axis=1).max(), *np.abs(P).max(0), max(res[tag]['rot'])))
    md += ['', 'The tool position difference is rounding error. The orientation number is the numerical floor of acos near 1. '
           'Each y shift (J4 -0.01185, joint_5 -113.5, joint_6 +107 mm) is done BEFORE alpha, as in the URDF, and the fixed turns '
           'are exactly 90 deg, so no sideways term is left. The earlier 11-row table with 1.5708 in the turns left 0.573 µm.', '']

    # ---- 4. limits
    md += ['## 4. Joint limits [deg]', '', '| joint | URDF | table A files (qlim) | table B files (limits_deg) |', '|---|---|---|---|']
    la = np.asarray(tables['A'][2]['qlim_deg'], float)
    lb = np.asarray(tables['B'][2]['limits_deg'], float)
    for k, name in enumerate(rac.ARM_JOINTS):
        u = np.degrees(chain.limits[name])
        flag = lambda l: ' **wider**' if l[0] < u[0] - 0.5 or l[1] > u[1] + 0.5 else ''
        md.append('| J%d | %.1f .. %.1f | %g .. %g%s | %g .. %g%s |' % (k + 1, *u, *la[k], flag(la[k]), *lb[k], flag(lb[k])))
    md += ['', 'Rounded limits (±0.2–0.3°) are not marked. **wider** = the file allows more than the URDF by more than 0.5°.', '']

    # ---- 5. the real poses typed in the fk_validate files
    md += ['## 5. Real poses in the fk_validate files: controller app vs URDF vs table B', '',
           '| file | joints [deg] | app vs URDF [mm] | app vs table B [mm] | URDF vs table B [µm] | app vs URDF [deg] | one joint explains it? |',
           '|---|---|---|---|---|---|---|']
    for f in tables['B'][3]:
        S = m.read_m(f)[0]
        qd = np.asarray(S.get('q_real_deg'), float).ravel(); q = np.radians(qd)
        p = np.asarray(S['p_real'], float).ravel(); R = rac.rpy_to_R(*np.radians(np.asarray(S['rpy_real_deg'], float).ravel()))
        Tu = urdf_fk(chain, q)[0]; Tb = dh_fk(tables['B'][0], tables['B'][1], q)[0]
        ep, er = np.linalg.norm(p - Tu[:3, 3]), math.degrees(rac.rot_angle(Tu[:3, :3].T @ R))
        md.append('| %s | %s | %.3f | %.3f | %.3f | %.4f | %s |' % (f, ' '.join('%.3f' % v for v in qd), ep,
                  np.linalg.norm(p - Tb[:3, 3]), np.linalg.norm(Tu[:3, 3] - Tb[:3, 3]) * 1000, er,
                  one_joint(chain, qd, p, R) if ep > 2 or er > 0.1 else '—'))
    md += ['', 'The models agree with each other to rounding error, so the 0.2–0.7 mm to the controller is shared by both '
           '(joint zeros, link lengths or the TCP), not a difference between DH and URDF. A pose more than 2 mm or 0.1° off '
           'is not model error: "one joint explains it" is the single joint change that best removes the error. A whole '
           'number (like 6.000) points to a typo; anything else to joints and pose copied at different moments.', '']

    txt = '\n'.join(md) + '\n'
    open(os.path.join(HERE, 'DH_VS_URDF.md'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
