#!/usr/bin/env python3
"""m_in_rviz.py — run the MATLAB X/Y/Z_MOVEMENT.m, XY/XZ/YZ_CIRCLE.m and Jaka_zu5_fk_validate*.m files in RViz.

fk_validate files (one pose): FK of the entered joints, mock arm moved to them, then .m FK vs RViz URDF
tool_tip vs the real controller pose -> <NAME>_report.txt + <NAME>_rviz_pose.csv.

SIMULATION ONLY (mock-hardware MoveIt demo):

    ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true
    python3 m_in_rviz.py X_MOVEMENT.m            # or all six: python3 m_in_rviz.py *_MOVEMENT.m *_CIRCLE.m

What it does, per .m file
  1. Reads the SETTINGS / INPUTS section straight from the .m file (start joints,
     pose, end, centre, R0, radius, speed profile, thresholds, DH, tcp, CSV name),
     so editing the .m file changes the run.
  2. Runs the .m file's own maths, line for line in Python: same DH model, same IK
     (numerical LM for the lines, damped least squares + 80-seed multistart for the
     circles, with MATLAB's rng(0)/rng(1) random numbers), same trapezoid/quintic
     profile, same report text, same CSV columns.  No animation / video.
  3. Plays the resulting joint trajectory on the MOCK arm in RViz
     (/jaka_zu5_controller), records /joint_states, and checks it with the URDF:
       - URDF tool_tip FK of the .m joints vs the .m FK (is the model the same?)
       - MoveIt collision check of every sample (MATLAB has no collision model)
       - executed path: held axes / radius / orientation, from /joint_states
  Outputs in rviz_m_results/:  <the .m CSV name>  (identical columns to MATLAB),
  <NAME>_report.txt  (the MATLAB console text + the RViz section),
  <NAME>_rviz_executed.csv  (what the mock arm did).

Refuses to run if a real-robot node is up (same guard as rviz_axis_check.py).
"""
import argparse
import csv
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'rviz_m_results')
D2R = math.pi / 180.0


# =============================================================== .m settings reader
def _strip_comment(line):
    """Drop a MATLAB % comment; a quote after an identifier / ) / ] is a transpose, not a string."""
    out, inq, prev = [], False, ' '
    for ch in line:
        if inq:
            out.append(ch)
            if ch == "'":
                inq = False
        elif ch == '%':
            break
        else:
            if ch == "'" and prev in " ([{,;=":
                inq = True
            out.append(ch)
        prev = ch
    return ''.join(out)


def _statements(src):
    text = '\n'.join(_strip_comment(l) for l in src.splitlines())
    text = re.sub(r'\.\.\.[^\n]*\n', ' ', text)
    stmts, cur, stack, inq, prev = [], [], [], False, ' '
    for ch in text:
        if inq:
            cur.append(ch)
            if ch == "'":
                inq = False
        elif ch == "'" and prev in " ([{,;=":
            inq = True; cur.append(ch)
        elif ch in '([{':
            stack.append(ch); cur.append(ch)
        elif ch in ')]}':
            if stack:
                stack.pop()
            cur.append(ch)
        elif not stack and ch in ';,\n':
            stmts.append(''.join(cur).strip()); cur = []
        elif stack and stack[-1] == '[' and ch == '\n':
            cur.append(';')
        else:
            cur.append(ch)
        prev = ch
    stmts.append(''.join(cur).strip())
    return [s for s in stmts if s]


_ENV = {'pi': math.pi, 'ones': lambda r, c: np.ones((int(r), int(c))),
        'zeros': lambda r, c: np.zeros((int(r), int(c)))}


def _num(x):
    if not re.fullmatch(r"[0-9eE.+\-*/() ,a-z]*", x):
        raise ValueError(x)
    return eval(x, {'__builtins__': {}}, _ENV)


def _value(expr):
    e = expr.strip()
    if len(e) >= 2 and e[0] == "'" and e[-1] == "'":
        return e[1:-1]
    if e in ('true', 'false'):
        return e == 'true'
    if e.startswith('[') and e.endswith(']') and e.count('[') == 1:
        rows = [r for r in e[1:-1].split(';') if r.strip()]
        A = np.array([[float(_num(x)) for x in re.split(r'[\s,]+', r.strip()) if x] for r in rows])
        if A.shape[0] == 1:
            return A[0]
        return A[:, 0] if A.shape[1] == 1 else A
    v = _num(e)
    return np.asarray(v, float).ravel() if isinstance(v, np.ndarray) else float(v)


def read_m(path):
    """First literal assignment of every variable in the file (the SETTINGS come first)."""
    src = open(path).read()
    S = {}
    for st in _statements(src):
        m = re.fullmatch(r'([A-Za-z_]\w*)\s*=(?!=)\s*(.+)', st, re.S)
        if not m or m.group(1) in S:
            continue
        try:
            S[m.group(1)] = _value(m.group(2))
        except Exception:
            pass
    return S, src


# =============================================================== MATLAB helpers
def mgradient(F, t):
    """MATLAB gradient(F, t) along the last axis (central difference over two intervals)."""
    F = np.atleast_2d(F); D = np.zeros_like(F)
    D[:, 0] = (F[:, 1] - F[:, 0]) / (t[1] - t[0])
    D[:, -1] = (F[:, -1] - F[:, -2]) / (t[-1] - t[-2])
    D[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (t[2:] - t[:-2])
    return D


def mround(x, n=0):
    f = 10.0 ** n
    return np.sign(x) * np.floor(np.abs(x) * f + 0.5) / f


def mcolon(a, d, b):
    n = int(math.floor((b - a) / d + 1e-10))
    return a + d * np.arange(n + 1)


def make_profile(L, mode, vmax, amax, Tq):
    if mode.lower() == 'quintic':
        T = Tq
        return T, lambda t: (lambda u: 10 * u**3 - 15 * u**4 + 6 * u**5)(np.clip(t / T, 0, 1))
    if L < vmax**2 / amax:
        ta = math.sqrt(L / amax); vp = amax * ta; tc = 0.0
    else:
        ta = vmax / amax; vp = vmax; tc = (L - vmax * ta) / vmax
    T = 2 * ta + tc

    def s(t):
        t = np.clip(t, 0, T); d = np.zeros_like(t)
        i1 = t < ta; i2 = (t >= ta) & (t < ta + tc); i3 = t >= ta + tc
        d[i1] = 0.5 * amax * t[i1]**2
        d[i2] = 0.5 * amax * ta**2 + vp * (t[i2] - ta)
        d[i3] = L - 0.5 * amax * (T - t[i3])**2
        return d / L
    return T, s


def rotvec(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-10:
        return np.zeros(3)
    return ang / (2 * math.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rpy2R(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def R2rpy(R):
    return np.array([math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])),
                     math.atan2(R[1, 0], R[0, 0])])


def dh_step(al, a, th, d):
    ct, st, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])


def P(fmt, *args):
    flat = []
    for a in args:
        flat += list(np.ravel(a)) if isinstance(a, (np.ndarray, list, tuple)) else [a]
    print(fmt % tuple(flat) if flat else fmt, end='')


def ternary(c, a, b):
    return a if c else b


def write_csv(path, names, cols):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(names)
        for row in np.column_stack(cols):
            w.writerow(['%.15g' % v for v in row])


# =============================================================== *_MOVEMENT.m
def run_line(S, name):
    DH, tcp = np.asarray(S['DH']), np.asarray(S['tcp']) / 1000.0     # tcp mm -> m like the .m

    def fk(q):
        T = np.eye(4); Z = np.zeros((3, 6)); O = np.zeros((3, 6))
        for al, a, off, d, j in DH:
            j = int(j); th = off + (q[j - 1] if j > 0 else 0.0)
            T = T @ dh_step(al, a, th, d)
            if j > 0:
                Z[:, j - 1] = T[:3, 2]; O[:, j - 1] = T[:3, 3] / 1000
        R = T[:3, :3]; p = T[:3, 3] / 1000 + R @ tcp
        return p, R, Z, O

    def pose_err(q, pT, RT):
        p, R, _, _ = fk(q)
        return np.hstack([p - pT, rotvec(R @ RT.T)])

    def ik_dls(q, pT, RT):
        lam, h = 1e-4, 1e-7
        for _ in range(200):
            e = pose_err(q, pT, RT)
            if np.linalg.norm(e) < 1e-10:
                break
            J = np.column_stack([(pose_err(q + h * np.eye(6)[j], pT, RT) - e) / h for j in range(6)])
            q = q - np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e)
        return q, np.linalg.norm(pose_err(q, pT, RT))

    def jac_geo(p, Z, O):
        return np.vstack([np.column_stack([np.cross(Z[:, i], p - O[:, i]) for i in range(6)]), Z])

    def sing_angles(Z, O):
        O = O * 1000
        angW = math.degrees(math.asin(min(1, np.linalg.norm(np.cross(Z[:, 3], Z[:, 5])))))
        u = O[:, 2] - O[:, 1]; f = O[:, 3] - O[:, 2]
        u = u - (u @ Z[:, 1]) * Z[:, 1]; f = f - (f @ Z[:, 2]) * Z[:, 2]
        angE = math.degrees(math.asin(min(1, np.linalg.norm(np.cross(u, f)) / (np.linalg.norm(u) * np.linalg.norm(f)))))
        return angW, angE, math.hypot(O[0, 4], O[1, 4])

    xfile = 'forceXonly' in S
    moveAxis = 'X' if xfile else S.get('moveAxis', 'X')
    forceAxisOnly = bool(S['forceXonly'] if xfile else S.get('forceAxisOnly', True))
    axNames = ['X', 'Y', 'Z']; ia = axNames.index(moveAxis.upper())
    oth = [i for i in range(3) if i != ia]
    aN, o1N, o2N = axNames[ia], axNames[oth[0]], axNames[oth[1]]
    q_start_deg = np.asarray(S['q_start_deg']); pos_start_mm = np.asarray(S['pos_start_mm'])
    rpy_start_deg = np.asarray(S['rpy_start_deg'])
    qlim = np.asarray(S['qlim_deg']); qdlim = np.ravel(S['qdlim_degs']) * np.ones(6)
    sigma_warn, sigma_fail = S['sigma_warn'], S['sigma_fail']
    angThr, rshThr = S['angThr'], S['rshThr']; tolPos, tolOri = S['tolPos_mm'], S['tolOri_deg']
    dt, tableStep = S['dt'], S['tableStep_s']

    # ---- 2) start pose + FK check
    q0 = q_start_deg * D2R
    p_fk, R_fk, _, _ = fk(q0)
    p_real = pos_start_mm / 1000; R_real = rpy2R(rpy_start_deg * D2R)
    rpy_fk = np.degrees(R2rpy(R_fk))
    e_pos = (p_real - p_fk) * 1e3
    e_rpy = (rpy_start_deg - rpy_fk + 180) % 360 - 180
    e_rot = math.degrees(np.linalg.norm(rotvec(R_real @ R_fk.T)))
    P('\n================ START POSE CHECK (real - FK) ================\n')
    P('Real  : x=%9.3f y=%9.3f z=%9.3f mm | rpy=%9.3f %9.3f %9.3f deg\n', pos_start_mm, rpy_start_deg)
    P('FK(q) : x=%9.3f y=%9.3f z=%9.3f mm | rpy=%9.3f %9.3f %9.3f deg\n', p_fk * 1e3, rpy_fk)
    P('Error : dx=%9.3f dy=%9.3f dz=%9.3f mm | drpy=%7.3f %7.3f %7.3f deg | rot err %.3f deg\n', e_pos, e_rpy, e_rot)
    if np.linalg.norm(e_pos) > 1 or e_rot > 0.1:
        P('Warning: FK differs from the real pose (|dp|=%.2f mm, rot=%.2f deg): check DH/offsets, units or RPY convention.\n',
          np.linalg.norm(e_pos), e_rot)
    if S['startFrom'].lower() == 'pose':
        qref = q_start_deg * D2R
        q0, n0 = ik_dls(qref.copy(), p_real, R_real)
        if n0 > 1e-6:
            sys.exit('IK could not reach the entered start pose.')
        q0 = qref + np.arctan2(np.sin(q0 - qref), np.cos(q0 - qref))
        p0, R0 = p_real, R_real
        dj = mround(np.degrees(q0) - q_start_deg, 3)
        P('Start = entered real pose (IK). Joint difference vs real joints [deg]: [%s]\n',
          ' '.join('%.15g' % (0.0 if v == 0 else v) for v in dj))
    else:
        p0, R0 = p_fk, R_fk

    # ---- end pose + motion summary
    end_pos_mm = np.asarray(S['end_pos_mm'])
    pe = end_pos_mm / 1000; Re = rpy2R(np.asarray(S['end_rpy_deg']) * D2R)
    if forceAxisOnly:
        dOth = (pe[oth] - p0[oth]) * 1e3; dRot = math.degrees(np.linalg.norm(rotvec(Re @ R0.T)))
        if np.linalg.norm(dOth) > 1e-3 or dRot > 1e-3:
            if xfile:
                P('NOTE: entered end Y/Z differ from start by [%.3f %.3f] mm and orientation by %.3f deg -> IGNORED (forceXonly = true)\n', dOth, dRot)
            else:
                P('NOTE: entered end %s/%s differ from start by [%.3f %.3f] mm and orientation by %.3f deg -> IGNORED (forceAxisOnly = true)\n',
                  o1N, o2N, dOth, dRot)
        pe = p0.copy(); pe[ia] = end_pos_mm[ia] / 1000; Re = R0
    L_mm = np.linalg.norm(pe - p0) * 1e3; dA = (pe[ia] - p0[ia]) * 1e3
    dRot_deg = math.degrees(np.linalg.norm(rotvec(Re @ R0.T)))
    if L_mm < 1e-6:
        sys.exit('Start and end positions are identical.')
    T, sfun = make_profile(L_mm, S['speedMode'], S['vmax_mms'], S['amax_mms2'], S['Tend_s'])
    t = np.unique(np.round(np.concatenate([mcolon(0, dt, T), mcolon(0, tableStep, T), [T]]), 9))
    s = sfun(t); N = len(t)
    P('\n================ MOTION ================\n')
    if xfile:
        P('Start x = %.3f mm | End x = %.3f mm | distance along X = %+.3f mm\n', p0[0] * 1e3, pe[0] * 1e3, dA)
        mode = 'X-only (Y,Z,orientation held)'
    else:
        P('Start %s = %.3f mm | End %s = %.3f mm | distance along %s = %+.3f mm\n', aN, p0[ia] * 1e3, aN, pe[ia] * 1e3, aN, dA)
        mode = '%s-only (%s,%s,orientation held)' % (aN, o1N, o2N)
    P('Path length = %.3f mm | orientation change = %.4f deg | mode: %s\n', L_mm, dRot_deg, ternary(forceAxisOnly, mode, 'full pose'))
    P('Duration = %.3f s | average speed = %.2f mm/s | ', T, L_mm / T)
    if S['speedMode'].lower() == 'quintic':
        P('peak speed = %.2f mm/s\n', 1.875 * L_mm / T)
    else:
        P('cruise speed = %.2f mm/s | accel = %.1f mm/s^2\n', min(S['vmax_mms'], math.sqrt(L_mm * S['amax_mms2'])), S['amax_mms2'])

    # ---- 3) IK along the path
    tFull, sFull = t, s
    Pp = np.full((3, N), np.nan); Q = np.full((6, N), np.nan); RPY = np.full((3, N), np.nan); Rt = np.full((N, 3, 3), np.nan)
    SIG = np.full(N, np.nan); COND = np.full(N, np.nan); VMIN = np.full((6, N), np.nan)
    ANGW = np.full(N, np.nan); ANGE = np.full(N, np.nan); RSH = np.full(N, np.nan)
    posErr = np.full(N, np.nan); oriErr = np.full(N, np.nan); dRotS = np.full(N, np.nan)
    w = rotvec(Re @ R0.T); q = q0.copy(); failIdx = None
    for k in range(N):
        pT = p0 + (pe - p0) * s[k]; RT = rodrigues(s[k] * w) @ R0
        q, _ = ik_dls(q, pT, RT)
        p, R, Z, O = fk(q)
        ePos = np.linalg.norm(p - pT) * 1e3; eOri = math.degrees(np.linalg.norm(rotvec(R @ RT.T)))
        if ePos > tolPos or eOri > tolOri:
            failIdx = k; break
        _, sv, Vt = np.linalg.svd(jac_geo(p, Z, O))
        Pp[:, k] = p; Q[:, k] = q; Rt[k] = R; RPY[:, k] = R2rpy(R)
        SIG[k] = sv[5]; COND[k] = sv[0] / sv[5]; VMIN[:, k] = Vt[5]
        ANGW[k], ANGE[k], RSH[k] = sing_angles(Z, O)
        posErr[k] = ePos; oriErr[k] = eOri; dRotS[k] = math.degrees(np.linalg.norm(rotvec(R @ R0.T))) * 1e3
    nOK = N if failIdx is None else failIdx
    if nOK < 3:
        sys.exit('Path not feasible: IK fails almost immediately (start singular or end out of reach).')
    sl = slice(0, nOK)
    t, s, Pp, Q, RPY, Rt = t[sl], s[sl], Pp[:, sl], Q[:, sl], RPY[:, sl], Rt[sl]
    SIG, COND, VMIN, ANGW, ANGE, RSH = SIG[sl], COND[sl], VMIN[:, sl], ANGW[sl], ANGE[sl], RSH[sl]
    posErr, oriErr, dRotS = posErr[sl], oriErr[sl], dRotS[sl]; N = nOK

    Pmm = Pp * 1e3; Qdeg = np.degrees(Q)
    RPYdeg = np.degrees(np.unwrap(RPY, axis=1))
    RPYdeg = RPYdeg + 360 * mround((rpy_start_deg - RPYdeg[:, 0]) / 360)[:, None]
    v = mgradient(Pmm, t); Vee = np.sqrt((v**2).sum(0)); Qd = np.degrees(mgradient(Q, t))
    d1 = (Pmm[oth[0]] - Pmm[oth[0], 0]) * 1e3; d2 = (Pmm[oth[1]] - Pmm[oth[1], 0]) * 1e3
    sweep = np.cumsum(np.hstack([np.zeros((6, 1)), np.abs(np.diff(Qdeg, axis=1))]), axis=1)
    rangeJ = Qdeg.max(1) - Qdeg.min(1)
    sSh, sEl, sWr = RSH < rshThr, ANGE < angThr, ANGW < angThr

    # ---- 4) feasibility report
    P('\n================ FEASIBILITY REPORT ================\n')
    nFail = nWarn = 0; lo, hi = qlim[:, 0], qlim[:, 1]
    if failIdx is None:
        P('[PASS] IK solved on all %d samples (max pos err %.1e mm, max ori err %.1e deg)\n', N, posErr.max(), oriErr.max())
    else:
        nFail += 1
        aFail = (p0[ia] + (pe[ia] - p0[ia]) * sFull[failIdx]) * 1e3
        P('[FAIL] IK lost the solution at t = %.2f s (%s = %.1f mm). Only %.1f of the %.1f mm path is possible.\n',
          tFull[failIdx], ternary(xfile, 'x', aN), aFail, s[-1] * L_mm, L_mm)
        rs = np.random.RandomState(1); found = False; lo_s = np.maximum(lo, -180); hi_s = np.minimum(hi, 180)
        for _ in range(40):
            qs = (lo_s + rs.random_sample(6) * (hi_s - lo_s)) * D2R
            qq, nn = ik_dls(qs, pe, Re); qqd = np.degrees(qq)
            if nn < 1e-6 and np.all((qqd >= lo - 1e-6) & (qqd <= hi + 1e-6)):
                found = True; break
        if found:
            P('       End pose IS reachable in another configuration (q = [%s] deg), so this straight line needs a\n',
              ' '.join('%.15g' % v for v in mround(qqd, 1)))
            P('       configuration change through a singularity. Try another start configuration or a shorter move.\n')
        else:
            P('       No IK solution for the end pose from 40 random starts -> end pose is outside the workspace.\n')
    marg = np.minimum(Qdeg - lo[:, None], hi[:, None] - Qdeg)
    mj = marg.min(1); jMin = int(np.argmin(mj)); mMin = mj[jMin]
    if mMin < 0:
        nFail += 1; kv = int(np.argmax((marg < 0).any(0))); jv = int(np.argmax(marg[:, kv] < 0))
        P('[FAIL] J%d leaves its limit [%g, %g] deg at t = %.2f s (q = %.1f deg)\n', jv + 1, lo[jv], hi[jv], t[kv], Qdeg[jv, kv])
    elif mMin < 5:
        nWarn += 1; P('[WARN] J%d comes within %.1f deg of its limit\n', jMin + 1, mMin)
    else:
        P('[PASS] joint limits OK (closest approach %.1f deg, J%d)\n', mMin, jMin + 1)
    kS = int(np.argmin(SIG)); sMin = SIG[kS]; order = np.argsort(-np.abs(VMIN[:, kS]), kind='stable')
    msg = ('sigma_min = %.4f (cond %.1f) at t = %.2f s, %s = %.1f mm; weakest direction mainly J%d and J%d (start sigma_min = %.4f)'
           % (sMin, COND[kS], t[kS], ternary(xfile, 'x', aN), Pmm[ia, kS], order[0] + 1, order[1] + 1, SIG[0]))
    if sMin < sigma_fail:
        nFail += 1; P('[FAIL] singular: %s\n', msg)
    elif sMin < sigma_warn:
        nWarn += 1; P('[WARN] near singular: %s\n', msg)
    else:
        P('[PASS] no singularity: %s\n', msg)
    P('       shoulder: min wrist-centre distance to J1 axis = %.1f mm | elbow: min angle = %.1f deg | wrist: min angle (J4||J6) = %.1f deg\n',
      RSH.min(), ANGE.min(), ANGW.min())
    if np.any(sSh | sEl | sWr):
        nWarn += 1
        P('[WARN] shoulder/elbow/wrist proximity flagged: shoulder %d, elbow %d, wrist %d of %d samples\n',
          int(sSh.sum()), int(sEl.sum()), int(sWr.sum()), N)
    ratio = np.abs(Qd).max(1) / qdlim; jr = int(np.argmax(ratio)); rMax = ratio[jr]; kr = int(np.argmax(np.abs(Qd[jr])))
    if rMax > 1:
        nFail += 1
        P('[FAIL] J%d needs %.1f deg/s (limit %.0f) at t = %.2f s -> reduce vmax_mms to about %.0f mm/s\n',
          jr + 1, abs(Qd[jr, kr]), qdlim[jr], t[kr], 0.9 * S['vmax_mms'] / rMax)
    elif rMax > 0.8:
        nWarn += 1; P('[WARN] J%d reaches %.0f%% of its speed limit\n', jr + 1, 100 * rMax)
    else:
        P('[PASS] joint speeds OK (peak %.1f deg/s on J%d = %.0f%% of limit)\n', abs(Qd[jr, kr]), jr + 1, 100 * rMax)
    dev1, dev2, devO = np.abs(d1).max(), np.abs(d2).max(), dRotS.max()
    l1, l2 = o1N.lower(), o2N.lower()
    if forceAxisOnly:
        if max(dev1, dev2, devO) > 10:
            nWarn += 1; P('[WARN] hold error: max d%s = %.2f um, d%s = %.2f um, orientation = %.2f mdeg\n', l1, dev1, l2, dev2, devO)
        else:
            P('[PASS] %s/%s/orientation held: max d%s = %.3f um, d%s = %.3f um, orientation = %.3f mdeg\n', o1N, o2N, l1, dev1, l2, dev2, devO)
    else:
        P('[INFO] full-pose mode: orientation changes by %.3f deg along the path\n', dRotS[-1] / 1e3)
    if np.abs(RPYdeg[1]).max() > 85:
        nWarn += 1; P('[WARN] |pitch| > 85 deg: roll/yaw readouts become ill-defined (robot motion itself is fine)\n')
    if nFail == 0:
        P('RESULT: motion is feasible (%d warning(s))\n', nWarn)
    else:
        P('RESULT: NOT feasible as requested (%d failure(s), %d warning(s))\n', nFail, nWarn)
    P('\n---- Which joints move? ----\n')
    for j in range(6):
        P('J%d: range %8.3f deg | total sweep %8.3f deg | peak speed %7.2f deg/s -> %s\n', j + 1, rangeJ[j], sweep[j, -1],
          np.abs(Qd[j]).max(), ternary(rangeJ[j] > 0.01, 'MOVES', 'constant'))

    # ---- 5) values every tableStep_s + CSV
    tt = np.unique(np.round(np.concatenate([mcolon(0, tableStep, t[-1]), [t[-1]]]), 9))
    ti = [int(np.flatnonzero(np.abs(t - x) < 1e-7)[0]) for x in tt if np.any(np.abs(t - x) < 1e-7)]
    P('\n=========== VALUES EVERY %.1f s ===========\n', tableStep)
    P(' t[s] |   x[mm]     y[mm]     z[mm] |  roll[deg] pitch[deg]  yaw[deg] |     J1      J2      J3      J4      J5      J6 [deg] | v[mm/s] | sig_min | d%s[um] d%s[um] ori[mdeg]\n', l1, l2)
    for k in ti:
        P('%5.2f | %9.3f %9.3f %9.3f | %10.4f %10.4f %10.4f | %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f | %7.2f | %7.4f | %6.2f %6.2f %8.3f\n',
          t[k], Pmm[:, k], RPYdeg[:, k], Qdeg[:, k], Vee[k], SIG[k], d1[k], d2[k], dRotS[k])
    names = ['t_s', 'x_mm', 'y_mm', 'z_mm', 'roll_deg', 'pitch_deg', 'yaw_deg'] + ['J%d_deg' % j for j in range(1, 7)] + \
            ['speed_mms', 'sigma_min', 'cond', 'd%s_um' % l1, 'd%s_um' % l2, 'rot_dev_mdeg',
             'shoulder_dist_mm', 'elbow_ang_deg', 'wrist_ang_deg']
    csv_path = os.path.join(OUT_DIR, S['csvFile'])
    write_csv(csv_path, names, [t, *Pmm, *RPYdeg, *Qdeg, Vee, SIG, COND, d1, d2, dRotS, RSH, ANGE, ANGW])
    P('\nFull-rate data (%d rows) saved to %s\n', N, csv_path)
    return dict(kind='line', t=t, Q=Q, Qd=np.radians(Qd), p0_mm=p0 * 1e3, held=oth, R0=R0,
                fk_tool_mm=lambda q: (lambda p, R: (p * 1e3, R))(*fk(q)[:2]))


# =============================================================== *_CIRCLE.m
def run_circle(S, src, name):
    DH, tcp = np.asarray(S['DH']), np.asarray(S['tcp'])                  # mm, as in the .m

    def fk(q):
        T = np.eye(4); Pj = np.zeros((3, 7)); Z = np.zeros((3, 7))
        for al, a, off, d, j in DH:
            j = int(j); th = off + (q[j - 1] if j > 0 else 0.0)
            T = T @ dh_step(al, a, th, d)
            if j > 0:
                Pj[:, j - 1] = T[:3, 3]; Z[:, j - 1] = T[:3, 2]
        Pj[:, 6] = T[:3, 3]; Z[:, 6] = T[:3, 2]
        return T, Pj, Z

    def jac(Pj, Z):
        pe = Pj[:, 6]
        return np.vstack([np.column_stack([np.cross(Z[:, i], pe - Pj[:, i]) for i in range(6)]), Z[:, :6]])

    def ik_dls(Td, q0):
        q = q0.copy(); wr, lam = 100.0, 2.0; perr = rerr = math.inf
        for _ in range(300):
            T, Pj, Z = fk(q)
            ep = Td[:3, 3] - T[:3, 3]; er = rotvec(Td[:3, :3] @ T[:3, :3].T)
            perr, rerr = np.linalg.norm(ep), np.linalg.norm(er)
            if perr < 1e-4 and rerr < 1e-7:
                return q, True, perr, rerr
            J = jac(Pj, Z); J[3:] *= wr
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), np.hstack([ep, wr * er]))
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq = dq * 0.3 / n
            q = q + dq
        return q, (perr < 1e-3 and rerr < 1e-6), perr, rerr

    def singmetrics(Pj, Z):
        J = jac(Pj, Z); J[:3] /= 1000
        sv = np.linalg.svd(J, compute_uv=False)
        angW = math.degrees(math.asin(min(1, np.linalg.norm(np.cross(Z[:, 3], Z[:, 5])))))
        u = Pj[:, 2] - Pj[:, 1]; f = Pj[:, 3] - Pj[:, 2]
        u = u - (u @ Z[:, 1]) * Z[:, 1]; f = f - (f @ Z[:, 2]) * Z[:, 2]
        angE = math.degrees(math.asin(min(1, np.linalg.norm(np.cross(u, f)) / (np.linalg.norm(u) * np.linalg.norm(f)))))
        return sv[-1], np.prod(sv), sv[0] / max(sv[-1], np.finfo(float).eps), angW, angE, math.hypot(Pj[0, 4], Pj[1, 4])

    def ik_multistart(Td, qlim, nSeeds):
        rs = np.random.RandomState(5489)          # == MATLAB rng(0) (twister seed 0 -> 5489)
        lo = np.maximum(qlim[:, 0], -180); hi = qlim[:, 1].copy(); hi[hi >= 360] = 180
        best, qbest, found = -math.inf, np.zeros(6), False
        for _ in range(nSeeds):
            qs, ok, _, _ = ik_dls(Td, (lo + rs.random_sample(6) * (hi - lo)) * D2R)
            if not ok:
                continue
            qd = np.degrees(qs)
            if np.any((qd < qlim[:, 0]) | (qd > qlim[:, 1])):
                continue
            _, Pj, Z = fk(qs); sc = singmetrics(Pj, Z)[0]
            if sc > best:
                best, qbest, found = sc, qs, True
        return qbest, found

    general = 'circlePlane' in S
    if general:
        plane = S['circlePlane'].upper()
    elif 'zeros(1,N); cos(phi); sin(phi)' in src:
        plane = 'YZ'
    elif 'cos(phi); sin(phi); zeros(1,N)' in src:
        plane = 'XY'
    else:
        sys.exit(f'{name}: cannot tell the circle plane')
    e1, e2 = {'XY': (np.eye(3)[0], np.eye(3)[1]), 'XZ': (np.eye(3)[0], np.eye(3)[2]), 'YZ': (np.eye(3)[1], np.eye(3)[2])}[plane]
    nrm = np.cross(e1, e2); cax = int(np.flatnonzero(np.abs(nrm) > 0.5)[0]); axn = 'xyz'[cax]
    qlim = np.asarray(S['qlim']); q_ref_deg = np.asarray(S['q_ref_deg'])
    R_mm, dirCCW, phi0, nLaps = S['R_mm'], S['dirCCW'], S['phi0_deg'], S['nLaps']
    dt = S['dt']

    Lpath = 2 * math.pi * R_mm * nLaps
    T, sfun = make_profile(Lpath, S['profile'], S['vmax'], S['amax'], S['Tq'])
    t = mcolon(0, dt, T)
    if t[-1] < T:
        t = np.append(t, T)
    N = len(t); s = sfun(t); phi = phi0 * D2R + dirCCW * 2 * math.pi * nLaps * s
    if S['refMode'].lower() == 'joints':
        Tref = fk(q_ref_deg * D2R)[0]
        C_mm = Tref[:3, 3] + Tref[:3, :3] @ tcp; R0 = Tref[:3, :3]
    else:
        C_mm = np.asarray(S['C_mm']); R0 = np.asarray(S['R0'])
    C = C_mm
    pt = C[:, None] + R_mm * (np.outer(e1, np.cos(phi)) + np.outer(e2, np.sin(phi)))
    Rt = [rodrigues(nrm * (ph - phi0 * D2R)) @ R0 if S['orientMode'].lower() == 'tangent' else R0 for ph in phi]

    def Tfl(k):
        M = np.eye(4); M[:3, :3] = Rt[k]; M[:3, 3] = pt[:, k] - Rt[k] @ tcp
        return M
    if S['refMode'].lower() == 'joints':
        q0 = q_ref_deg * D2R
    else:
        q0, found = ik_multistart(Tfl(0), qlim, 80)
        if not found:
            sys.exit('Start point not reachable - change centre / radius / orientation.')
    q = np.zeros((6, N)); okIK = np.zeros(N, bool); perr = np.zeros(N); rerr = np.zeros(N); qprev = q0
    for k in range(N):
        q[:, k], okIK[k], perr[k], rerr[k] = ik_dls(Tfl(k), qprev); qprev = q[:, k]
    if not okIK.all():
        P('Warning: IK did not converge on %d of %d samples (near/outside workspace).\n', int((~okIK).sum()), N)
    qdeg = np.degrees(q)
    inLim = np.all((qdeg >= qlim[:, [0]] - 1e-6) & (qdeg <= qlim[:, [1]] + 1e-6), axis=0)
    if not inLim.all():
        P('Warning: Joint limits violated on %d samples.\n', int((~inLim).sum()))

    tcpPos = np.zeros((3, N)); rpy = np.zeros((3, N)); M6 = np.zeros((6, N))
    for k in range(N):
        Tk, Pj, Z = fk(q[:, k]); Rk = Tk[:3, :3]
        tcpPos[:, k] = Tk[:3, 3] + Rk @ tcp
        rpy[:, k] = [math.atan2(Rk[2, 1], Rk[2, 2]), math.atan2(-Rk[2, 0], math.hypot(Rk[2, 1], Rk[2, 2])), math.atan2(Rk[1, 0], Rk[0, 0])]
        M6[:, k] = singmetrics(Pj, Z)
    smin, wman, cnd, angW, angE, rsh = M6
    rpy = np.degrees(np.unwrap(rpy, axis=1))
    rpy -= 360 * np.floor((rpy.mean(1) + 180) / 360)[:, None]
    v = mgradient(tcpPos, t); spd = np.linalg.norm(v, axis=0); qd = mgradient(qdeg, t)
    sweep = np.cumsum(np.hstack([np.zeros((6, 1)), np.abs(np.diff(qdeg, axis=1))]), axis=1)
    sSh, sEl, sWr, sSi = rsh < S['rshThr'], angE < S['angThr'], angW < S['angThr'], smin < S['sminThr']
    isSing = sSh | sEl | sWr | sSi

    if general:
        P('\n=== JAKA ZU5 circle: R = %.0f mm, centre = [%.0f %.0f %.0f] mm, T = %.2f s ===\n', R_mm, C_mm, T)
        P('Circle plane %s (%s const) | %s deviation of TCP: %.2e mm | max pos err IK: %.2e mm | max rot err IK: %.2e rad\n',
          plane, axn.upper(), axn.upper(), np.abs(tcpPos[cax] - C[cax]).max(), perr.max(), rerr.max())
    else:
        P('\n=== JAKA ZU5 circle%s: R = %.0f mm, centre = [%.0f %.0f %.0f] mm, T = %.2f s ===\n',
          ternary(plane == 'YZ', ' (YZ plane)', ''), R_mm, C_mm, T)
        P('%s deviation of TCP: %.2e mm | max pos err IK: %.2e mm | max rot err IK: %.2e rad\n',
          axn.upper(), np.abs(tcpPos[cax] - C[cax]).max(), perr.max(), rerr.max())
    P('Tool speed: peak %.1f mm/s, mean %.1f mm/s\n', spd.max(), spd.mean())
    P('\n%-4s %9s %9s %9s %9s %11s %10s  %s\n', 'J', 'start', 'min', 'max', 'range', 'totalSweep', 'peak deg/s', 'rotating?')
    for i in range(6):
        rg = qdeg[i].max() - qdeg[i].min()
        P('J%-3d %9.2f %9.2f %9.2f %9.2f %11.2f %10.2f  %s\n', i + 1, qdeg[i, 0], qdeg[i].min(), qdeg[i].max(), rg,
          sweep[i, -1], np.abs(qd[i]).max(), ternary(rg > 0.5, 'YES', 'no'))
    ism = int(np.argmin(smin))
    P('\nSingularity (min value, flagged samples):\n')
    P('  Shoulder: min wrist-centre distance to J1 axis = %6.1f mm  | flagged %d of %d\n', rsh.min(), int(sSh.sum()), N)
    P('  Elbow   : min elbow angle                      = %6.1f deg | flagged %d of %d\n', angE.min(), int(sEl.sum()), N)
    P('  Wrist   : min wrist angle (J4||J6)             = %6.1f deg | flagged %d of %d\n', angW.min(), int(sWr.sum()), N)
    P('  Jacobian: min sigma_min = %.4f at t = %.2f s                | flagged %d of %d\n', smin[ism], t[ism], int(sSi.sum()), N)
    P('Samples flagged near-singular (any): %d of %d (%.1f %%)\n', int(isSing.sum()), N, 100 * isSing.mean())

    m = re.search(r"writetable\(tbl,\s*'([^']+)'\)", src)
    csv_name = S.get('csvName') or (m.group(1) if m else name.lower() + '_data.csv')
    names = ['t', 'x', 'y', 'z', 'roll', 'pitch', 'yaw', 'speed'] + ['q%d' % i for i in range(1, 7)] + \
            ['dq%d' % i for i in range(1, 7)] + ['sigma_min', 'manip', 'cond', 'shoulder_dist', 'elbow_ang', 'wrist_ang']
    csv_path = os.path.join(OUT_DIR, csv_name)
    write_csv(csv_path, names, [t, *tcpPos, *rpy, spd, *qdeg, *qd, smin, wman, cnd, rsh, angE, angW])
    P('\nCSV saved: %s  (%d rows, %d columns)\n', csv_path, N, len(names))

    def fk_tool_mm(qq):
        Tk = fk(qq)[0]
        return Tk[:3, 3] + Tk[:3, :3] @ tcp, Tk[:3, :3]
    return dict(kind='circle', t=t, Q=q, Qd=np.radians(qd), C=C, e1=e1, e2=e2, cax=cax, R_mm=R_mm,
                fk_tool_mm=fk_tool_mm)


# =============================================================== RViz playback
def play_in_rviz(res, name):
    import rclpy
    from builtin_interfaces.msg import Duration
    from moveit_msgs.srv import GetStateValidity
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    sys.path.insert(0, HERE)
    import rviz_axis_check as rac

    t, Q, Qd = res['t'], res['Q'], res['Qd']
    rclpy.init()
    node = rac.AxisCheck()
    try:
        node.wait_for(lambda: node.urdf is not None and node.js is not None, 15, '/robot_description and /joint_states')
        try:                                          # ROS discovery of node names can lag the topics
            node.wait_for(lambda: 'controller_manager' in [n for n, _ in node.get_node_names_and_namespaces()],
                          10, 'controller_manager discovery')
        except RuntimeError:
            pass
        rac.ensure_simulation(node)
        chain = rac.UrdfChain(node.urdf, rac.BASE, rac.TOOL)
        q_of = lambda k: dict(zip(rac.ARM_JOINTS, Q[:, k]))
        P('\n================ RVIZ PLAYBACK (MoveIt mock arm, URDF tool_tip) ================\n')

        # model: URDF FK of the .m joints vs the .m FK
        dp = do = 0.0
        for k in range(Q.shape[1]):
            Tu = chain.fk(q_of(k))[0]; pm, Rm = res['fk_tool_mm'](Q[:, k])
            dp = max(dp, np.linalg.norm(Tu[:3, 3] * 1000 - pm))
            do = max(do, math.degrees(rac.rot_angle(Tu[:3, :3].T @ Rm)) * 1000)
        P('Model check : URDF tool_tip FK of the .m joints vs the .m FK: max %.4f mm, %.3f mdeg\n', dp, do)
        P('              (executed errors below are measured in the URDF model, so this offset is not in them)\n')

        # joint limits of the URDF (what MoveIt / the controller enforce)
        bad = []
        for i, j in enumerate(rac.ARM_JOINTS):
            lo, hi = chain.limits[j]
            if Q[i].min() < lo - 1e-9 or Q[i].max() > hi + 1e-9:
                bad.append('%s %.1f..%.1f deg (URDF %.0f..%.0f)' % (j, math.degrees(Q[i].min()), math.degrees(Q[i].max()),
                                                                     math.degrees(lo), math.degrees(hi)))
        if bad:
            P('[FAIL] URDF joint limits: %s -> not played in RViz\n', '; '.join(bad))
            return
        P('[PASS] all samples inside the URDF joint limits\n')

        # collisions (MoveIt planning scene: cell objects from the URDF)
        val = node.create_client(GetStateValidity, '/check_state_validity')
        node.wait_for(lambda: val.service_is_ready(), 10, '/check_state_validity')
        hits, pairs = [], set()
        for k in range(Q.shape[1]):
            req = GetStateValidity.Request(); req.group_name = 'jaka_zu5'
            req.robot_state.joint_state.name = rac.ARM_JOINTS
            req.robot_state.joint_state.position = [float(v) for v in Q[:, k]]
            r = node.spin_future(val.call_async(req), 10, 'state validity')
            if not r.valid:
                hits.append(k); pairs |= {tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in r.contacts}
        if hits:
            P('[FAIL] collision on %d of %d samples, first at t = %.2f s: %s\n', len(hits), Q.shape[1], t[hits[0]],
              ', '.join('%s<->%s' % p for p in sorted(pairs)) or 'contact details not reported')
        else:
            P('[PASS] no collision on any of the %d samples (MoveIt /check_state_validity)\n', Q.shape[1])

        # move to the start, then play the .m trajectory as it is
        tr = JointTrajectory(); tr.joint_names = rac.ARM_JOINTS
        travel = max(abs(Q[i, 0] - node.js[j]) for i, j in enumerate(rac.ARM_JOINTS)); dur = max(3.0, travel / 0.5)
        pt = JointTrajectoryPoint(); pt.positions = [float(v) for v in Q[:, 0]]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9)); tr.points = [pt]
        node.wait_for(lambda: node.jtc.server_is_ready(), 10, 'jaka_zu5_controller action server')
        node.run_jtc(tr, dur + 15); time.sleep(0.5)
        out = JointTrajectory(); out.joint_names = rac.ARM_JOINTS
        for k in range(Q.shape[1]):
            pt = JointTrajectoryPoint(); pt.positions = [float(v) for v in Q[:, k]]
            pt.velocities = [0.0] * 6 if k in (0, Q.shape[1] - 1) else [float(v) for v in Qd[:, k]]
            tk = t[k] + 0.05
            pt.time_from_start = Duration(sec=int(tk), nanosec=int((tk % 1) * 1e9)); out.points.append(pt)
        print('Playing the .m trajectory on the MOCK arm: %.2f s (watch RViz) ...' % t[-1], flush=True)
        node.recording = []; node.run_jtc(out, t[-1] + 20)
        rec, node.recording = node.recording, None

        # score what the mock arm did, from /joint_states + URDF FK
        tm = np.array([r[0] for r in rec]); qe = np.array([[r[1][j] for j in rac.ARM_JOINTS] for r in rec])
        moving = np.flatnonzero(np.abs(qe - qe[0]).max(1) > 1e-6)
        k0 = max(0, moving[0] - 1) if len(moving) else 0
        tm, qe = tm[k0:] - tm[k0], qe[k0:]
        Tref = chain.fk(q_of(0))[0]; Rref = Tref[:3, :3]
        shift = Tref[:3, 3] * 1000 - res['fk_tool_mm'](Q[:, 0])[0]   # URDF vs .m model (~12 um), not tracking
        p0_ref = Tref[:3, 3] * 1000; C_ref = res['C'] + shift if res['kind'] == 'circle' else None
        rows = []
        for ti_, qq in zip(tm, qe):
            Tq = chain.fk(dict(zip(rac.ARM_JOINTS, qq)))[0]; p = Tq[:3, 3] * 1000
            ori = math.degrees(rac.rot_angle(Rref.T @ Tq[:3, :3])) * 1000
            if res['kind'] == 'line':
                h = res['held']; dev = [(p[h[0]] - p0_ref[h[0]]) * 1000, (p[h[1]] - p0_ref[h[1]]) * 1000]
            else:
                d = p - C_ref; inpl = np.array([d @ res['e1'], d @ res['e2']])
                dev = [(np.linalg.norm(inpl) - res['R_mm']) * 1000, d[res['cax']] * 1000]
            rows.append([ti_, *np.degrees(qq), *p, *np.degrees(R2rpy(Tq[:3, :3])), *dev, ori])
        rows = np.array(rows)
        if res['kind'] == 'line':
            l1, l2 = 'xyz'[res['held'][0]], 'xyz'[res['held'][1]]
            dn = ['d%s_um' % l1, 'd%s_um' % l2]
            P('[%s] executed (/joint_states, %d samples, %.2f s): max d%s = %.3f um, d%s = %.3f um, orientation = %.3f mdeg\n',
              ternary(np.abs(rows[:, 13:16]).max() <= 10, 'PASS', 'WARN'), len(rows), rows[-1, 0],
              l1, np.abs(rows[:, 13]).max(), l2, np.abs(rows[:, 14]).max(), rows[:, 15].max())
        else:
            dn = ['radial_um', 'd%s_um' % 'xyz'[res['cax']]]
            P('[%s] executed (/joint_states, %d samples, %.2f s): max radius error = %.3f um, d%s = %.3f um, orientation = %.3f mdeg\n',
              ternary(np.abs(rows[:, 13:16]).max() <= 10, 'PASS', 'WARN'), len(rows), rows[-1, 0],
              np.abs(rows[:, 13]).max(), 'xyz'[res['cax']], np.abs(rows[:, 14]).max(), rows[:, 15].max())
        names = ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'roll_deg', 'pitch_deg', 'yaw_deg'] + dn + ['ori_dev_mdeg']
        path = os.path.join(OUT_DIR, name + '_rviz_executed.csv')
        write_csv(path, names, list(rows.T))
        P('\n---- executed on the mock arm, every 1.0 s ----\n')
        P(' t[s] |   x[mm]     y[mm]     z[mm] |     J1      J2      J3      J4      J5      J6 [deg] | %10s %10s ori[mdeg]\n', dn[0][:-3] + '[um]', dn[1][:-3] + '[um]')
        for tq in np.append(np.arange(0, rows[-1, 0], 1.0), rows[-1, 0]):
            k = int(np.argmin(np.abs(rows[:, 0] - tq))); r = rows[k]
            P('%5.2f | %9.3f %9.3f %9.3f | %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f | %10.3f %10.3f %8.3f\n',
              r[0], r[7:10], r[1:7], r[13], r[14], r[15])
        P('\nExecuted data (%d rows) saved to %s\n', len(rows), path)
    finally:
        node.destroy_node(); rclpy.shutdown()


# =============================================================== Jaka_zu5_fk_validate*.m
def run_fkval(S, name):
    """The fk_validate .m: FK of the entered joints vs the real controller pose (same maths, same printout)."""
    DH, tcp = np.asarray(S['DH']), np.asarray(S['tcp'], float).ravel()
    lim = np.asarray(S['limits_deg'], float)
    q_real = np.asarray(S['q_real_deg'], float).ravel()
    use_ik = bool(S.get('useIK', False)) and 'q_ik_deg' in S
    q_deg = np.asarray(S['q_ik_deg'], float).ravel() if use_ik else q_real
    src = 'IK joint angles' if use_ik else 'REAL joint angles'

    def fk_mm(qd):                                       # the .m fkine_points: base -> TCP, mm
        T = np.eye(4); q = np.radians(qd)
        for al, a, off, d, j in DH:
            j = int(j); T = T @ dh_step(al, a, off + (q[j - 1] if j > 0 else 0.0), d)
        R = T[:3, :3]
        return T[:3, 3] + R @ tcp, R

    for j in range(6):
        if q_deg[j] < lim[j, 0] or q_deg[j] > lim[j, 1]:
            P('WARNING: J%d = %.2f deg is outside limits [%d, %d].\n', j + 1, q_deg[j], lim[j, 0], lim[j, 1])
    p_fk, R_fk = fk_mm(q_deg)
    rpy_fk = np.degrees(R2rpy(R_fk))
    p_real = np.asarray(S['p_real'], float).ravel(); rpy_real = np.asarray(S['rpy_real_deg'], float).ravel()
    R_real = rpy2R(np.radians(rpy_real))
    e_p = p_real - p_fk
    e_rpy = (rpy_real - rpy_fk + 180) % 360 - 180
    ang = math.degrees(np.linalg.norm(rotvec(R_fk.T @ R_real)))

    P('\n============================================================\n')
    P('FK VALIDATION vs REAL ROBOT   (error = Real - FK)\nFK computed from: %s\n', src)
    P('============================================================\n')
    P('Joint angles used (deg): ' + '%9.3f' * 6 + '\n', q_deg)
    P('TCP in flange frame (mm): [%.3f %.3f %.3f]\n', tcp)
    P('DH J4 y-offset row: %.5f mm (URDF -0.01185 mm)\n', next((r[1] for r in DH if r[4] == 0 and 0 < abs(r[1]) < 1), float('nan')))
    if use_ik:
        P('\n--- JOINT ANGLES (deg): Real vs IK ---\n')
        for j in range(6):
            P('J%-5d %12.3f %12.3f %12.3f\n', j + 1, q_real[j], q_deg[j], (q_real[j] - q_deg[j] + 180) % 360 - 180)
    P('\n--- POSITION (mm) ---\n            Real        FK(computed)     Error (Real-FK)\n')
    for i, l in enumerate('XYZ'):
        P('  %s  %12.3f  %12.3f  %12.3f\n', l, p_real[i], p_fk[i], e_p[i])
    P('  Position error norm |e_p| = %.3f mm\n', np.linalg.norm(e_p))
    P('\n--- ORIENTATION (deg, RPY) ---\n            Real        FK(computed)     Error (Real-FK)\n')
    for i, l in enumerate(['Rx', 'Ry', 'Rz']):
        P('  %s  %12.3f  %12.3f  %12.3f\n', l, rpy_real[i], rpy_fk[i], e_rpy[i])
    P('  Rotation error angle (geodesic) = %.4f deg\n', ang)
    return dict(kind='pose', q_deg=q_deg, p_fk=p_fk, R_fk=R_fk, p_real=p_real, R_real=R_real, rpy_real=rpy_real,
                lim=lim, e_pn=np.linalg.norm(e_p), ang=ang)


def play_fkval_in_rviz(res, name):
    """Move the mock arm to the .m joints, read back /joint_states, URDF FK of those = what RViz shows."""
    import rclpy
    from builtin_interfaces.msg import Duration
    from moveit_msgs.srv import GetStateValidity
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    sys.path.insert(0, HERE)
    import rviz_axis_check as rac

    q = np.radians(res['q_deg'])
    rclpy.init()
    node = rac.AxisCheck()
    try:
        node.wait_for(lambda: node.urdf is not None and node.js is not None, 15, '/robot_description and /joint_states')
        try:
            node.wait_for(lambda: 'controller_manager' in [n for n, _ in node.get_node_names_and_namespaces()],
                          10, 'controller_manager discovery')
        except RuntimeError:
            pass
        rac.ensure_simulation(node)
        chain = rac.UrdfChain(node.urdf, rac.BASE, rac.TOOL)
        P('\n================ RVIZ (MoveIt mock arm, URDF tool_tip) ================\n')
        bad = []
        for i, j in enumerate(rac.ARM_JOINTS):
            lo, hi = chain.limits[j]
            if not lo - 1e-9 <= q[i] <= hi + 1e-9:
                bad.append('%s %.2f deg (URDF %.1f..%.1f)' % (j, math.degrees(q[i]), math.degrees(lo), math.degrees(hi)))
        if bad:
            P('[FAIL] URDF joint limits: %s -> not moved in RViz\n', '; '.join(bad))
            return
        P('[PASS] joints inside the URDF limits\n')
        for i in range(6):                                   # .m limits vs URDF limits (only the warning range)
            lo, hi = chain.limits[rac.ARM_JOINTS[i]]
            if res['lim'][i, 0] < math.degrees(lo) - 0.5 or res['lim'][i, 1] > math.degrees(hi) + 0.5:
                P('[NOTE] .m limits J%d [%g, %g] are wider than the URDF [%.1f, %.1f]\n', i + 1, res['lim'][i, 0],
                  res['lim'][i, 1], math.degrees(lo), math.degrees(hi))
        val = node.create_client(GetStateValidity, '/check_state_validity')
        node.wait_for(lambda: val.service_is_ready(), 10, '/check_state_validity')
        req = GetStateValidity.Request(); req.group_name = 'jaka_zu5'
        req.robot_state.joint_state.name = rac.ARM_JOINTS
        req.robot_state.joint_state.position = [float(v) for v in q]
        r = node.spin_future(val.call_async(req), 10, 'state validity')
        if r.valid:
            P('[PASS] no collision at this pose (MoveIt /check_state_validity)\n')
        else:
            P('[WARN] MoveIt reports a collision at this pose: %s (mock arm only, moved anyway)\n',
              ', '.join(sorted({'%s<->%s' % tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in r.contacts})) or 'no details')
        tr = JointTrajectory(); tr.joint_names = rac.ARM_JOINTS
        travel = max(abs(q[i] - node.js[j]) for i, j in enumerate(rac.ARM_JOINTS)); dur = max(3.0, travel / 0.5)
        pt = JointTrajectoryPoint(); pt.positions = [float(v) for v in q]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9)); tr.points = [pt]
        node.wait_for(lambda: node.jtc.server_is_ready(), 10, 'jaka_zu5_controller action server')
        print('Moving the MOCK arm to the .m joints (%.1f s, watch RViz) ...' % dur, flush=True)
        node.run_jtc(tr, dur + 15); time.sleep(1.0)
        node.wait_for(lambda: node.js is not None, 5, '/joint_states')
        qe = np.array([node.js[j] for j in rac.ARM_JOINTS])
        Tu = chain.fk(dict(zip(rac.ARM_JOINTS, qe)))[0]
        p_u, R_u = Tu[:3, 3] * 1000, Tu[:3, :3]
        dq = np.degrees(qe - q)
        P('Mock arm reached (/joint_states, deg): ' + '%9.3f' * 6 + '   (max |diff| to the .m joints %.5f deg)\n',
          np.degrees(qe), np.abs(dq).max())
        rows = [('.m FK (DH table)', res['p_fk'], res['R_fk']), ('RViz URDF tool_tip', p_u, R_u),
                ('Real controller', res['p_real'], res['R_real'])]
        P('\n%-20s %10s %10s %10s %10s %10s %10s\n', 'pose', 'x[mm]', 'y[mm]', 'z[mm]', 'Rx[deg]', 'Ry[deg]', 'Rz[deg]')
        for lab, p, R in rows:
            rp = np.degrees(R2rpy(R))
            P('%-20s %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f\n', lab, p, rp)
        d_mu = np.linalg.norm(p_u - res['p_fk']) * 1000; o_mu = math.degrees(rac.rot_angle(R_u.T @ res['R_fk'])) * 1000
        d_ru = np.linalg.norm(res['p_real'] - p_u); o_ru = math.degrees(rac.rot_angle(R_u.T @ res['R_real']))
        P('\n[%s] .m DH vs RViz URDF : %.3f um, %.4f mdeg\n', ternary(d_mu < 1 and o_mu < 0.01, 'PASS', 'FAIL'), d_mu, o_mu)
        P('[INFO] real vs RViz URDF : %.3f mm, %.4f deg   (real vs .m: %.3f mm, %.4f deg)\n', d_ru, o_ru, res['e_pn'], res['ang'])
        path = os.path.join(OUT_DIR, name + '_rviz_pose.csv')
        names = ['source', 'J1_deg', 'J2_deg', 'J3_deg', 'J4_deg', 'J5_deg', 'J6_deg', 'x_mm', 'y_mm', 'z_mm', 'Rx_deg', 'Ry_deg', 'Rz_deg']
        with open(path, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(names)
            for (lab, p, R), qq in zip(rows, [res['q_deg'], np.degrees(qe), [float('nan')] * 6]):
                w.writerow([lab] + ['%.6f' % v for v in [*qq, *p, *np.degrees(R2rpy(R))]])
        P('Saved %s\n', path)
        res['rviz'] = dict(d_mu_um=d_mu, o_mu_mdeg=o_mu, d_ru_mm=d_ru, o_ru_deg=o_ru)
    finally:
        node.destroy_node(); rclpy.shutdown()


# =============================================================== main
class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, x):
        for f in self.f:
            f.write(x)

    def flush(self):
        for f in self.f:
            f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mfiles', nargs='+', help='X_MOVEMENT.m, XY_CIRCLE.m, ...')
    ap.add_argument('--no-rviz', action='store_true', help='only run the .m maths, do not play it in RViz')
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    for mf in a.mfiles:
        name = os.path.splitext(os.path.basename(mf))[0]
        S, src = read_m(mf)
        report = open(os.path.join(OUT_DIR, name + '_report.txt'), 'w')
        out0 = sys.stdout; sys.stdout = Tee(out0, report)
        try:
            print('################ %s  (maths from %s, played in RViz) ################' % (name, os.path.basename(mf)))
            if 'q_real_deg' in S:                       # Jaka_zu5_fk_validate*.m: one pose, no path
                res = run_fkval(S, name)
                if not a.no_rviz:
                    play_fkval_in_rviz(res, name)
                continue
            res = run_line(S, name) if ('moveAxis' in S or 'forceXonly' in S) else run_circle(S, src, name)
            if not a.no_rviz:
                play_in_rviz(res, name)
        finally:
            sys.stdout = out0; report.close()


if __name__ == '__main__':
    main()
