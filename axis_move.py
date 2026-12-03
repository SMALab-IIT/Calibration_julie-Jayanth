#!/usr/bin/env python3
"""axis_move.py — move the tool along ONE axis (X, Y or Z) from any pose, other two axes
and the orientation held, and report how far the arm really moved.

You give (SETTINGS below, or the command line):
  - the pose shown in the controller app: J1..J6 [deg], and x y z rx ry rz [mm, deg]
  - the move, for example X +100 mm from that pose (or --axis X --end <value> for an end value)

Model: the complete URDF, read from /robot_description (the same one MoveIt plans with), with
its values as they are: -1.185E-05 m (-0.012 mm) Y offset at joint_4, 1.5708 in the rotations
(not exactly pi/2), tool_tip = Link_6 + [-10.687 1.676 153.578] mm (gripper CLOSED).

Method (a test of the model, the controller never does its own linear move):
  1. start, once: IK seeded with the real joints, solved to the real app pose. Result q0 = the real
     joints + a small correction that absorbs the model error (FK of the real joints vs the app pose).
  2. every later sample: the next point on the straight line from the app pose. IK is seeded with the
     previous sample, so it stays in the same elbow / wrist configuration, and stops if it loses the path.
  3. the model always hits the target, so the model error ends up inside the joint angles:
         FK_model(q_model) = target (forced)      FK_real(q_model) = ? (the test)
  4. only q_model goes to the arm: a slow ramp to q0 (the real pose shifts slightly here), a short
     hold, then the line. Joints read during the move only drive the safety stops, never the path.
  5. the end pose from the app is compared with the desired end pose against --pass-mm / --pass-deg,
     chosen before the run. The start FK error is a first estimate of the end error to expect.
     Repeat the run: a repeatable offset is model error, one that changes is robot or servo noise.

Checks every sample before anything moves. Any FAIL = no motion:
  - IK solved on the whole path (and how far the path gets if it does not)
  - URDF joint limits, WARN within 5 deg
  - joint speed against MoveIt's joint_limits.yaml (90 deg/s) and the URDF (180 deg/s), tool speed
  - singularity: sigma_min like the .m files, plus shoulder / elbow / wrist distance
  - collisions: self and cell objects, MoveIt /check_state_validity

RViz first (mock arm, refuses if real-robot nodes are running; moves the mock arm to the start):
    ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true
    python3 axis_move.py
    python3 axis_move.py --joints <J1..J6> --pose <x y z rx ry rz> --move X +100

A full CIRCLE in one continuous move (start point -> once round -> back to the start point, no stop on the way):
    python3 axis_move.py --joints <J1..J6> --pose <x y z rx ry rz> --circle XY 100 --centre <x y z rx ry rz> --dir ccw
  The circle is p(phi) = C + R (e1 cos phi + e2 sin phi), planes XY / XZ / YZ as in XY/XZ/YZ_CIRCLE.m, the orientation
  of --centre held. The WHOLE path is solved by IK first (every 24 ms sample), checked like a line move (limits, joint
  and tool speed, singularity, collisions, deviation from the circle), then sent to the controller as ONE trajectory:
  min-jerk ramp to the first point, a short hold, then the trapezoid / quintic profile round the circle. The app is only
  read at the start and at the end; a full lap must bring the tool back to where it started.
    --phi0 start angle [deg], --laps number of laps, --vmax / --amax / --profile / --tend as for a line move.

Real arm, only when moveit_server is running (RViz shows the same motion from /joint_states):
    python3 axis_move.py --real --joints <J1..J6> --pose <x y z rx ry rz> --move X +100
    - dry run first: add --check-only (or DRY_RUN = True), it plans and checks without moving
    - never moves the arm to the start: jog it there first, the joints must match within 0.5 deg
    - seeds q0 from the joints the controller reports, refuses a correction above 1 deg
    - if every check passes: ghost in RViz, 3 s to press Ctrl-C, then it moves by itself
    - Ctrl-C, a stall, or the tool leaving the line by 5 mm cancels the move
    - afterwards asks for the pose in the controller app, says REACHED or NOT REACHED

Outputs: axis_move_results/<time>_<axis>_<rviz|real>/  report.txt, planned.csv, executed.csv

What it can not tell you: joints come from the controller's encoders and the URDF, so this says
what the controller believes. The true tool position needs an external measurement (dial gauge).
The collision check only knows the objects in MoveIt's scene, with no safety margin.
"""
import argparse
import csv
import datetime
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.executors import ExternalShutdownException
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from moveit_msgs.srv import GetPlanningScene, GetStateValidity
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m_in_rviz as m
import jaka_status_reader as jsr
import rviz_axis_check as rac
from ergo_agent.motion_watch import (CONTROLLER_ACTION, GRACE_S, HARD_EXTRA_S, REACH_TOL_RAD, STILL_EPS_RAD, STILL_S,
                                     _cancel_all, _SignalCatcher, stall_sentence)

# =============================================================== SETTINGS (edit here)
START_JOINTS_DEG = [-241.525, 32.674, 73.671, 66.636, 68.484, 90.985]         # J1..J6 from the controller app
START_POSE_APP = [-263.034, 443.503, 799.764, -166.283, 83.279, -69.381]      # x y z [mm] rx ry rz [deg] from the app
MOVE_AXIS = 'X'                 # X, Y or Z
MOVE_MM = 100.0                 # how far along that axis from the start pose [mm], + or -
PREVIEW_S = 3.0                 # ghost in RViz, time to press Ctrl-C before the move starts
PROFILE = 'trapezoid'           # trapezoid or quintic
VMAX_MMS = 50.0                 # trapezoid cruise speed [mm/s]
AMAX_MMS2 = 100.0               # trapezoid acceleration [mm/s^2]
T_END_S = 6.0                   # quintic duration [s]
DRY_RUN = False                 # True = plan and check only, nothing moves (same as --check-only)
PASS_MM = 0.5                   # REACHED if the end position is within this [mm]. Choose before the test
PASS_DEG = 0.1                  # and the end orientation within this [deg]

# ---- limits
SIGMA_WARN, SIGMA_FAIL = 0.05, 0.01          # sigma_min(J), same as the .m files
ANG_THR_DEG, SHOULDER_THR_MM = 8.0, 30.0     # wrist / elbow angle, wrist centre to J1 axis, same as the .m files
LIMIT_MARGIN_DEG = 5.0                       # WARN this close to a URDF joint limit
TOOL_MAX_MMS = 1000.0                        # tool speed limit (operator)
REAL_MAX_MMS = 100.0                         # tool speed cap on the real arm, for the first tests (default of --real-cap-mms)
REAL_CAP_CEIL_MMS = 150.0                    # --real-cap-mms can not be set above this
# The real driver filters every servo_j point: moveit_server.cpp calls robot.servo_move_use_joint_LPF(0.5) at start-up, a
# 1st-order joint low-pass at 0.5 Hz (time constant 1/(2 pi 0.5) = 0.32 s). Fitted on the 23 Nov Exp 3 XY log: fc 0.5 Hz,
# rms 0.12 deg (no filter: 0.40). It makes the arm lag ~0.3 s and cut INSIDE curves: radius short by
# R(1 - 1/sqrt(1 + (v tau / R)^2)) = 1.2 / 2.7 / 4.7 / 9.7 mm at 50 / 75 / 100 / 150 mm/s on R 100 (measured 1.1 / 2.5 / 3.5-4.3),
# so every Exp 3 circle crossed the 5 mm off-path limit and was cancelled. --lpf-comp HZ sends q + tau dq/dt instead of q
# (the exact inverse of that filter for a smooth path), so the FILTERED arm follows q. Offline on the 23 Nov commands:
# radius error 4.3 mm -> 0.01 mm (0.5 mm if playback is 24.8 ms, not 24). The driver is not changed.
SERVO_LPF_HZ = 0.5
LPF_COMP_HZ = 0.0                            # set from --lpf-comp in run() (real arm only)
IK_TOL = 1e-8                                # m, rad
APP_WARN_MM, APP_FAIL_MM = 1.0, 5.0          # app pose vs URDF FK of the app joints
APP_FAIL_DEG = 1.0
REAL_JOINT_TOL_DEG = 0.5                     # real arm vs typed joints
ABORT_OFF_LINE_MM = 5.0                      # cancel the move if a held axis is this far off
Q0_MAX_DEG = 1.0                             # refuse a larger correction: wrong TCP, or close to a singularity
RAMP_DEGS, RAMP_MIN_S, HOLD_S = 1.0, 1.0, 0.5  # ramp to q0: average deg/s, shortest time, hold before the line
PLANES = {'XY': ([1, 0, 0], [0, 1, 0]), 'XZ': ([1, 0, 0], [0, 0, 1]), 'YZ': ([0, 1, 0], [0, 0, 1])}   # e1, e2 as in the *_CIRCLE.m
GOTO_DEGS = 10.0                             # --goto: peak joint speed [deg/s], keeps the tool near 50 mm/s
# moveit_server: step_num = int(dt / 0.008), each step 8 ms. dt 0.024 can truncate to 2 steps (16 ms) from
# float rounding, so the real stamps are 0.0256 apart (always 3 steps) and the arm plays one point per 24 ms.
DT_S = 0.024
# Real arm: moveit_server sends the whole trajectory to the controller first (servo_j per point, ~8.2-8.4 ms each,
# measured on the 15 Nov circle and the 16 Nov line) while the controller plays one point every 24 ms. During that
# sending /joint_states is silent (its publisher uses try_lock and loses). The pre-motion hold is made long enough that
# the sending is over before the motion starts, so the whole experimental motion is measured. Conservative values:
STREAM_S_PER_POINT = 0.0095                  # sending time per point [s] (measured 8.2-8.4 ms)
STREAM_MARGIN_S = 0.5                        # extra feedback margin before the motion starts [s]
# moveit_server calls a goal done as soon as the arm is within 0.2 deg of the LAST point on every joint (polled every
# 0.5 s once all points are sent) and then switches servo mode off, dropping the points not played yet:
#  - a full circle's last point is where the arm waits before it starts: the 17 Nov XZ circle was ended before it began;
#  - a line can be cut short near its end: 16 Nov X line stopped ~0.18 % of every joint's travel early (0.155 mm in X).
# So on the real arm every EXPERIMENTAL move ends with end_tail(): rest END_REST_S at the true end (all points played,
# the experiment's settling), then a J6 turn of END_EXIT_J6_DEG = the new last point, where an early stop is harmless.
# turn_j6_back() then returns J6 in a separate move whose sending ends only after the arm has arrived.
END_EXIT_J6_DEG = 0.5                        # J6 turn after the motion (tool moves ~0.09 mm), turned back afterwards
END_EXIT_S = 0.5                             # duration of that turn
END_REST_S = 1.0                             # settled rest at the true end before it (after the arm has caught up)
END_LAG_S = 0.8                              # the arm trails the command at the end (17 Nov circle: ~0.6 s) ...
END_LAG_S_PER_POINT = 0.0025                 # ... plus ~1.5 ms per point played (playback 24-26.5 ms, not 24): conservative
FORCE_END_TAIL = os.environ.get('AXIS_MOVE_FORCE_END_TAIL') == '1'     # TEST ONLY: end tail on the mock arm too
SEND_S_PER_POINT_MIN = 0.006                 # fastest plausible sending [s/point] (measured 8.2-8.4 ms): for turn_j6_back
EARLY_DONE_S = 1.0                           # a "done" this much before the planned end = the arm did not finish
REAL_STAMP_S = 0.0256
TRACE_HZ = 125.0                             # --trace: resampled grid rate [Hz] (default; --trace-hz changes it)
TRACE_GAP_MAX_MS = 30.0                      # --trace: a grid row is MEASURED only if the two feedback samples around it are
                                             #   at most this far apart; wider holes are left blank, never drawn as a line
TRACE_XCHECK_MAX_DEG = 0.5                   # --status-ip: controller stream must agree with /joint_states (median) or it is not used
TRACE_LAG_MAX_S = 1.0                        # --trace: largest controller lag searched when fitting actual to commanded
MOCK_DELAY_S = 0.05                          # the mock controller needs the first point slightly in the future


# =============================================================== maths
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def tool(chain, q):
    return chain.fk(dict(zip(rac.ARM_JOINTS, q)))[0]


def ik_step(chain, q, Tt):
    q = rac.polish(chain, q, Tt, iters=20)
    T = tool(chain, q)
    return q, np.linalg.norm(np.hstack([Tt[:3, 3] - T[:3, 3], rac.rotvec(Tt[:3, :3] @ T[:3, :3].T)]))


def sing_metrics(chain, q):
    """sigma_min, wrist angle (J4 || J6), elbow angle, wrist centre to J1 axis — like the .m files."""
    T, Z, O = chain.fk(dict(zip(rac.ARM_JOINTS, q)))
    J = np.array([np.hstack([np.cross(z, T[:3, 3] - o), z]) for z, o in zip(Z, O)]).T
    sig = np.linalg.svd(J, compute_uv=False)[-1]
    wrist = math.degrees(math.asin(min(1.0, np.linalg.norm(np.cross(Z[3], Z[5])))))
    u, f = O[2] - O[1], O[3] - O[2]
    u, f = u - (u @ Z[1]) * Z[1], f - (f @ Z[2]) * Z[2]
    elbow = math.degrees(math.asin(min(1.0, np.linalg.norm(np.cross(u, f)) / (np.linalg.norm(u) * np.linalg.norm(f)))))
    return sig, wrist, elbow, math.hypot(O[4][0], O[4][1]) * 1000


def speed_limits(urdf):
    """deg/s per joint: URDF <limit velocity> and MoveIt's joint_limits.yaml."""
    root = ET.fromstring(urdf)
    u = {j.get('name'): float(j.find('limit').get('velocity')) for j in root.findall('joint') if j.find('limit') is not None}
    path = os.path.join(get_package_share_directory('jaka_zu5_moveit_config'), 'config', 'joint_limits.yaml')
    y = yaml.safe_load(open(path))['joint_limits']
    return np.degrees([u[j] for j in rac.ARM_JOINTS]), np.degrees([y[j]['max_velocity'] for j in rac.ARM_JOINTS])


def plan_line(chain, q0, ia, dist_mm, a):
    """Tool line from q0: t, joints, tool speed. Stops at the first sample IK can not solve."""
    T0 = tool(chain, q0)
    L = abs(dist_mm)
    T, sfun = m.make_profile(L, a.profile, a.vmax, a.amax, a.tend)
    Tg = math.ceil(T / DT_S) * DT_S                                 # on the 24 ms grid
    t = np.arange(int(round(Tg / DT_S)) + 1) * DT_S
    s = sfun(t * T / Tg)
    s[-1] = 1.0
    Q, q, fail = [q0.copy()], q0.copy(), None
    d = math.copysign(1.0, dist_mm) * np.eye(3)[ia]
    for k in range(1, len(t)):
        Tt = T0.copy(); Tt[:3, 3] = T0[:3, 3] + d * L * s[k] / 1000.0
        q, err = ik_step(chain, q, Tt)
        if err > IK_TOL:
            fail = k
            break
        Q.append(q.copy())
    return t[:len(Q)], np.array(Q), fail, L * s


def solve_q0(chain, q_real, app):
    """IK seeded with the real joints, solved to the real app pose. Done once, only at the start."""
    Tt = np.eye(4); Tt[:3, :3] = app_R(app); Tt[:3, 3] = app[:3] / 1000.0
    return ik_step(chain, q_real, Tt)


def stream_hold_points(n_ramp, n_motion):
    """Real arm: hold points after the ramp so that moveit_server has sent every point before the motion starts.
    Motion starts at (n_ramp + nh) * DT_S; the sending ends at (n_ramp + 1 + nh + n_motion) * STREAM_S_PER_POINT."""
    need = ((n_ramp + 1 + n_motion) * STREAM_S_PER_POINT + STREAM_MARGIN_S - n_ramp * DT_S) / (DT_S - STREAM_S_PER_POINT)
    return max(int(round(HOLD_S / DT_S)), int(math.ceil(need)))


def with_ramp(t, Q, q_real, real=False):
    """moveit_server skips point 0 and plays each point in 24 ms, so q0 can not simply be the first point:
    the correction would be one 24 ms step. Prepends a min-jerk ramp q_real -> q0 and a hold (real arm: long enough for
    moveit_server to finish sending, see STREAM_S_PER_POINT). Returns t, Q, ramp time, hold time."""
    T = max(RAMP_MIN_S, np.degrees(np.abs(Q[0] - q_real)).max() / RAMP_DEGS)
    n = math.ceil(T / DT_S)
    if real:
        nh = stream_hold_points(n, len(Q) - 1)
        nh = stream_hold_points(n, len(Q) - 1 + end_tail_points(real, n + nh + len(Q)))   # the tail is sent too
    else:
        nh = int(round(HOLD_S / DT_S))
    u = np.arange(n + 1)[:, None] / n
    ramp = q_real + (10 * u**3 - 15 * u**4 + 6 * u**5) * (Q[0] - q_real)
    head = np.vstack([ramp, np.tile(Q[0], (nh, 1))])
    return np.arange(len(head) + len(Q) - 1) * DT_S, np.vstack([head, Q[1:]]), n * DT_S, nh * DT_S


def end_rest_points(n_before):
    """Rest after the last motion point, in points: settled END_REST_S after the arm has caught up with the command."""
    return int(math.ceil((END_REST_S + END_LAG_S + END_LAG_S_PER_POINT * n_before) / DT_S))


def end_tail_points(real, n_before):
    return (end_rest_points(n_before) + math.ceil(END_EXIT_S / DT_S)) if real else 0


def end_tail(t_all, Q_all):
    """Real arm, experimental move: rest END_REST_S at the true end, then turn J6 by END_EXIT_J6_DEG = the new last
    point (see END_EXIT_J6_DEG). J6 is turned back afterwards by turn_j6_back()."""
    qe = Q_all[-1]
    qx = qe.copy()
    qx[5] -= math.copysign(math.radians(END_EXIT_J6_DEG), qe[5])      # towards 0: away from the J6 limits
    nr, nx = end_rest_points(len(Q_all)), math.ceil(END_EXIT_S / DT_S)
    u = np.arange(1, nx + 1)[:, None] / nx
    tail = np.vstack([np.tile(qe, (nr, 1)), qe + (10 * u**3 - 15 * u**4 + 6 * u**5) * (qx - qe)])
    t_new = np.concatenate([t_all, t_all[-1] + np.arange(1, len(tail) + 1) * DT_S])
    return t_new, np.vstack([Q_all, tail]), nr, nx


def off_line(chain, q, T0, ia):
    """Tool vs the start: moved along the axis [mm], the two held axes [mm], orientation [deg]."""
    T = tool(chain, q)
    d = (T[:3, 3] - T0[:3, 3]) * 1000
    return d[ia], [d[i] for i in range(3) if i != ia], math.degrees(rac.rot_angle(T0[:3, :3].T @ T[:3, :3]))


def circle_spec(a):
    """--circle PLANE R --centre x y z rx ry rz --dir --phi0 --laps -> dict. C [mm], R0 = orientation held."""
    e1, e2 = (np.array(v, float) for v in PLANES[a.circle[0].upper()])
    c = np.array(a.centre, float)
    return dict(plane=a.circle[0].upper(), R=float(a.circle[1]), C=c[:3], R0=app_R(c), e1=e1, e2=e2, n=np.cross(e1, e2),
                dirn=1 if a.dir == 'ccw' else -1, phi0=a.phi0, laps=a.laps)


def circle_T(sp, phi_deg):
    """Tool target on the circle at angle phi [deg]: position [m], orientation of the centre held."""
    ph = math.radians(phi_deg)
    T = np.eye(4); T[:3, :3] = sp['R0']
    T[:3, 3] = (sp['C'] + sp['R'] * (sp['e1'] * math.cos(ph) + sp['e2'] * math.sin(ph))) / 1000.0
    return T


def circle_dev(chain, q, sp):
    """Tool vs the circle: radial error [mm], out-of-plane error [mm], orientation error [deg]."""
    T = tool(chain, q)
    d = T[:3, 3] * 1000 - sp['C']
    return math.hypot(d @ sp['e1'], d @ sp['e2']) - sp['R'], d @ sp['n'], math.degrees(rac.rot_angle(sp['R0'].T @ T[:3, :3]))


def plan_circle(chain, q_real, sp, a):
    """Circle from q_real: t, joints, arc length [mm], phi [deg]. Every sample IK seeded with the previous one
    (the first with the real joints), so the whole path stays in one configuration. Stops at the first sample IK can not solve."""
    L = 2 * math.pi * sp['R'] * sp['laps']
    T, sfun = m.make_profile(L, a.profile, a.vmax, a.amax, a.tend)
    Tg = math.ceil(T / DT_S) * DT_S                                 # on the 24 ms grid
    t = np.arange(int(round(Tg / DT_S)) + 1) * DT_S
    s = sfun(t * T / Tg)
    s[-1] = 1.0
    phi = sp['phi0'] + sp['dirn'] * 360.0 * sp['laps'] * s
    Q, q, fail = [], q_real.copy(), None
    for k in range(len(t)):
        q, err = ik_step(chain, q, circle_T(sp, phi[k]))
        if err > IK_TOL:
            fail = k
            break
        Q.append(q.copy())
    return t[:len(Q)], np.array(Q), fail, L * s, phi


# =============================================================== feasibility
def check_plan(node, chain, urdf, t, Q, fail, s_mm, ia, dist_mm, a, T0, unit='mm along the path', circ=None):
    """Prints PASS / WARN / FAIL lines, returns the number of FAILs. ia None = a joint move (--goto, s_mm in %) or,
    with circ = the circle spec, a circle (s_mm = arc length)."""
    nfail = nwarn = 0
    if ia is not None:
        axn = 'XYZ'[ia]
        sign = math.copysign(1.0, dist_mm)
        start_v = T0[ia, 3] * 1000

    def res(word, text):
        nonlocal nfail, nwarn
        nfail += word == 'FAIL'; nwarn += word == 'WARN'
        print('[%s] %s' % (word, text))

    # ---- IK
    if fail is None:
        res('PASS', 'IK solved on all %d samples' % len(t))
    elif circ is not None:
        res('FAIL', 'IK lost the circle after %.1f of %.1f mm of arc (%.0f%%): out of reach, a joint limit or singular'
            % (s_mm[max(fail - 1, 0)], s_mm[-1], 100 * s_mm[max(fail - 1, 0)] / s_mm[-1]))
    else:
        res('FAIL', 'IK lost the path after %.1f of %.1f mm (%s %s = %.1f mm): out of reach or singular'
            % (s_mm[fail - 1], abs(dist_mm), a.label, axn, start_v + sign * s_mm[fail - 1]))

    # ---- joint limits
    Qd = np.degrees(Q)
    lo = np.degrees([chain.limits[j][0] for j in rac.ARM_JOINTS])
    hi = np.degrees([chain.limits[j][1] for j in rac.ARM_JOINTS])
    marg = np.minimum(Qd - lo, hi - Qd)
    jm = int(np.argmin(marg.min(0)))
    mm = marg.min()
    if mm < 0:
        k = int(np.argmax(marg[:, jm] < 0))
        res('FAIL', 'J%d leaves its limit [%.1f, %.1f] deg at %.1f %s (J%d = %.1f deg)'
            % (jm + 1, lo[jm], hi[jm], s_mm[k], unit, jm + 1, Qd[k, jm]))
    elif mm < LIMIT_MARGIN_DEG:
        res('WARN', 'J%d comes within %.1f deg of its URDF limit' % (jm + 1, mm))
    else:
        res('PASS', 'joint limits OK, closest %.1f deg (J%d)' % (mm, jm + 1))

    # ---- speeds
    urdf_v, moveit_v = speed_limits(urdf)
    Qv = np.abs(np.gradient(Qd, t, axis=0)); Qa = np.abs(np.gradient(Qv, t, axis=0))
    pk = Qv.max(0)
    ratio = pk / np.minimum(urdf_v, moveit_v)
    jr = int(np.argmax(ratio))
    if ia is None and circ is None:
        hint = 'lower --joint-speed to about %.0f deg/s' % (0.9 * a.joint_speed / ratio[jr])
    elif a.profile == 'trapezoid':
        hint = 'reduce the speed to about %.0f mm/s' % (0.9 * a.vmax / ratio[jr])
    else:
        hint = 'raise the duration to about %.1f s' % (a.tend * ratio[jr] / 0.9)
    if ratio[jr] > 1:
        res('FAIL', 'J%d needs %.1f deg/s, limit %.0f (MoveIt) / %.0f (URDF) -> %s' % (jr + 1, pk[jr], moveit_v[jr], urdf_v[jr], hint))
    elif ratio[jr] > 0.8:
        res('WARN', 'J%d reaches %.0f%% of its %.0f deg/s limit' % (jr + 1, 100 * ratio[jr], moveit_v[jr]))
    else:
        res('PASS', 'joint speed OK, peak %.1f deg/s on J%d = %.0f%% of the %.0f deg/s limit'
            % (pk[jr], jr + 1, 100 * ratio[jr], moveit_v[jr]))
    print('       peak joint acceleration %.1f deg/s^2 on J%d (no limit on file, shown for information)'
          % (Qa.max(), int(Qa.max(0).argmax()) + 1))
    P = np.array([tool(chain, q)[:3, 3] for q in Q]) * 1000
    vtool = np.linalg.norm(np.gradient(P, t, axis=0), axis=1)
    cap = getattr(a, 'real_cap_mms', REAL_MAX_MMS) if a.real else TOOL_MAX_MMS
    too_fast = vtool.max() > cap + 0.5
    extra = ''
    if too_fast and ia is None and circ is None:
        extra = ' -> lower --joint-speed to about %.0f deg/s' % (0.9 * a.joint_speed * cap / vtool.max())
    elif too_fast and circ is not None:
        extra = (' -> lower --vmax to about %.0f mm/s' % (0.9 * a.vmax * cap / vtool.max()) if a.profile == 'trapezoid'
                 else ' -> raise --tend to about %.1f s' % (a.tend * vtool.max() / (0.9 * cap)))
    res('FAIL' if too_fast else 'PASS', 'peak tool speed %.1f mm/s, limit %.0f%s%s'
        % (vtool.max(), cap, (' (real-arm cap, --real-cap-mms)' if cap != REAL_MAX_MMS else ' (first real tests)') if a.real else '', extra))

    # ---- singularity
    M = np.array([sing_metrics(chain, q) for q in Q])
    k = int(np.argmin(M[:, 0]))
    txt = 'sigma_min %.4f at %.1f %s (start %.4f)' % (M[k, 0], s_mm[k], unit, M[0, 0])
    if M[k, 0] < SIGMA_FAIL:
        res('FAIL', 'singular: ' + txt)
    elif M[k, 0] < SIGMA_WARN:
        res('WARN', 'near singular: ' + txt)
    else:
        res('PASS', 'no singularity: ' + txt)
    print('       wrist angle min %.1f deg | elbow angle min %.1f deg | wrist centre to J1 axis min %.1f mm'
          % (M[:, 1].min(), M[:, 2].min(), M[:, 3].min()))
    if M[:, 1].min() < ANG_THR_DEG or M[:, 2].min() < ANG_THR_DEG or M[:, 3].min() < SHOULDER_THR_MM:
        res('WARN', 'close to a wrist / elbow / shoulder singularity (thresholds %g deg, %g mm)' % (ANG_THR_DEG, SHOULDER_THR_MM))

    # ---- collisions
    sc = node.create_client(GetPlanningScene, '/get_planning_scene')
    val = node.create_client(GetStateValidity, '/check_state_validity')
    node.wait_for(lambda: val.service_is_ready() and sc.service_is_ready(), 10, 'MoveIt collision services')
    rq = GetPlanningScene.Request(); rq.components.components = rq.components.WORLD_OBJECT_NAMES
    objs = [o.id for o in node.spin_future(sc.call_async(rq), 10, 'planning scene').scene.world.collision_objects]
    if objs:
        print('       collision objects in the scene: %s' % ', '.join(objs))
    else:
        res('FAIL', 'the planning scene has no cell objects, so only self-collision would be checked')
    hits, pairs = [], set()
    for k, q in enumerate(Q):
        r = GetStateValidity.Request(); r.group_name = 'jaka_zu5'
        r.robot_state.joint_state.name = rac.ARM_JOINTS
        r.robot_state.joint_state.position = [float(v) for v in q]
        ans = node.spin_future(val.call_async(r), 10, 'state validity')
        if not ans.valid:
            hits.append(k)
            pairs |= {tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in ans.contacts}
    if hits:
        res('FAIL', 'collision on %d of %d samples, first at %.1f %s: %s'
            % (len(hits), len(Q), s_mm[hits[0]], unit, ', '.join('%s <-> %s' % p for p in sorted(pairs)) or 'contact not reported'))
    else:
        res('PASS', 'no collision on any of the %d samples (self + cell objects)' % len(Q))

    # ---- the line itself, also halfway between samples (joints interpolate between points)
    if ia is not None:
        worst = worst_o = 0.0
        for k in range(len(Q) - 1):
            for q in (Q[k], 0.5 * (Q[k] + Q[k + 1])):
                _, h, o = off_line(chain, q, T0, ia)
                worst, worst_o = max(worst, abs(h[0]), abs(h[1])), max(worst_o, o)
        print('       planned hold error: %.3f um on the held axes, %.3f mdeg orientation (including between samples)'
              % (worst * 1000, worst_o * 1000))

    # ---- the circle itself, also halfway between samples (joints interpolate between points)
    if circ is not None:
        wr = wp = wo = 0.0
        for k in range(len(Q) - 1):
            for q in (Q[k], 0.5 * (Q[k] + Q[k + 1])):
                r_, p_, o_ = circle_dev(chain, q, circ)
                wr, wp, wo = max(wr, abs(r_)), max(wp, abs(p_)), max(wo, o_)
        print('       planned deviation from the circle: radial %.3f um, out of plane %.3f um, orientation %.3f mdeg '
              '(including between samples)' % (wr * 1000, wp * 1000, wo * 1000))
        closure = np.degrees(np.abs(Q[-1] - Q[0])).max()
        res('FAIL' if closure > 0.5 else 'PASS', 'the path %s in joint space (start and end joints differ by %.3f deg)%s'
            % ('does NOT close' if closure > 0.5 else 'closes', closure,
               ': a joint winds round, the arm would not end where it started' if closure > 0.5 else ''))

    print('\n---- joints on the path ----')
    print('joint    start       end     range    peak deg/s   URDF limit')
    for i in range(6):
        print('J%d   %8.3f  %8.3f  %8.3f   %8.2f     [%.1f, %.1f]' % (i + 1, Qd[0, i], Qd[-1, i], np.ptp(Qd[:, i]), pk[i], lo[i], hi[i]))
    print('\nRESULT: %s (%d failure(s), %d warning(s))' % ('motion is allowed' if nfail == 0 else 'NOT allowed, nothing will move', nfail, nwarn))
    return nfail, M, vtool


# =============================================================== motion
def to_duration(x):
    return Duration(sec=int(x), nanosec=int((x % 1) * 1e9))


def lpf_lead(Q, fc_hz):
    """The points to SEND so that the driver's 1st-order joint low-pass (cut-off fc_hz) outputs Q: U = Q + tau dQ/dt,
    tau = 1 / (2 pi fc), dQ/dt on the 24 ms send grid. First and last point unchanged (the arm is at rest there)."""
    Q = np.asarray(Q, float)
    if fc_hz <= 0 or len(Q) < 3:
        return Q.copy()
    U = Q + np.gradient(Q, DT_S, axis=0) / (2 * math.pi * fc_hz)
    U[0], U[-1] = Q[0], Q[-1]
    return U


def lpf_check(chain, Q_all, a):
    """Real arm with --lpf-comp: what is really sent (lead, its joint speed, its limits). Returns the number of FAILs."""
    if not (a.real and LPF_COMP_HZ > 0):
        return 0
    U = lpf_lead(Q_all, LPF_COMP_HZ)
    lead = np.degrees(np.abs(U - Q_all))
    vu = np.degrees(np.abs(np.diff(U, axis=0))) / DT_S
    lo = np.array([chain.limits[j][0] for j in rac.ARM_JOINTS]); hi = np.array([chain.limits[j][1] for j in rac.ARM_JOINTS])
    inside = bool(((U >= lo - 1e-9) & (U <= hi + 1e-9)).all())
    print('\n---- FILTER COMPENSATION (--lpf-comp %g Hz): sent = plan + %.3f s x joint speed ----' % (LPF_COMP_HZ, 1 / (2 * math.pi * LPF_COMP_HZ)))
    print('       the driver filters servo_j at %g Hz (moveit_server.cpp servo_move_use_joint_LPF); the FILTERED arm follows the plan'
          % SERVO_LPF_HZ)
    print('       lead of the sent points over the plan: max %.2f deg (J%d)' % (lead.max(), int(lead.max(0).argmax()) + 1))
    nf = 0
    ok_v = vu.max() <= 90.0
    print('[%s] joint speed of the SENT points: peak %.1f deg/s on J%d (limit 90)' % ('PASS' if ok_v else 'FAIL', vu.max(), int(vu.max(0).argmax()) + 1))
    print('[%s] the SENT points are inside the joint limits' % ('PASS' if inside else 'FAIL'))
    nf += (not ok_v) + (not inside)
    return nf


def trajectory(t, Q, real):
    tr = JointTrajectory(); tr.joint_names = rac.ARM_JOINTS
    if real and LPF_COMP_HZ > 0:
        Q = lpf_lead(Q, LPF_COMP_HZ)                  # what the driver must receive so that its filtered output is the plan
    V = np.gradient(Q, t, axis=0); V[0] = 0; V[-1] = 0
    for k in range(len(t)):
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in Q[k]]
        pt.velocities = [float(v) for v in V[k]]
        pt.time_from_start = to_duration(k * REAL_STAMP_S if real else t[k] + MOCK_DELAY_S)
        tr.points.append(pt)
    return tr


def show_ghost(node, tr, q0):
    """The planned motion as a ghost in RViz (MotionPlanning display, /display_planned_path)."""
    pub = node.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
    msg = DisplayTrajectory()
    msg.trajectory_start.joint_state.name = rac.ARM_JOINTS
    msg.trajectory_start.joint_state.position = [float(v) for v in q0]
    msg.trajectory.append(RobotTrajectory(joint_trajectory=tr))
    end = time.monotonic() + 2.0                       # a message sent before RViz has connected is lost
    while pub.get_subscription_count() == 0 and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    seen = pub.get_subscription_count() > 0
    pub.publish(msg)
    return seen


def trace_cb(node, msg):
    """--trace: every /joint_states message while a move runs. Time = the message stamp (when the controller read the
    joints) moved onto the monotonic clock; the callback time is kept as a fallback when the stamp is missing or odd."""
    if node.trace_raw is None:
        return
    now = time.monotonic()
    d = dict(zip(msg.name, msg.position))
    if not all(j in d for j in rac.ARM_JOINTS):
        return
    st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    ts = st - (time.time() - now) if st > 0 else now          # ROS clock = wall clock here (no sim time)
    if abs(ts - now) > 0.5:
        ts = now
    node.trace_raw.append((ts, now, [d[j] for j in rac.ARM_JOINTS], st))      # st = the original ROS header stamp


def pick_source(T, Qr, ctrl, t0, path):
    """--status-ip: use the controller's own stream (port 10000, never blocked by moveit_server) when it agrees with
    /joint_states where both exist. Returns (T, Q [rad], label)."""
    if not ctrl or len(ctrl) < 2:
        if ctrl is not None:
            print('[WARN] --status-ip: fewer than 2 controller status samples during the move; using /joint_states only.')
        return T, Qr, '/joint_states'
    Tc = np.array([c[0] for c in ctrl]) - t0
    Qd = np.array([c[1] for c in ctrl])
    keep = np.r_[True, np.diff(Tc) > 1e-6]
    Tc, Qd = Tc[keep], Qd[keep]
    write_rows(os.path.splitext(path)[0] + '_raw_ctrl.csv', ['t_s'] + ['J%d_act_deg' % j for j in range(1, 7)],
               [[t, *q] for t, q in zip(Tc, Qd)])
    dc = np.diff(Tc) * 1000
    print('controller stream (port 10000): %d samples over %.2f s = %.0f Hz | gap ms: median %.1f, 95%% %.1f, max %.1f | '
          'first sample at t = %.3f s' % (len(Tc), Tc[-1] - Tc[0], (len(Tc) - 1) / max(Tc[-1] - Tc[0], 1e-9),
                                         np.median(dc), np.percentile(dc, 95), dc.max(), Tc[0]))
    # cross-check against /joint_states where /joint_states has samples (units: JAKA sends degrees; radians tried too)
    ok = np.ones(len(T), bool) if len(T) else np.zeros(0, bool)
    ok &= (T >= Tc[0]) & (T <= Tc[-1])
    best = None
    if ok.sum() >= 5:
        for unit, Qc in (('deg', np.radians(Qd)), ('rad', Qd)):
            for sh in np.arange(-0.05, 0.0501, 0.002):                   # time offset between the two streams
                qi = np.column_stack([np.interp(T[ok] + sh, Tc, Qc[:, j]) for j in range(6)])
                med = float(np.degrees(np.median(np.abs(qi - Qr[ok]).max(axis=1))))
                if best is None or med < best[0]:
                    best = (med, unit, sh, Qc)
        print('cross-check vs /joint_states on %d common samples: median %.3f deg (units %s, stream offset %+.0f ms)'
              % (int(ok.sum()), best[0], best[1], best[2] * 1000))
        if best[0] > TRACE_XCHECK_MAX_DEG:
            print('[WARN] --status-ip: the controller stream disagrees with /joint_states by %.3f deg (limit %.1f); '
                  'NOT used, trace from /joint_states only. Run jaka_status_reader.py --ip ... to look at it.'
                  % (best[0], TRACE_XCHECK_MAX_DEG))
            return T, Qr, '/joint_states'
        return Tc, best[3], 'controller port 10000 (cross-checked with /joint_states)'
    print('[WARN] --status-ip: too few /joint_states samples to cross-check the controller stream; it is used, '
          'assumed in DEGREES (JAKA protocol).')
    return Tc, np.radians(Qd), 'controller port 10000 (NOT cross-checked)'


def hold_note(a, t_hold):
    if a.real and t_hold > HOLD_S + 1e-9:
        return ('\n  (real arm: the arm holds still %.2f s at the start so that moveit_server has sent every point before the '
                'motion begins: /joint_states is silent while it sends, so the whole motion is then measured)' % t_hold)
    return ''


def dataset_meta(kind, t_all, Q_all, real, t_ramp, t_hold, t_motion, P_plan, rest_s=0.0):
    """What the dataset needs about the trajectory that is about to be sent: the commanded points on the controller's
    clock (real: point k is played k * 24 ms after the goal; mock: time_from_start), the phase of every point and the
    planned Cartesian pose of every motion sample."""
    n_pre = int(round((t_ramp + t_hold) / DT_S))                 # index of the first motion point (= Q[0], end of hold)
    k = np.arange(len(t_all))
    t_cmd = k * DT_S if real else np.asarray(t_all) + MOCK_DELAY_S
    k_end = n_pre + len(t_motion) - 1                             # last motion point (end of the line / lap)
    k_rest = k_end + int(round(rest_s / DT_S))                    # closed path: end of the rest, then the J6 exit turn
    phase = np.where(k < int(round(t_ramp / DT_S)) + 1, 'ramp', np.where(k < n_pre, 'hold', np.where(
        k <= k_end, 'motion', np.where(k <= k_rest, 'rest', 'exit'))))
    return dict(kind=kind, t_cmd=t_cmd, Q=np.asarray(Q_all), phase=phase, n_pre=n_pre,
                t_motion_start_cmd=float(t_cmd[n_pre]), t_motion_end_cmd=float(t_cmd[k_end]),
                t_traj_end_cmd=float(t_cmd[-1]), t_timeline_end_cmd=float(t_cmd[k_rest]) if rest_s > 0 else None,
                t_plan=np.asarray(t_cmd[n_pre:n_pre + len(t_motion)]), P_plan=np.asarray(P_plan), t_ramp=t_ramp, t_hold=t_hold,
                dt_cmd=DT_S if real else float(np.median(np.diff(t_all))), real=bool(real))


def write_dataset_raw(ds_dir, meta, t0, t0_wall, raw, ctrl, ev):
    """Raw, unresampled data of one motion (milestones are written by the calling script). Times: master clock =
    time.monotonic(), saved as seconds since the goal was sent (t0); t0 and the wall-clock / ROS mapping are kept so
    nothing is lost. Never interpolated, never filled."""
    import json
    os.makedirs(ds_dir, exist_ok=True)
    write_rows(os.path.join(ds_dir, 'commanded.csv'), ['k', 't_cmd_s'] + ['J%d_cmd_deg' % j for j in range(1, 7)] + ['phase_code'],
               [[int(i), meta['t_cmd'][i], *np.degrees(meta['Q'][i]), {'ramp': 0, 'hold': 1, 'motion': 2, 'rest': 3, 'exit': 4}[meta['phase'][i]]]
                for i in range(len(meta['t_cmd']))])
    if meta['real'] and LPF_COMP_HZ > 0:            # what servo_j really received (commanded.csv = the target path)
        U = lpf_lead(meta['Q'], LPF_COMP_HZ)
        write_rows(os.path.join(ds_dir, 'sent_servo_j.csv'), ['k', 't_cmd_s'] + ['J%d_sent_deg' % j for j in range(1, 7)],
                   [[int(i), meta['t_cmd'][i], *np.degrees(U[i])] for i in range(len(U))])
    write_rows(os.path.join(ds_dir, 'planned_pose.csv'), ['t_cmd_s', 'x_plan_mm', 'y_plan_mm', 'z_plan_mm', 'rx_plan_deg',
                                                           'ry_plan_deg', 'rz_plan_deg'],
               [[tt, *p] for tt, p in zip(meta['t_plan'], meta['P_plan'])])
    raw = sorted(raw or [], key=lambda r: r[0])
    write_rows(os.path.join(ds_dir, 'actual_joint_states.csv'), ['t_s', 'recv_monotonic_s', 'ros_stamp_s'] +
               ['J%d_actual_deg' % j for j in range(1, 7)],
               [[r[0] - t0, r[1] - t0, r[3] if len(r) > 3 else float('nan'), *np.degrees(r[2])] for r in raw])
    if ctrl is not None:
        write_rows(os.path.join(ds_dir, 'actual_controller.csv'), ['t_s'] + ['J%d_actual_deg' % j for j in range(1, 7)] +
                   ['x_real_mm', 'y_real_mm', 'z_real_mm', 'rx_real_deg', 'ry_real_deg', 'rz_real_deg'],
                   [[c[0] - t0, *c[1], *(c[2] if len(c) > 2 and c[2] is not None else [float('nan')] * 6)] for c in ctrl])
    info = dict(kind=meta['kind'], real=meta['real'], master_clock='time.monotonic() (CLOCK_MONOTONIC, shared by all processes)',
                t0_monotonic=t0, t0_wall_unix=t0_wall, ros_minus_monotonic_s=t0_wall - t0,
                note_ros='ROS header stamps = ROS clock = wall clock here (no sim time); master t = stamp - (wall - monotonic)',
                dt_cmd_s=meta['dt_cmd'], n_points=len(meta['t_cmd']), n_pre_motion=meta['n_pre'],
                t_ramp_s=meta['t_ramp'], t_hold_s=meta['t_hold'],
                events_rel_t0_s=dict(goal_sent=0.0, motion_start_cmd=meta['t_motion_start_cmd'],
                                     motion_end_cmd=meta['t_motion_end_cmd'], trajectory_end_cmd=meta['t_traj_end_cmd'],
                                     **({'timeline_end_cmd': meta['t_timeline_end_cmd']} if meta['t_timeline_end_cmd'] else {}), **ev),
                phase_codes='0 ramp, 1 hold, 2 motion, 3 rest (end of a closed path), 4 exit (J6 turn, closed path)',
                stream_model=dict(s_per_point=STREAM_S_PER_POINT, margin_s=STREAM_MARGIN_S),
                lpf_comp_hz=LPF_COMP_HZ if meta['real'] else 0.0, **meta.get('extra', {}))
    with open(os.path.join(ds_dir, 'events.json'), 'w') as f:
        json.dump(info, f, indent=1)


def write_trace(path, chain, tr, t0, real, raw, hz=TRACE_HZ, ctrl=None):
    """--trace: resample the real joint feedback to an exact 1/hz grid (t = 0 when the goal was sent, through the ramp,
    the motion and the settling) and write one CSV row per step. A row is filled only where real feedback exists: if the
    two samples around it are more than TRACE_GAP_MAX_MS apart, its actual joints, pose, errors and speed are left blank
    and measured = 0 (the real moveit_server publishes no /joint_states while it streams the trajectory to the
    controller). Commanded joints = the trajectory that was sent, on the controller's clock: the real moveit_server
    plays one point every 24 ms, the mock controller uses time_from_start. The raw samples go to <trace>_raw.csv."""
    dt = 1.0 / hz
    raw = sorted(raw or [], key=lambda r: r[0])
    T = np.array([r[0] for r in raw]) - t0
    Qr = np.array([r[2] for r in raw]).reshape(-1, 6)
    keep = np.r_[True, np.diff(T) > 1e-6] if len(T) else np.zeros(0, bool)
    T, Qr = T[keep], Qr[keep]
    stamped = float(np.mean([abs(r[0] - r[1]) > 1e-9 for r in raw])) if raw else 0.0
    raw_path = os.path.splitext(path)[0] + '_raw.csv'
    write_rows(raw_path, ['t_s'] + ['J%d_act_deg' % j for j in range(1, 7)], [[t, *np.degrees(q)] for t, q in zip(T, Qr)])
    n_js = len(T)
    print('\n---- %.0f Hz trace ----' % hz)
    T, Qr, source = pick_source(T, Qr, ctrl, t0, path)
    if len(T) < 2:
        raise ValueError('fewer than 2 joint samples from any source')

    tc = np.array([k * DT_S if real else p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for k, p in enumerate(tr.points)])
    Qc = np.array([p.positions for p in tr.points])
    cmd_at = lambda tt: np.column_stack([np.interp(tt, tc, Qc[:, j]) for j in range(6)])
    # grid from the goal-send time to the last sample; t = 0 is always a row (blank if nothing was measured there)
    grid = np.arange(0, int(math.floor(T[-1] * hz + 1e-9)) + 1) * dt
    i = np.searchsorted(T, grid)
    lo, hi = np.clip(i - 1, 0, len(T) - 1), np.clip(i, 0, len(T) - 1)
    exact = np.abs(T[hi] - grid) < 1e-6
    gap = np.where(exact, 0.0, (T[hi] - T[lo]) * 1000)
    inside = (grid >= T[0] - min(dt, 0.010)) & (grid <= T[-1] + 1e-9)   # row 0 holds a first sample <= one step later
    meas = inside & (gap <= TRACE_GAP_MAX_MS)
    qa = np.column_stack([np.interp(grid, T, Qr[:, j]) for j in range(6)])
    qc = cmd_at(grid)

    def errors(qcmd):
        out = []
        for a_, c_ in zip(qa, qcmd):
            Ta, Tc = tool(chain, a_), tool(chain, c_)
            out.append([*pose_row(Ta), *pose_row(Tc), *((Ta[:3, 3] - Tc[:3, 3]) * 1000),
                        math.degrees(rac.rot_angle(Tc[:3, :3].T @ Ta[:3, :3]))])
        return np.array(out)

    E = errors(qc)
    pe = np.linalg.norm(E[:, 12:15], axis=1)
    speed = np.linalg.norm(np.gradient(E[:, 0:3], dt, axis=0), axis=1)
    sp_ok = meas & np.r_[meas[1:], False] & np.r_[False, meas[:-1]]     # speed needs measured neighbours too
    sp_ok[0], sp_ok[-1] = meas[0] and meas[1], meas[-1] and meas[-2]
    nan = float('nan')
    rows = []
    for k in range(len(grid)):
        m = bool(meas[k])
        act = list(np.degrees(qa[k])) if m else [nan] * 6
        ach = list(E[k, 0:6]) if m else [nan] * 6
        err = [*E[k, 12:15], pe[k], E[k, 15]] if m else [nan] * 5
        rows.append([grid[k], int(m), *act, *np.degrees(qc[k]), *ach, *E[k, 6:12], *err,
                     speed[k] if sp_ok[k] else nan, gap[k]])
    write_rows(path, ['t_s', 'measured'] + ['J%d_act_deg' % j for j in range(1, 7)] + ['J%d_cmd_deg' % j for j in range(1, 7)] +
               ['x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg', 'x_plan_mm', 'y_plan_mm', 'z_plan_mm', 'rx_plan_deg',
                'ry_plan_deg', 'rz_plan_deg', 'dx_mm', 'dy_mm', 'dz_mm', 'pos_err_mm', 'ori_err_deg', 'tool_speed_mms',
                'src_gap_ms'], rows)

    # controller lag: the shift of the commanded timeline that best matches the actual joints, measured rows only
    moving = (np.linalg.norm(np.gradient(qc, dt, axis=0), axis=1) > 1e-4) & meas
    lag, lag_pe = 0.0, pe
    if moving.any():
        shifts = np.arange(0.0, TRACE_LAG_MAX_S + 1e-9, 0.004)
        rms = [np.sqrt(np.mean((qa[moving] - cmd_at(grid[moving] - s)) ** 2)) for s in shifts]
        lag = float(shifts[int(np.argmin(rms))])
        lag_pe = np.linalg.norm(errors(cmd_at(grid - lag))[:, 12:15], axis=1)
    d = np.diff(T) * 1000
    holes = [(T[j], T[j + 1]) for j in np.where(d > TRACE_GAP_MAX_MS)[0]]
    if T[0] > TRACE_GAP_MAX_MS / 1000:
        holes.insert(0, (0.0, T[0]))
    print('SOURCE of the actual joints: %s, resampled every %.0f ms' % (source, dt * 1000))
    print('/joint_states: %d samples, %.0f%% timed by header.stamp (rest by the callback); raw: %s'
          % (n_js, 100 * stamped, raw_path))
    print('feedback gaps: median %.1f ms, 95%% %.1f ms, max %.1f ms, %d gap(s) over %.0f ms'
          % (np.median(d), np.percentile(d, 95), d.max(), len(holes), TRACE_GAP_MAX_MS))
    print('grid: %d rows, t = %.3f .. %.3f s (0 = goal sent; ramp, motion and %.1f s settling); measured %d, blank %d'
          % (len(grid), grid[0], grid[-1], 1.5, int(meas.sum()), int((~meas).sum())))
    for h0, h1 in holes:
        print('[WARN] NO FEEDBACK from t = %.3f to %.3f s (%.0f ms): those rows are blank (measured = 0). The arm was '
              'still moving.%s' % (h0, h1, (h1 - h0) * 1000, '' if 'port 10000' in source else
              ' The real moveit_server sends no /joint_states while it streams the trajectory: add --status-ip 192.168.0.50 '
              'to record from the controller instead.'))
    if meas.any():
        print('actual vs planned at the same t (measured rows): worst %.3f mm, %.4f deg | best-fit controller lag %.0f ms '
              '-> worst %.3f mm after removing it' % (pe[meas].max(), E[meas, 15].max(), lag * 1000, lag_pe[meas].max()))
    if sp_ok.any():
        print('peak tool speed (from MY model FK of the actual joints, measured rows): %.1f mm/s' % speed[sp_ok].max())
    print('trace: %s' % path)


def execute(node, chain, tr, T_plan, target, T0, ia, dev=None):
    """Send the goal and watch it. Returns (arrived | stalled | off line | stopped | timeout | failed, why, samples)."""
    goal = FollowJointTrajectory.Goal(); goal.trajectory = tr
    node.wait_for(lambda: node.jtc.server_is_ready(), 10, 'controller action server')
    node.recording = []
    if getattr(node, 'trace_path', None):
        node.trace_raw = []                            # --trace: real feedback from here to the end of the settling
        if getattr(node, 'status', None) is not None:
            node.status.begin()                        # --status-ip: controller stream, same window
    t0 = time.monotonic()
    t0_wall = time.time() - (time.monotonic() - t0)
    ev = {}
    kind, why = None, None
    with _SignalCatcher() as sig:
        fut = node.jtc.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10)
        gh = fut.result()
        if gh is None or not gh.accepted:
            node.recording = None
            node.trace_raw = None
            if getattr(node, 'status', None) is not None:
                node.status.end()
            return 'failed', 'the controller refused the goal (is another move still active?)', []
        res = gh.get_result_async()
        anchor, last_move = None, time.monotonic()
        while not res.done():
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            q = np.array([node.js[j] for j in rac.ARM_JOINTS])
            if anchor is None or np.abs(q - anchor).max() > STILL_EPS_RAD:
                anchor, last_move = q, now
            err = np.abs(q - target)
            if dev is not None:
                held = dev(q)                                   # circle: radial and out-of-plane error
            else:
                held = off_line(chain, q, T0, ia)[1] if ia is not None else [0.0, 0.0]      # a joint move has no line
            if sig.caught is not None:
                kind, why = 'stopped', 'you stopped it (Ctrl-C)'
            elif max(abs(held[0]), abs(held[1])) > ABORT_OFF_LINE_MM:
                kind, why = 'off line', (('the tool went %.1f mm off the circle, limit %.1f mm' if dev is not None
                                         else 'a held axis went %.1f mm off the line, limit %.1f mm')
                                        % (max(abs(held[0]), abs(held[1])), ABORT_OFF_LINE_MM))
            elif now - t0 > T_plan + GRACE_S and now - last_move > STILL_S and err.max() > REACH_TOL_RAD:
                kind, why = 'stalled', stall_sentence(rac.ARM_JOINTS, list(q), list(target), last_move - t0, now - last_move)
            elif now - t0 > T_plan * 2 + HARD_EXTRA_S:
                kind, why = 'timeout', 'no result %.0f s into a %.1f s move' % (now - t0, T_plan)
            if kind:
                cf = gh.cancel_goal_async()
                rclpy.spin_until_future_complete(node, cf, timeout_sec=3)
                _cancel_all(node, CONTROLLER_ACTION)
                break
        ev['result_received'] = time.monotonic() - t0
        if kind is None:
            r = res.result()
            kind = 'arrived' if r is not None and r.status == 4 and r.result.error_code == 0 else 'failed'
            meta_ = getattr(node, 'ds_meta', None)
            if kind == 'arrived' and meta_ is not None and ev['result_received'] < meta_['t_traj_end_cmd'] - EARLY_DONE_S:
                kind, why = 'failed', ('the controller reported the goal done %.1f s after it was sent, but the trajectory runs '
                                       'until %.1f s: the arm did NOT finish the motion (moveit_server ends a goal as soon as '
                                       'the arm is within 0.2 deg of the last point)' % (ev['result_received'], meta_['t_traj_end_cmd']))
            if kind == 'failed' and why is None:
                why = 'controller result: status %s, error %s %s' % (r.status, r.result.error_code, r.result.error_string)
        end = time.monotonic() + 1.5                   # let it settle, keep recording
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
        ev['settle_end'] = time.monotonic() - t0
        ev['outcome'] = kind
    rec, node.recording = node.recording, None
    raw, node.trace_raw = getattr(node, 'trace_raw', None), None
    ctrl = node.status.end() if getattr(node, 'status', None) is not None else None
    meta = getattr(node, 'ds_meta', None)
    if getattr(node, 'trace_path', None) and meta is not None:
        try:                                           # raw dataset for trajectory_dataset.py; never changes the motion result
            write_dataset_raw(os.path.join(os.path.dirname(node.trace_path) if node.ds_dir is None else node.ds_dir, 'dataset_raw'),
                              meta, t0, t0_wall, raw, ctrl, ev)
        except Exception as e:
            print('[WARN] dataset_raw not written (%s: %s)' % (type(e).__name__, e))
    if getattr(node, 'trace_path', None):
        try:                                           # after the move: a trace problem never changes the motion result
            if (raw and len(raw) >= 2) or (ctrl and len(ctrl) >= 2):
                write_trace(node.trace_path, chain, tr, t0, node.trace_real, raw, getattr(node, 'trace_hz', TRACE_HZ), ctrl)
            else:
                print('[WARN] --trace: fewer than 2 joint feedback samples during the move, no trace written.')
        except Exception as e:                         # noqa: BLE001
            print('[WARN] --trace: trace not written (%s: %s)' % (type(e).__name__, e))
    return kind, why, rec


def preview_and_go(node, chain, tr, t_end, q_real, q_target, T0, ia, a, what, dev=None):
    """Ghost in RViz, PREVIEW_S to press Ctrl-C, then execute. Returns (kind, why, samples); no samples = not moved."""
    print('\n%s' % ('The planned motion is sent to RViz as a ghost.' if show_ghost(node, tr, q_real) else 'RViz is not listening, no ghost preview.'))
    if a.real:
        print('REAL ARM: gripper CLOSED, gripper tip selected as the tool in the app, area clear, emergency stop in reach.')
    print('Moving in %g s, Ctrl-C to cancel ...' % PREVIEW_S, flush=True)
    with _SignalCatcher() as sig:
        end = time.monotonic() + PREVIEW_S
        while time.monotonic() < end and sig.caught is None:
            rclpy.spin_once(node, timeout_sec=0.02)
    if sig.caught is not None:
        print('Cancelled. Not moved.')
        return 'cancelled', None, []
    moved = np.degrees(np.abs(np.array([node.js[j] for j in rac.ARM_JOINTS]) - q_real)).max()
    if moved > 0.1:
        print('The arm moved %.2f deg while waiting, the plan no longer starts where it is. Not moved.' % moved)
        return 'not started', None, []
    print(what, flush=True)
    kind, why, rec = execute(node, chain, tr, t_end, q_target, T0, ia, dev)
    print('\n================ RESULT: %s ================' % kind.upper())
    if why:
        print(why)
    return kind, why, rec


def run_goto(node, chain, uchain, a, out_dir, q_real, app):
    """--goto: joint move to the given joints. The model predicts the pose the app will show there; afterwards
    the app pose is compared with the model (and the URDF) for the joints the arm really reached."""
    q_goal = np.radians(a.goto)
    bad = [j for j, v in zip(rac.ARM_JOINTS, q_goal) if not chain.limits[j][0] <= v <= chain.limits[j][1]]
    if bad:
        sys.exit('Goal joints outside the limits: %s' % ', '.join(bad))
    dq = np.degrees(np.abs(q_goal - q_real)).max()
    if dq < 1e-3:
        sys.exit('The arm is already at the goal joints.')
    n = math.ceil(max(RAMP_MIN_S, 1.875 * dq / a.joint_speed) / DT_S)       # min-jerk peak speed = 1.875 x average
    u = np.arange(n + 1)[:, None] / n
    t, Q = np.arange(n + 1) * DT_S, q_real + (10 * u**3 - 15 * u**4 + 6 * u**5) * (q_goal - q_real)
    T_goal = tool(chain, q_goal)
    print('\n---- command: joint move ----')
    print('joints from [deg]  : %s' % ' '.join('%.3f' % v for v in np.degrees(q_real)))
    print('joints to   [deg]  : %s' % ' '.join('%.3f' % v for v in a.goto))
    print('largest %.3f deg, %.2f s, peak %.1f deg/s' % (dq, t[-1], a.joint_speed))
    print('%s predicts the app will show: %s' % (a.label, ' '.join('%.3f' % v for v in pose_row(T_goal))))
    if chain is not uchain:
        print('URDF predicts                  : %s  (%.3f um apart)' % (' '.join('%.3f' % v for v in pose_row(tool(uchain, q_goal))),
                                                                    np.linalg.norm(tool(uchain, q_goal)[:3, 3] - T_goal[:3, 3]) * 1e6))
    print('\n================ CHECKS ================')
    nfail, M, vtool = check_plan(node, chain, node.urdf, t, Q, None, 100 * u[:, 0], None, 0.0, a, T_goal, unit='% of the move')
    print('Duration %.2f s, %d points, one every %.0f ms' % (t[-1], len(t), DT_S * 1000))
    write_rows(os.path.join(out_dir, 'planned.csv'), ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'tool_mms', 'sigma_min'],
               [[t[k], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), vtool[k], M[k, 0]] for k, q in enumerate(Q)])
    if nfail or a.check_only:
        return 1 if nfail else 0

    if lpf_check(chain, Q, a):
        print('RESULT: NOT runnable (the points sent with --lpf-comp).')
        return 1
    kind, why, rec = preview_and_go(node, chain, trajectory(t, Q, a.real), t[-1], q_real, q_goal, T_goal, None, a, 'Moving the joints ...')
    if not rec:
        return 0 if kind == 'cancelled' else 1
    tm = np.array([r[0] for r in rec]); qe = np.array([[r[1][j] for j in rac.ARM_JOINTS] for r in rec])
    write_rows(os.path.join(out_dir, 'executed.csv'), ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm'],
               [[ti - tm[0], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000)] for ti, q in zip(tm, qe)])
    q_end = qe[tm > tm[-1] - 0.3].mean(0)
    print('\n---- joints [deg] ----')
    print('joint   commanded    reached      error')
    for i in range(6):
        print('J%d   %9.3f  %9.3f  %+9.4f' % (i + 1, a.goto[i], np.degrees(q_end[i]), np.degrees(q_end[i] - q_goal[i])))
    if not a.real:
        print('\nThis was the mock arm: it reaches the joints exactly, so there is no real pose to compare with.')
        return 0 if kind == 'arrived' else 1
    print('\nNow read the end pose in the controller app.')
    end_app = read_app_pose('Type x y z rx ry rz from the app (Enter to skip): ')
    if end_app is None:
        print('No app pose typed, so no model check.')
        return 0 if kind == 'arrived' else 1
    models = [(a.label, chain)] + ([('URDF', uchain)] if chain is not uchain else [])
    print('\n---- app pose vs model FK of the reached joints (error = app - FK) ----')
    print('%-6s %11s' % ('', 'app') + ''.join(' %13s %11s' % (n, 'error') for n, _ in models))
    rows = [pose_row(tool(c, q_end)) for _, c in models]
    for i, n in enumerate(['x', 'y', 'z', 'rx', 'ry', 'rz']):
        print('%-6s %11.3f' % (n, end_app[i]) + ''.join(' %13.3f %+11.3f' % (r[i], end_app[i] - r[i] if i < 3 else wrap180(end_app[i] - r[i])) for r in rows))
    for n, c in models:
        T = tool(c, q_end)
        dp = np.linalg.norm(end_app[:3] - T[:3, 3] * 1000)
        dr = math.degrees(rac.rot_angle(T[:3, :3].T @ app_R(end_app)))
        print('%-10s %.3f mm, %.4f deg -> %s (pass limit %g mm, %g deg)' % (n, dp, dr, 'PASS' if dp <= a.pass_mm and dr <= a.pass_deg else 'FAIL', a.pass_mm, a.pass_deg))
    print('Repeat at other joint angles: an error that follows the posture is model error (DH, joint zeros, TCP).')
    return 0 if kind == 'arrived' else 1


def rest_samples(tm, qe, q_final, tol_deg=0.02, t_min=-np.inf):
    """Indices of the recorded samples at rest on q_final (every joint within tol_deg), the LAST 0.3 s of that rest, and
    the time of its last sample. Found from the data, not from the clock: the controller's real playback rate is
    between 24 and 26.5 ms per point (fits to the 15/16 Nov runs), so clock-based windows can be off by seconds."""
    at = np.all(np.degrees(np.abs(qe - q_final)) < tol_deg, axis=1) & (tm > t_min)    # after the motion: a circle's
    if not at.any():                                                                     # end = the start of its hold
        return None, None
    t_last = tm[at][-1]
    return at & (tm > t_last - 0.3), t_last


def tail_note(rest_s):
    return ('  (real arm: after the motion the arm rests %.1f s at the end (it trails the command, then settles), then turns J6 by '
            '%.1f deg. moveit_server ends a goal as soon as the arm is within 0.2 deg of the last point, so this stops it from '
            'ending the motion early; J6 is turned back by a separate small move afterwards)' % (rest_s, END_EXIT_J6_DEG))


NOT_BACK_NOTE = ('\n[STOP] The move did not arrive, so NOTHING else is sent: no J6 turn-back. (Before 24 Nov the turn-back ran here too and '
                 'drove ALL joints slowly from where the arm had stopped to the end point, along an unplanned joint path.) '
                 'The arm stays where it stopped: read the app, jog it by hand.')


def turn_j6_back(node, chain, q_from, q_to, a):
    """After a closed path on the real arm: one small joint move back from the J6 exit turn to the end of the lap.
    Positioning only: no trace, no dataset. Its last point differs from where the arm is, so the driver waits for it."""
    saved, node.trace_path, node.ds_meta = node.trace_path, None, None
    try:
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        q_from = np.array([node.js[j] for j in rac.ARM_JOINTS])      # where the arm really is (the exit may be cut short)
        T = max(RAMP_MIN_S, np.degrees(np.abs(q_to - q_from)).max() / RAMP_DEGS)
        n = math.ceil(T / DT_S)
        # hold long enough that moveit_server is still SENDING when the ramp ends: its done check starts only then,
        # with the arm already at q_to, so this move cannot be cut short
        nh = max(int(round(HOLD_S / DT_S)), math.ceil((n * DT_S + STREAM_MARGIN_S) / SEND_S_PER_POINT_MIN) - n - 1)
        u = np.arange(n + 1)[:, None] / n
        Q_b = np.vstack([q_from + (10 * u**3 - 15 * u**4 + 6 * u**5) * (q_to - q_from), np.tile(q_to, (nh, 1))])
        t_b = np.arange(len(Q_b)) * DT_S
        print('\nTurning J6 back %.2f deg to the end of the motion (separate small move, not part of the experiment) ...'
              % np.degrees(abs(q_to[5] - q_from[5])), flush=True)
        kind, why, _ = execute(node, chain, trajectory(t_b, Q_b, a.real), t_b[-1], q_to, tool(chain, q_to), None)
        print('J6 back: %s%s' % (kind.upper(), (' (%s)' % why) if why else ''))
        return kind == 'arrived'
    finally:
        node.trace_path = saved


def run_line_circle(node, chain, uchain, a, out_dir, q_real, app):
    """--line-circle PLANE R: ONE trajectory from the arm's ACTUAL joints, whose MY-model FK is the circle CENTRE: a
    straight line along u (+X for XY and XZ, +Y for YZ) to the radius point S = C + R u, ending at speed 0 at S (the
    direction turns 90 deg there; no pause, still one command), then one full circle S -> S. Orientation held (MY FK of
    the actual joints). Every joint sent is MY model's IK, seeded with the previous one (the first with the actual joints)."""
    plane, R = a.line_circle[0].upper(), float(a.line_circle[1])
    e1, e2 = (np.array(v, float) for v in PLANES[plane])
    T_now = tool(chain, q_real)
    C = T_now[:3, 3] * 1000
    sp = dict(plane=plane, R=R, C=C, R0=T_now[:3, :3], e1=e1, e2=e2, n=np.cross(e1, e2), dirn=1 if a.dir == 'ccw' else -1,
              phi0=0.0, laps=1)
    ia = int(np.argmax(np.abs(e1)))                                  # u = e1: +X for XY / XZ, +Y for YZ
    print('\n---- command: line centre -> radius point, then ONE full circle (one trajectory) ----')
    print('centre = MY FK of the actual joints: %s mm (app pose: %s, %.3f mm apart = MY model vs the app, ignored)'
          % (' '.join('%.3f' % v for v in C), ' '.join('%.3f' % v for v in app[:3]) if app is not None else '-',
             np.linalg.norm(C - app[:3]) if app is not None else 0.0))
    print('plane %s, R = %g mm, u = +%s, %s; orientation held at MY FK of the actual joints; trapezoid %g mm/s, %g mm/s^2'
          % (plane, R, 'XYZ'[ia], 'CCW' if sp['dirn'] > 0 else 'CW', a.vmax, a.amax))
    t1, Q1, f1, s1 = plan_line(chain, q_real, ia, R, a)
    print('\n================ CHECKS: the line centre -> radius point ================')
    nfail = check_plan(node, chain, node.urdf, t1, Q1, f1, s1, ia, R, a, T_now)[0]
    if f1 is not None or len(Q1) < 2:
        print('RESULT: NOT runnable (the line).')
        return 1
    t2, Q2, f2, s2, phi = plan_circle(chain, Q1[-1], sp, a)
    print('\n================ CHECKS: the circle ================')
    nfail += check_plan(node, chain, node.urdf, t2, Q2, f2, s2, None, 0.0, a, tool(chain, Q2[0]), unit='mm of arc', circ=sp)[0]
    if len(Q2) < 3:
        print('RESULT: NOT runnable (the circle).')
        return 1
    jump = np.degrees(np.abs(Q2[0] - Q1[-1])).max()
    print('%s junction at the radius point: line end vs circle start joints %.2e deg (speed 0 there on both sides)'
          % ('[PASS]' if jump < 1e-3 else '[FAIL]', jump))
    nfail += int(jump >= 1e-3)
    t = np.concatenate([t1, t1[-1] + t2[1:]])
    Q = np.vstack([Q1, Q2[1:]])
    P_plan = np.vstack([[np.hstack([C + e1 * sk, pose_row(T_now)[3:]]) for sk in s1[:len(t1)]],
                        [pose_row(circle_T(sp, ph)) for ph in phi[1:len(t2)]]])
    print('Duration %.2f s (line %.2f s + circle %.2f s), %d points, one every %.0f ms' % (t[-1], t1[-1], t2[-1], len(t), DT_S * 1000))
    write_rows(os.path.join(out_dir, 'planned.csv'), ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'part'],
               [[t[k], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), 0.0 if k < len(t1) else 1.0] for k, q in enumerate(Q)])
    if nfail or a.check_only:
        print('RESULT: %s' % ('NOT runnable (%d failure(s))' % nfail if nfail else 'motion is allowed (check only, nothing moved)'))
        return 1 if nfail else 0
    t_all, Q_all, t_ramp, t_hold = with_ramp(t, Q, q_real, a.real)
    print('Ramp %.2f s, hold %.2f s, then the line and the circle (%.2f s).%s' % (t_ramp, t_hold, t[-1], hold_note(a, t_hold)))
    tail = bool(a.real or FORCE_END_TAIL)
    nr = 0
    if tail:
        t_all, Q_all, nr, _ = end_tail(t_all, Q_all)
        print(tail_note(nr * DT_S))
    node.ds_meta = dataset_meta('circle', t_all, Q_all, a.real, t_ramp, t_hold, t, P_plan, rest_s=nr * DT_S)
    k_circ = node.ds_meta['n_pre'] + len(t1) - 1                     # first circle point = the radius point S
    node.ds_meta['extra'] = dict(circle_centre_model_mm=[float(v) for v in C], circle_radius_mm=R, circle_start_from='joints',
                                 line_then_circle=True, circle_start_cmd=float(node.ds_meta['t_cmd'][k_circ]),
                                 radius_point_model_mm=[float(v) for v in C + R * e1], plane=plane)

    def dev(q):                                                      # off the path: the nearer of the line and the circle
        l_ = off_line(chain, q, T_now, ia)[1]
        c_ = circle_dev(chain, q, sp)[:2]
        return l_ if max(abs(l_[0]), abs(l_[1])) < max(abs(c_[0]), abs(c_[1])) else c_
    if lpf_check(chain, Q_all, a):
        print('RESULT: NOT runnable (the points sent with --lpf-comp).')
        return 1
    kind, why, rec = preview_and_go(node, chain, trajectory(t_all, Q_all, a.real), t_all[-1], q_real, Q_all[-1], T_now, None, a,
                                    'Moving: line to the radius point, then the circle, in one go ...', dev=dev)
    if tail and rec:
        if kind != 'arrived':
            print(NOT_BACK_NOTE)
        elif not turn_j6_back(node, chain, Q_all[-1], Q[-1], a):
            kind, why = 'failed', (why or '') + ' | J6 was NOT turned back after the move: read the app and check before going on.'
    if not rec:
        return 0 if kind == 'cancelled' else 1
    tm = np.array([r[0] for r in rec]); qe = np.array([[r[1][j] for j in rac.ARM_JOINTS] for r in rec])
    tm = tm - tm[0]
    rows = [[ti, *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), *[v * 1.0 for v in circle_dev(chain, q, sp)]] for ti, q in zip(tm, qe)]
    write_rows(os.path.join(out_dir, 'executed.csv'), ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] +
               ['x_mm', 'y_mm', 'z_mm', 'radial_mm', 'plane_mm', 'ori_deg'], rows)
    sel, _ = rest_samples(tm, qe, Q[-1], t_min=t_ramp + t_hold + 0.9 * t[-1])
    q_end = qe[sel].mean(0) if sel is not None else qe[-1]
    if sel is None:
        print('[WARN] no recorded sample rests on the last point (within 0.02 deg): the move may not have finished.')
    T_end = tool(chain, q_end)
    D = (T_end[:3, 3] - T_now[:3, 3]) * 1000
    print('\n---- MY model, controller joints (model answering itself): end - centre %s mm, |d| %.3f (R %g), out of plane %+.4f mm, '
          'orientation %.4f deg ----' % (' '.join('%+.3f' % v for v in D), np.linalg.norm(D), R, D @ sp['n'],
                                       math.degrees(rac.rot_angle(T_now[:3, :3].T @ T_end[:3, :3]))))
    return 0 if kind == 'arrived' else 1


def run_circle(node, chain, uchain, a, out_dir, q_real, app):
    """--circle: one continuous circle. Plan + check every sample, then ONE trajectory (ramp, hold, circle). The model answers
    itself on the controller joints (how well the circle was followed); the test of the model is the app pose at the end."""
    sp = circle_spec(a)
    if getattr(a, 'start_from', 'pose') == 'joints':
        # the circle starts at the arm's ACTUAL joints: in MY model its first point is MY FK of those joints, the centre is
        # R back along the start direction, the orientation is MY FK's. The first joints sent = the joints the arm is at.
        T_now = tool(chain, q_real)
        u = sp['e1'] * math.cos(math.radians(sp['phi0'])) + sp['e2'] * math.sin(math.radians(sp['phi0']))
        c_app = sp['C'].copy()
        sp['C'], sp['R0'] = T_now[:3, 3] * 1000 - sp['R'] * u, T_now[:3, :3]
        print('\n---- start = the arm\'s ACTUAL joints (--start-from joints): no correction ramp ----')
        print('circle centre in MY model %s mm (given centre %s: %.3f mm apart = MY model vs the app at this pose)'
              % (' '.join('%.3f' % v for v in sp['C']), ' '.join('%.3f' % v for v in c_app), np.linalg.norm(sp['C'] - c_app)))
    print('\n---- command: circle ----')
    print('plane %s (constant %s), R = %g mm, %s about the plane normal, phi0 = %g deg, %g lap(s)'
          % (sp['plane'], 'xyz'[int(np.argmax(np.abs(sp['n'])))], sp['R'], 'CCW' if sp['dirn'] > 0 else 'CW', sp['phi0'], sp['laps']))
    print('centre %s mm, orientation held at rx ry rz = %s deg' % (' '.join('%.3f' % v for v in sp['C']),
                                                                   ' '.join('%.3f' % v for v in np.degrees(rac.R_to_rpy(sp['R0'])))))
    print('profile: %s over %.1f mm of arc' % ('trapezoid %g mm/s, %g mm/s^2' % (a.vmax, a.amax) if a.profile == 'trapezoid'
                                               else 'quintic %g s' % a.tend, 2 * math.pi * sp['R'] * sp['laps']))
    t, Q, fail, s_mm, phi = plan_circle(chain, q_real, sp, a)
    if len(t) < 3:
        sys.exit('The start point of the circle is not reachable from the arm pose (IK fails at once).')
    jump = np.degrees(np.abs(Q[0] - q_real)).max()
    print('first circle point vs the arm now: largest joint %.3f deg, tool %.3f mm'
          % (jump, np.linalg.norm(tool(chain, Q[0])[:3, 3] - tool(chain, q_real)[:3, 3]) * 1000))
    if jump > Q0_MAX_DEG:
        sys.exit('The arm is %.2f deg (limit %g) away from the start point of the circle. Position the arm at the start point first.'
                 % (jump, Q0_MAX_DEG))
    print('\n================ CHECKS ================')
    nfail, M, vtool = check_plan(node, chain, node.urdf, t, Q, fail, s_mm, None, 0.0, a, tool(chain, Q[0]), unit='mm of arc', circ=sp)
    print('Duration %.2f s, %d points, one every %.0f ms' % (t[-1], len(t), DT_S * 1000))
    dev = [circle_dev(chain, q, sp) for q in Q]
    write_rows(os.path.join(out_dir, 'planned.csv'),
               ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'arc_mm', 'radial_um', 'plane_um', 'ori_mdeg', 'tool_mms', 'sigma_min'],
               [[t[k], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), s_mm[k], dev[k][0] * 1000, dev[k][1] * 1000, dev[k][2] * 1000, vtool[k], M[k, 0]]
                for k, q in enumerate(Q)])
    if nfail or a.check_only:
        return 1 if nfail else 0

    t_all, Q_all, t_ramp, t_hold = with_ramp(t, Q, q_real, a.real)
    # real arm: the stamps are REAL_STAMP_S apart, not DT_S, so the real timeline is longer than the plan
    t_circle = (t_ramp + t_hold - HOLD_S / 2) * (REAL_STAMP_S / DT_S if a.real else 1.0)   # samples after this belong to the circle
    print('Ramp to the start point %.2f s, hold %.2f s, then the circle (%.2f s).%s' % (t_ramp, t_hold, t[-1], hold_note(a, t_hold)))
    closed = bool(a.real or FORCE_END_TAIL)                      # real arm: end tail (see END_EXIT_J6_DEG)
    t_lap_end = t_ramp + t_hold + t[-1]                          # end of the lap on the command clock
    nr = 0
    if closed:
        t_all, Q_all, nr, nx = end_tail(t_all, Q_all)
        print(tail_note(nr * DT_S))
    node.ds_meta = dataset_meta('circle', t_all, Q_all, a.real, t_ramp, t_hold, t,
                                np.array([pose_row(circle_T(sp, ph)) for ph in phi[:len(t)]]), rest_s=nr * DT_S)
    node.ds_meta['extra'] = dict(circle_centre_model_mm=[float(v) for v in sp['C']], circle_radius_mm=sp['R'],
                                 circle_start_from=getattr(a, 'start_from', 'pose'))
    if lpf_check(chain, Q_all, a):
        print('RESULT: NOT runnable (the points sent with --lpf-comp).')
        return 1
    kind, why, rec = preview_and_go(node, chain, trajectory(t_all, Q_all, a.real), t_all[-1], q_real, Q_all[-1], tool(chain, Q[0]), None, a,
                                    'Moving round the circle in one go ...', dev=lambda q: circle_dev(chain, q, sp)[:2])
    if closed and rec:
        if kind != 'arrived':
            print(NOT_BACK_NOTE)
        elif not turn_j6_back(node, chain, Q_all[-1], Q[-1], a):
            kind, why = 'failed', (why or '') + ' | J6 was NOT turned back after the lap: read the app and check before going on.'
    if not rec:
        return 0 if kind == 'cancelled' else 1

    # ---- the circle really followed, from the controller joints through the model
    tm = np.array([r[0] for r in rec]); qe = np.array([[r[1][j] for j in rac.ARM_JOINTS] for r in rec])
    tm = tm - tm[0]
    sel_rest, t_rest_end = rest_samples(tm, qe, Q[-1], t_min=t_ramp + t_hold + 0.9 * t[-1]) if closed else (None, None)
    rows = []
    for ti, q in zip(tm, qe):
        r_, p_, o_ = circle_dev(chain, q, sp)
        in_lap = ti >= t_circle and (not closed or t_rest_end is None or ti <= t_rest_end)
        rows.append([ti, *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), r_ * 1000, p_ * 1000, o_ * 1000, 1.0 if in_lap else 0.0])
    rows = np.array(rows)
    write_rows(os.path.join(out_dir, 'executed.csv'),
               ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'radial_um', 'plane_um', 'ori_mdeg', 'on_circle'], rows)
    on = rows[rows[:, 13] > 0.5]                            # column 13 = on_circle flag (10 = radial, 11 = plane, 12 = ori)
    if len(on) == 0:
        print('WARNING: no recorded sample is flagged on the circle (t_circle %.2f s, recording %.2f s long)' % (t_circle, rows[-1, 0]))
        on = rows
    if closed:                                              # the rest at the end of the lap, before the J6 turn
        q_end = qe[sel_rest].mean(0) if sel_rest is not None else qe[-1]
        if sel_rest is None:
            print('[WARN] no recorded sample rests on the last lap point (within 0.02 deg): the lap may not have finished.')
    else:
        q_end = qe[tm > tm[-1] - 0.3].mean(0)
    T_start, T_end = tool(chain, Q[0]), tool(chain, q_end)
    src = 'controller joints' if a.real else 'mock arm joints'
    print('\n---- circle followed, from the %s through the %s (model answering itself) ----' % (src, a.label))
    print('worst on the circle: radial %.3f um | out of plane %.3f um | orientation %.3f mdeg'
          % (np.abs(on[:, 10]).max(), np.abs(on[:, 11]).max(), on[:, 12].max()))
    print('end vs start of the circle: tool %.3f um, orientation %.4f mdeg, largest joint %.4f deg'
          % (np.linalg.norm(T_end[:3, 3] - T_start[:3, 3]) * 1e6, math.degrees(rac.rot_angle(T_start[:3, :3].T @ T_end[:3, :3])) * 1000,
             np.degrees(np.abs(q_end - Q[0])).max()))
    print('Recorded %d samples over %.2f s (planned %.2f s including the ramp, plus settling)' % (len(rows), rows[-1, 0], t_all[-1]))

    # ---- the controller app's own numbers
    if a.real:
        print('\nNow read the end pose in the controller app.')
        end_app = read_app_pose('Type x y z rx ry rz from the app (Enter to skip): ')
        if end_app is not None and app is not None:
            moved_table('REAL: end vs start of the circle, from the controller app (a full lap returns to the start: error = moved)',
                        app, end_app, np.zeros(6))
            verdict(np.linalg.norm(end_app[:3] - app[:3]), math.degrees(rac.rot_angle(app_R(app).T @ app_R(end_app))), a, 0.0)
        else:
            print('No app pose typed, so no closing result.')
    else:
        print('\nThis was the mock arm: it follows the command almost perfectly, so these numbers check the plan, not the robot.')
    return 0 if kind == 'arrived' else 1


# =============================================================== report
def pose_row(T):
    return np.hstack([T[:3, 3] * 1000, np.degrees(rac.R_to_rpy(T[:3, :3]))])


def moved_table(title, p0, p1, want):
    names = ['x [mm]', 'y [mm]', 'z [mm]', 'rx [deg]', 'ry [deg]', 'rz [deg]']
    print('\n---- %s ----' % title)
    print('            %11s %11s %11s %11s %11s' % ('start', 'end', 'moved', 'commanded', 'error'))
    for i, n in enumerate(names):
        mv = p1[i] - p0[i] if i < 3 else wrap180(p1[i] - p0[i])
        print('%-10s  %11.3f %11.3f %+11.3f %+11.3f %+11.3f' % (n, p0[i], p1[i], mv, want[i], mv - want[i]))


def read_app_pose(text):
    try:
        line = input(text).strip()
    except EOFError:
        line = ''
    if not line:
        return None
    v = [float(x) for x in line.replace(',', ' ').split()]
    if len(v) != 6:
        sys.exit('Expected 6 numbers: x y z rx ry rz')
    print('typed: %s' % ' '.join('%.3f' % x for x in v))
    return np.array(v)


def app_R(p):
    return rac.rpy_to_R(*np.radians(p[3:6]))


def verdict(dp, dr, a, fk_err):
    """REACHED / NOT REACHED from the end error, and how to read it."""
    ok = dp <= a.pass_mm and dr <= a.pass_deg
    print('\nend error: %.3f mm, %.3f deg | pass limit: %g mm, %g deg' % (dp, dr, a.pass_mm, a.pass_deg))
    print('RESULT: %s the desired end pose' % ('REACHED' if ok else 'NOT REACHED'))
    print('Start FK error was %.3f mm (first estimate of the end error). Repeat the run: a repeatable offset '
          'is model error (DH, joint zeros, TCP), one that changes is robot or servo noise.' % fk_err)


def write_rows(path, names, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(names)
        for r in rows:
            w.writerow(['' if v != v else ('%d' % v if isinstance(v, int) else '%.6f' % v) for v in r])


# =============================================================== main
def get_args(doc=__doc__):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--joints', type=float, nargs=6, default=START_JOINTS_DEG, metavar='DEG', help='J1..J6 from the controller app')
    ap.add_argument('--pose', type=float, nargs=6, metavar='V', help='x y z rx ry rz from the controller app')
    ap.add_argument('--no-pose', action='store_true', help='RViz only: no app pose, use the URDF FK of the joints')
    ap.add_argument('--move', nargs=2, metavar=('AXIS', 'MM'), help='axis and distance from the start pose, for example X +100')
    ap.add_argument('--axis', default=MOVE_AXIS, choices=list('XYZxyz'), help='with --end: the axis')
    ap.add_argument('--end', type=float, help='instead of --move: end value of the axis, in the app numbers [mm]')
    ap.add_argument('--goto', type=float, nargs=6, metavar='DEG', help='instead of --move: joint move to these J1..J6')
    ap.add_argument('--joint-speed', type=float, default=GOTO_DEGS, help='--goto: peak joint speed [deg/s]')
    ap.add_argument('--line-circle', nargs=2, metavar=('PLANE', 'R_MM'),
                    help='ONE trajectory from the actual joints (= the centre, MY FK): line along +X (XY, XZ) or +Y (YZ) to the '
                         'radius point, speed 0 there, then one full circle; --dir sets the direction')
    ap.add_argument('--circle', nargs=2, metavar=('PLANE', 'R_MM'), help='instead of --move: one continuous circle, plane XY / XZ / YZ and radius [mm]; needs --centre')
    ap.add_argument('--centre', type=float, nargs=6, metavar='V', help='--circle: centre x y z [mm] and the orientation rx ry rz [deg] held on the circle')
    ap.add_argument('--dir', default='ccw', choices=['ccw', 'cw'], type=str.lower, help='--circle: counter-clockwise / clockwise about the plane normal')
    ap.add_argument('--phi0', type=float, default=0.0, help='--circle: start angle [deg]')
    ap.add_argument('--laps', type=float, default=1.0, help='--circle: number of laps')
    ap.add_argument('--trace', metavar='CSV', help='record the real joint feedback during the move (ramp, motion, settling) to this CSV, resampled at --trace-hz')
    ap.add_argument('--status-ip', metavar='IP', help='--trace: ALSO read the controller status stream (READ-ONLY TCP, '
                    'port 10000, nothing is sent) and trace from it: it keeps coming while moveit_server streams the '
                    'trajectory, when /joint_states goes silent. Real arm: 192.168.0.50')
    ap.add_argument('--status-port', type=int, default=jsr.STATUS_PORT, help='--status-ip port (default %(default)s)')
    ap.add_argument('--start-from', choices=['pose', 'joints'], default='pose',
                    help='--move / --circle: pose (default) = correct the joints so MY model sits on the app pose first (a small '
                         'ramp that moves the real tool by the model error); joints = start the path at the actual joints, '
                         'built in MY model from MY FK of them (no ramp jump)')
    ap.add_argument('--trace-hz', type=float, default=TRACE_HZ, help='--trace grid rate [Hz] (default %(default)s; feedback arrives at ~125 Hz on the real arm)')
    ap.add_argument('--out-dir', help='folder for report.txt, planned.csv, executed.csv (default: <results>/<time>_<axis>_<rviz|real>)')
    ap.add_argument('--profile', default=PROFILE, choices=['trapezoid', 'quintic'])
    ap.add_argument('--vmax', type=float, default=VMAX_MMS, help='trapezoid speed [mm/s]')
    ap.add_argument('--amax', type=float, default=AMAX_MMS2, help='trapezoid acceleration [mm/s^2]')
    ap.add_argument('--tend', type=float, default=T_END_S, help='quintic duration [s]')
    ap.add_argument('--real', action='store_true', help='the REAL arm (moveit_server running)')
    ap.add_argument('--lpf-comp', type=float, default=0.0, metavar='HZ',
                    help='real arm: send plan + dq/dt / (2 pi HZ) so that the driver\'s servo low-pass (0.5 Hz in moveit_server.cpp) '
                         'outputs the plan; 0 = off (default)')
    ap.add_argument('--real-cap-mms', type=float, default=REAL_MAX_MMS,
                    help='real arm tool-speed cap [mm/s] (default %(default)s, at most ' + '%g' % REAL_CAP_CEIL_MMS + ')')
    ap.add_argument('--check-only', action='store_true', default=DRY_RUN, help='dry run: plan and check, do not move')
    ap.add_argument('--pass-mm', type=float, default=PASS_MM, help='REACHED if the end position is within this [mm]')
    ap.add_argument('--pass-deg', type=float, default=PASS_DEG, help='and the end orientation within this [deg]')
    a = ap.parse_args()
    if a.lpf_comp < 0 or (a.lpf_comp > 0 and not a.real):
        ap.error('--lpf-comp is for the real arm (the mock arm has no filter) and must be >= 0')
    if not 0 < a.real_cap_mms <= REAL_CAP_CEIL_MMS:
        ap.error('--real-cap-mms must be > 0 and <= %g' % REAL_CAP_CEIL_MMS)
    if a.pose is None and not a.no_pose and a.joints == START_JOINTS_DEG:
        a.pose = START_POSE_APP
    if a.real and a.pose is None:
        ap.error('--real needs the controller app pose (--pose or START_POSE_APP)')
    if a.real and a.no_pose:
        ap.error('--no-pose is for RViz only')
    if sum([bool(a.move), a.end is not None, a.goto is not None, a.circle is not None, a.line_circle is not None]) > 1:
        ap.error('give one of --move, --end, --goto, --circle, --line-circle')
    if a.line_circle is not None:
        try:
            ok = a.line_circle[0].upper() in PLANES and float(a.line_circle[1]) > 0
        except ValueError:
            ok = False
        if not ok:
            ap.error('--line-circle needs a plane XY / XZ / YZ and a radius > 0')
        a.axis = 'L'                                   # no axis: line + circle
        return a
    if a.circle is not None:
        try:
            ok = a.circle[0].upper() in PLANES and float(a.circle[1]) > 0 and a.laps > 0
        except ValueError:
            ok = False
        if not ok or a.centre is None:
            ap.error('--circle needs a plane XY / XZ / YZ, a radius > 0 and --centre x y z rx ry rz (laps > 0)')
        a.axis = 'C'                                   # no axis: a circle
        return a
    if a.goto is not None:
        a.axis = 'J'                                   # no axis: a joint move
        return a
    a.move_mm = MOVE_MM
    if a.move:
        a.axis = a.move[0]
        try:
            a.move_mm = float(a.move[1])
        except ValueError:
            ap.error('--move needs an axis and a distance, for example X +100')
    a.axis = a.axis.upper()
    if a.axis not in ('X', 'Y', 'Z'):
        ap.error('the axis must be X, Y or Z')
    return a


def run(a, out_dir, model=None):
    """model(urdf_xml) -> a chain like rac.UrdfChain (fk, limits). None = the URDF itself."""
    global LPF_COMP_HZ
    LPF_COMP_HZ = float(getattr(a, 'lpf_comp', 0.0)) if a.real else 0.0
    rclpy.init()
    node = rac.AxisCheck()
    node.trace_path, node.trace_real, node.trace_raw = getattr(a, 'trace', None), a.real, None
    node.trace_hz = getattr(a, 'trace_hz', TRACE_HZ)
    node.ds_dir, node.ds_meta = out_dir, None          # dataset_raw/ goes into this move's own folder
    node.status = None
    if node.trace_path:
        node.create_subscription(JointState, '/joint_states', lambda msg: trace_cb(node, msg), 500)
        if getattr(a, 'status_ip', None):
            print('--status-ip: connecting READ-ONLY to the controller status stream %s:%d (nothing is sent) ...'
                  % (a.status_ip, a.status_port))
            node.status = jsr.StatusReader(a.status_ip, a.status_port)
            why = node.status.start()
            if why is None and not node.status.wait_first(2.0):
                why = 'connected, but no %s arrived in 2 s (%s)' % (jsr.JOINT_KEY, node.status.error or 'fields: %s'
                                                                    % (node.status.keys or 'none'))
            if why:
                print('[WARN] --status-ip: %s. Tracing from /joint_states only (the motion is not affected).' % why)
                node.status.close(); node.status = None
            else:
                print('--status-ip: controller stream OK, joints now %s deg' % ' '.join('%.3f' % v for v in node.status.last[1]))
    try:
        node.wait_for(lambda: node.urdf is not None and node.js is not None, 15, '/robot_description and /joint_states')
        time.sleep(1.0); rclpy.spin_once(node, timeout_sec=0.2)      # ROS discovery of node names lags the topics
        names = [n for n, _ in node.get_node_names_and_namespaces()]
        if a.real:
            if 'moveit_server' not in names:
                sys.exit('--real: moveit_server is not running, there is no real arm to move.')
        else:
            rac.ensure_simulation(node)
        mode = 'REAL ARM' if a.real else 'RViz mock arm'
        print('\n================ AXIS MOVE: %s ================' % mode)

        # ---- the model: the complete URDF, or the one given
        uchain = rac.UrdfChain(node.urdf, rac.BASE, rac.TOOL)
        chain = model(node.urdf) if model else uchain
        if model:
            print('\n---- %s as used ----' % a.label)
            chain.describe()
        else:
            print('\n---- URDF chain as used (xyz [m], rpy [rad], from /robot_description) ----')
            root = ET.fromstring(node.urdf)
            by = {j.get('name'): j for j in root.findall('joint')}
            for name, _, _ in chain.steps:
                o = by[name].find('origin')
                print('%-16s xyz %-28s rpy %s' % (name, o.get('xyz'), o.get('rpy')))
        ideal = rac.UrdfChain(node.urdf.replace('-1.185E-05', '0').replace('1.5708', repr(math.pi / 2)), rac.BASE, rac.TOOL)

        # ---- start pose, app vs URDF
        q_typed = np.radians(a.joints)
        lim_bad = [j for j, v in zip(rac.ARM_JOINTS, q_typed) if not chain.limits[j][0] <= v <= chain.limits[j][1]]
        if lim_bad:
            sys.exit('Start joints outside the URDF limits: %s' % ', '.join(lim_bad))
        T_typed = tool(chain, q_typed)
        print('\n---- start pose ----')
        print('app joints [deg]   : %s' % ' '.join('%.3f' % v for v in a.joints))
        print('%-19s: %s' % (a.label + ' FK of joints', ' '.join('%.3f' % v for v in pose_row(T_typed))))
        if model:
            print('%s vs URDF here: %.3f um' % (a.label, np.linalg.norm(T_typed[:3, 3] - tool(uchain, q_typed)[:3, 3]) * 1e6))
        else:
            d_exact = np.linalg.norm(T_typed[:3, 3] - tool(ideal, q_typed)[:3, 3]) * 1e6
            print('-0.012 mm at J4 and 1.5708 vs pi/2 change the tool here by %.3f um' % d_exact)
        app = np.array(a.pose) if a.pose is not None else None
        fk_err = 0.0
        if app is not None:
            dp = fk_err = np.linalg.norm(app[:3] - T_typed[:3, 3] * 1000)
            dr = math.degrees(rac.rot_angle(app_R(app).T @ T_typed[:3, :3]))
            print('app pose           : %s' % ' '.join('%.3f' % v for v in app))
            print('%-19s: %.3f mm, %.3f deg  <- the model error at this pose' % ('app vs ' + a.label, dp, dr))
            if dp > APP_FAIL_MM or dr > APP_FAIL_DEG:
                sys.exit('The app pose and joints do not agree with the URDF (limit %g mm, %g deg). Copied at different moments, '
                         'or the tool (TCP) selected in the app is not the gripper tip.' % (APP_FAIL_MM, APP_FAIL_DEG))
            if dp > APP_WARN_MM:
                print('[WARN] more than %g mm: check the tool (TCP) selected in the app' % APP_WARN_MM)

        # ---- get to the start
        if a.real:
            q_now = np.array([node.js[j] for j in rac.ARM_JOINTS])
            off = np.degrees(np.abs(q_now - q_typed))
            if off.max() > REAL_JOINT_TOL_DEG:
                sys.exit('The arm is not at the typed start: J%d is %.2f deg away (limit %.1f). Controller joints [deg]: %s'
                         % (off.argmax() + 1, off.max(), REAL_JOINT_TOL_DEG, ' '.join('%.3f' % v for v in np.degrees(q_now))))
        elif not a.check_only:
            print('Moving the MOCK arm to the start ...', flush=True)
            travel = max(abs(q_typed[i] - node.js[j]) for i, j in enumerate(rac.ARM_JOINTS))
            dur = max(2.0, travel / 0.5)
            tr = JointTrajectory(); tr.joint_names = rac.ARM_JOINTS
            pt = JointTrajectoryPoint(); pt.positions = [float(v) for v in q_typed]; pt.time_from_start = to_duration(dur)
            tr.points = [pt]
            node.wait_for(lambda: node.jtc.server_is_ready(), 10, 'controller action server')
            node.run_jtc(tr, dur + 15)
            node.wait_for(lambda: max(abs(node.js[j] - q_typed[i]) for i, j in enumerate(rac.ARM_JOINTS)) < 1e-5, 5, 'mock arm at the start')
        q_real = np.array([node.js[j] for j in rac.ARM_JOINTS]) if (a.real or not a.check_only) else q_typed.copy()
        if a.goto is not None:
            return run_goto(node, chain, uchain, a, out_dir, q_real, app)
        if a.circle is not None:
            return run_circle(node, chain, uchain, a, out_dir, q_real, app)
        if a.line_circle is not None:
            return run_line_circle(node, chain, uchain, a, out_dir, q_real, app)
        ia = 'XYZ'.index(a.axis)

        # ---- q0: the real joints + the correction that makes the model sit exactly on the app pose
        q0 = q_real.copy()
        if app is not None and getattr(a, 'start_from', 'pose') == 'joints':
            print('\n---- start = the arm\'s ACTUAL joints (--start-from joints): no correction ramp ----')
            print('The line is built in MY model from MY FK of the actual joints, so the first joints sent are the joints the '
                  'arm is at. MY FK vs the app here: %.3f mm (reported, the line is not shifted onto the app pose).'
                  % (np.linalg.norm(tool(chain, q_real)[:3, 3] * 1000 - app[:3])))
        elif app is not None:
            q0, err = solve_q0(chain, q_real, app)
            fix = np.degrees(q0 - q_real)
            print('\n---- q0: IK seeded with the real joints, solved to the app pose ----')
            print('correction [deg]   : %s' % ' '.join('%+.3f' % v for v in fix))
            if err > IK_TOL or np.abs(fix).max() > Q0_MAX_DEG:
                sys.exit('No small correction reaches the app pose (largest %.3f deg, limit %g, IK residual %.1e): wrong tool (TCP) '
                         'in the app, or close to a singularity. Not moved.' % (np.abs(fix).max(), Q0_MAX_DEG, err))
            print('model tool shift   : %.3f mm. The arm moves to q0 first, so its real pose shifts by about this.'
                  % (np.linalg.norm(tool(chain, q0)[:3, 3] - tool(chain, q_real)[:3, 3]) * 1000))
        T0 = tool(chain, q0)

        # ---- the move. An end value is in the app's numbers, so distance = end - app start.
        start_v = T0[ia, 3] * 1000
        dist = a.end - start_v if a.end is not None else a.move_mm
        if abs(dist) < 1e-3:
            sys.exit('Start and end of %s are the same.' % a.axis)
        print('\n---- command ----')
        print('%s from %.3f to %.3f mm = %+.3f mm, the other two axes and the orientation held' % (a.axis, start_v, start_v + dist, dist))
        print('profile: %s' % ('trapezoid %g mm/s, %g mm/s^2' % (a.vmax, a.amax) if a.profile == 'trapezoid' else 'quintic %g s' % a.tend))
        if app is not None:
            print('pass limit (chosen before the run): %g mm, %g deg' % (a.pass_mm, a.pass_deg))

        # ---- plan + checks
        t, Q, fail, s_mm = plan_line(chain, q0, ia, dist, a)
        if len(t) < 3:
            sys.exit('The start is singular or the first step is out of reach.')
        print('\n================ CHECKS ================')
        nfail, M, vtool = check_plan(node, chain, node.urdf, t, Q, fail, s_mm, ia, dist, a, T0)
        print('Duration %.2f s, %d points, one every %.0f ms' % (t[-1], len(t), DT_S * 1000))
        held = [i for i in range(3) if i != ia]
        rows = []
        for k, q in enumerate(Q):
            mv, h, o = off_line(chain, q, T0, ia)
            rows.append([t[k], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), mv, h[0] * 1000, h[1] * 1000, o * 1000, vtool[k], M[k, 0]])
        write_rows(os.path.join(out_dir, 'planned.csv'),
                   ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'moved_mm', 'd%s_um' % 'xyz'[held[0]], 'd%s_um' % 'xyz'[held[1]], 'ori_mdeg', 'tool_mms', 'sigma_min'], rows)
        if nfail or a.check_only:
            return 1 if nfail else 0

        # ---- preview + go
        t_all, Q_all, t_line = t, Q, 0.0
        if app is not None:
            t_all, Q_all, t_ramp, t_hold = with_ramp(t, Q, q_real, a.real)
            t_line = t_ramp + t_hold - HOLD_S / 2       # samples after this belong to the line (the hold absorbs the latency)
            print('Ramp to q0 %.2f s, hold %.2f s, then the line.%s' % (t_ramp, t_hold, hold_note(a, t_hold)))
            d_ = math.copysign(1.0, dist) * np.eye(3)[ia]
            P_plan = np.array([np.hstack([pose_row(T0)[:3] + d_ * sk, pose_row(T0)[3:]]) for sk in s_mm[:len(t)]])
            tail = bool(a.real or FORCE_END_TAIL)
            t_line_end = t_ramp + t_hold + t[-1]
            nr = 0
            if tail:
                t_all, Q_all, nr, _ = end_tail(t_all, Q_all)
                print(tail_note(nr * DT_S))
            node.ds_meta = dataset_meta('axis', t_all, Q_all, a.real, t_ramp, t_hold, t, P_plan, rest_s=nr * DT_S)
            node.ds_meta['extra'] = dict(line_start_from=getattr(a, 'start_from', 'pose'))
        else:
            tail = False
        if lpf_check(chain, Q_all, a):
            print('RESULT: NOT runnable (the points sent with --lpf-comp).')
            return 1
        kind, why, rec = preview_and_go(node, chain, trajectory(t_all, Q_all, a.real), t_all[-1], q_real, Q_all[-1], T0, ia, a,
                                        'Moving %s %+.3f mm ...' % (a.axis, dist))
        if tail and rec:
            if kind != 'arrived':
                print(NOT_BACK_NOTE)
            elif not turn_j6_back(node, chain, Q_all[-1], Q[-1], a):
                kind, why = 'failed', (why or '') + ' | J6 was NOT turned back after the line: read the app and check before going on.'
        if not rec:
            return 0 if kind == 'cancelled' else 1

        # ---- how far it really moved, from the controller's joints through the URDF
        tm = np.array([r[0] for r in rec]); qe = np.array([[r[1][j] for j in rac.ARM_JOINTS] for r in rec])
        rows = []
        for ti, q in zip(tm, qe):
            mv, h, o = off_line(chain, q, T0, ia)
            rows.append([ti - tm[0], *np.degrees(q), *(tool(chain, q)[:3, 3] * 1000), mv, h[0] * 1000, h[1] * 1000, o * 1000])
        rows = np.array(rows)
        write_rows(os.path.join(out_dir, 'executed.csv'),
                   ['t_s'] + ['J%d_deg' % j for j in range(1, 7)] + ['x_mm', 'y_mm', 'z_mm', 'moved_mm', 'd%s_um' % 'xyz'[held[0]], 'd%s_um' % 'xyz'[held[1]], 'ori_mdeg'], rows)
        t_rest_line = None
        if tail:                                            # the rest at the true end, before the J6 exit turn
            sel, t_rest_abs = rest_samples(tm, qe, Q[-1], t_min=tm[0] + t_ramp + t_hold + 0.9 * t[-1])
            t_rest_line = None if t_rest_abs is None else t_rest_abs - tm[0]
            q_end = qe[sel].mean(0) if sel is not None else qe[-1]
            if sel is None:
                print('[WARN] no recorded sample rests on the last line point (within 0.02 deg): the line may not have finished.')
        else:
            q_end = qe[tm > tm[-1] - 0.3].mean(0)
        T_end = tool(chain, q_end)
        want = np.zeros(6); want[ia] = dist
        src = 'controller joints' if a.real else 'mock arm joints'
        moved_table('MODEL: tool moved, from the %s through the %s (start = q0)' % (src, a.label), pose_row(T0), pose_row(T_end), want)
        print('orientation change: %.4f deg' % math.degrees(rac.rot_angle(T0[:3, :3].T @ T_end[:3, :3])))
        print('This is the model answering itself, so it comes out small on the real arm too. The test is the app pose.')
        print('\n---- joints moved [deg] ----')
        print('joint     real        q0       end     moved')
        for i in range(6):
            print('J%d   %8.3f  %8.3f  %8.3f  %+8.3f' % (i + 1, np.degrees(q_real[i]), np.degrees(q0[i]), np.degrees(q_end[i]), np.degrees(q_end[i] - q_real[i])))
        h1, h2 = 'xyz'[held[0]], 'xyz'[held[1]]
        on_line = rows[(rows[:, 0] >= t_line) & ((rows[:, 0] <= t_rest_line) if t_rest_line is not None else True)]
        print('\nDuring the line, worst: d%s %.3f um | d%s %.3f um | orientation %.3f mdeg'
              % (h1, np.abs(on_line[:, 11]).max(), h2, np.abs(on_line[:, 12]).max(), on_line[:, 13].max()))
        print('Recorded %d samples over %.2f s (planned %.2f s including the ramp, plus settling)' % (len(rows), rows[-1, 0], t_all[-1]))

        # ---- the controller app's own numbers
        if a.real:
            print('\nNow read the end pose in the controller app.')
            end_app = read_app_pose('Type x y z rx ry rz from the app (Enter to skip): ')
            if end_app is not None:
                moved_table('REAL: tool moved, from the controller app (error = end vs desired end)', app, end_app, want)
                desired = app[:3] + want[:3]
                verdict(np.linalg.norm(end_app[:3] - desired), math.degrees(rac.rot_angle(app_R(app).T @ app_R(end_app))), a, fk_err)
            else:
                print('No app pose typed, so no REACHED / NOT REACHED result.')
        else:
            print('\nThis was the mock arm: it follows the command almost perfectly, so these numbers check the plan, not the robot.')
        return 0 if kind == 'arrived' else 1
    finally:
        if getattr(node, 'status', None) is not None:
            node.status.close()                        # --status-ip: close the read-only connection
        node.destroy_node()
        rclpy.try_shutdown()                           # Ctrl-C outside a move has already shut rclpy down


def main(model=None, label='URDF', results='axis_move_results', doc=__doc__):
    a = get_args(doc)
    a.label = label
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out_dir = a.out_dir or os.path.join(HERE, results, '%s_%s_%s' % (stamp, a.axis, 'real' if a.real else 'rviz'))
    os.makedirs(out_dir, exist_ok=True)
    report = open(os.path.join(out_dir, 'report.txt'), 'w')
    out0 = sys.stdout; sys.stdout = m.Tee(out0, report)
    code = 1
    try:
        code = run(a, out_dir, model)
        print('\nSaved: %s' % out_dir)
    except (KeyboardInterrupt, ExternalShutdownException):      # Ctrl-C before the move: execute() handles it during one
        print('\nCancelled before the move. Not moved.')
        code = 0
    finally:
        sys.stdout = out0; report.close()
    sys.exit(code)


if __name__ == '__main__':
    main()