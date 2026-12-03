#!/usr/bin/env python3
"""rviz_axis_check.py — RViz/MoveIt twin of the MATLAB jaka_{x,y,z}.m (straight
line) and Jaka_{X,Y,Z}.m (circle) checks.

SIMULATION ONLY. Run it against the mock-hardware MoveIt demo:

    ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true

then, for example (start joints copied from the JAKA pendant, in degrees):

    python3 rviz_axis_check.py line --axis Z --dist 300 \
        --start-joints -0.001 -0.258 147.441 115.466 100.270 -0.001
    python3 rviz_axis_check.py circle --plane XZ --radius 50 \
        --start-joints ...

What it does
  1. Refuses to run if a real-robot node (moveit_server / jaka driver) is up.
  2. Moves the mock arm to the start joints.
  3. Builds the target path for the TOOL TIP (URDF frame `tool_tip`, which
     matches the JAKA controller's reported TCP to ~0.5 mm) and converts it
     to Link_6 targets, because MoveIt's IK chain ends at Link_6.
  4. Two versions of the path:
        moveit — /compute_cartesian_path (collision-checked). On Humble the
                 result is RESAMPLED by time parameterisation to ~0.1 s
                 steps, i.e. tens of mm apart — this is what Julie's own
                 pipeline sends to the arm.
        dense  — MoveIt's IK (/compute_ik, seeded point to point) every
                 1 mm, polished with the URDF Jacobian.
  5. Re-times both to the MATLAB trapezoid (vmax / amax along the path)
     so speeds compare one-to-one with the MATLAB scripts.
  6. Scores the tool tip, with FK from the SAME URDF MoveIt uses:
        <path>          — at the points (≈0: IK tolerance only)
        <path>_between  — 20 sub-steps between points, joints interpolated
                          linearly the way a joint-space controller does.
                          This is the real "sag" off the line.
        executed        — /joint_states recorded while the mock arm runs
                          the --execute path (dense by default).
  7. Prints a PASS/WARN report and writes a CSV next to this script.

What it can NOT tell you: the real arm's accuracy. In simulation the arm
follows the command perfectly, so this checks the plan and the model, not
the robot. Real tracking error needs controller logs; absolute accuracy
needs an external measurement (dial gauge, tracker, camera marker).
"""

import argparse
import csv
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import RobotState, MoveItErrorCodes
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
BASE = 'world'          # == Link_0 (fixed joint, zero offset)
IK_TIP = 'Link_6'       # end of the MoveIt group / KDL chain
TOOL = 'tool_tip'       # matches the JAKA controller TCP (closed gripper)
REAL_ROBOT_NODES = ('moveit_server', 'jaka_driver', 'jaka_ros2_driver', 'onrobot_2fg7_driver')
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- math
def rpy_to_R(r, p, y):
    """R = Rz(yaw) * Ry(pitch) * Rx(roll) — the JAKA / MATLAB convention."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def R_to_rpy(R):
    return np.array([math.atan2(R[2, 1], R[2, 2]),
                     math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])),
                     math.atan2(R[1, 0], R[0, 0])])


def rot_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))


def axis_angle_R(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.copysign(z, R[1, 0] - R[0, 1])
    return x, y, z, w


def trapezoid(L, vmax, amax):
    """Same profile as make_profile() in the MATLAB scripts. Returns (T, s(t)) with s in mm."""
    if L < vmax ** 2 / amax:
        ta = math.sqrt(L / amax); vp = amax * ta; tc = 0.0
    else:
        ta = vmax / amax; vp = vmax; tc = (L - vmax * ta) / vmax
    T = 2 * ta + tc

    def s_of_t(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            return 0.5 * amax * t * t
        if t < ta + tc:
            return 0.5 * amax * ta * ta + vp * (t - ta)
        return L - 0.5 * amax * (T - t) ** 2
    return T, s_of_t


def t_of_s(s, T, s_of_t):
    """Invert the monotonic profile by bisection."""
    lo, hi = 0.0, T
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if s_of_t(mid) < s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)



def to_pose(T):
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w) = R_to_quat(T[:3, :3])
    return p


def rotvec(R):
    a = rot_angle(R)
    if a < 1e-12:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def polish(chain, q, T_target, iters=5):
    """Gauss-Newton on the URDF tool tip: removes the KDL solver tolerance (~10 um)."""
    for _ in range(iters):
        T, Z, O = chain.fk(dict(zip(ARM_JOINTS, q)))
        e = np.hstack([T_target[:3, 3] - T[:3, 3], rotvec(T_target[:3, :3] @ T[:3, :3].T)])
        if np.linalg.norm(e) < 1e-10:
            break
        J = np.array([np.hstack([np.cross(z, T[:3, 3] - o), z]) for z, o in zip(Z, O)]).T
        q = q + np.linalg.lstsq(J, e, rcond=None)[0]
    return q


def retime(chain, Q, vmax, amax):
    """Time stamps from the MATLAB trapezoid applied to tool-tip arc length."""
    P = np.array([chain.fk(dict(zip(ARM_JOINTS, q)))[0][:3, 3] for q in Q])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) * 1000
    Ttot, s_of_t = trapezoid(arc[-1], vmax, amax)
    tp = np.array([t_of_s(s, Ttot, s_of_t) for s in arc]); tp[0] = 0.0; tp[-1] = Ttot
    tp = np.maximum.accumulate(tp + np.arange(len(tp)) * 1e-9)     # strictly increasing
    Qd = np.gradient(Q, tp, axis=0); Qd[0] = 0; Qd[-1] = 0
    return tp, Qd


# ----------------------------------------------------------------- URDF FK
class UrdfChain:
    """Forward kinematics from robot_description — the same model MoveIt plans with."""

    def __init__(self, urdf_xml, base, tip):
        root = ET.fromstring(urdf_xml)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain, link = [], tip
        while link != base:
            if link not in by_child:
                raise RuntimeError(f'{tip} is not below {base} in the URDF')
            j = by_child[link]
            chain.append(j)
            link = j.find('parent').get('link')
        self.steps = []
        self.limits = {}
        for j in reversed(chain):
            o = j.find('origin')
            xyz = [float(v) for v in (o.get('xyz') if o is not None and o.get('xyz') else '0 0 0').split()]
            rpy = [float(v) for v in (o.get('rpy') if o is not None and o.get('rpy') else '0 0 0').split()]
            T = np.eye(4); T[:3, :3] = rpy_to_R(*rpy); T[:3, 3] = xyz
            name, jtype = j.get('name'), j.get('type')
            axis = None
            if jtype in ('revolute', 'continuous'):
                a = j.find('axis')
                axis = np.array([float(v) for v in (a.get('xyz') if a is not None else '1 0 0').split()])
                lim = j.find('limit')
                if lim is not None and jtype == 'revolute':
                    self.limits[name] = (float(lim.get('lower')), float(lim.get('upper')))
            elif jtype != 'fixed':
                raise RuntimeError(f'joint type {jtype} not supported in the arm chain')
            self.steps.append((name, T, axis))

    def fk(self, q):
        """q: dict joint -> rad. Returns 4x4, plus joint axes/origins for the Jacobian."""
        T = np.eye(4); Z, O = [], []
        for name, To, axis in self.steps:
            T = T @ To
            if axis is not None:
                Z.append(T[:3, :3] @ axis); O.append(T[:3, 3].copy())
                M = np.eye(4); M[:3, :3] = axis_angle_R(axis, q[name]); T = T @ M
        return T, Z, O

    def sigma_min(self, q):
        T, Z, O = self.fk(q)
        p = T[:3, 3]
        J = np.array([np.hstack([np.cross(z, p - o), z]) for z, o in zip(Z, O)]).T   # m, rad
        return np.linalg.svd(J, compute_uv=False)[-1]


# ----------------------------------------------------------------- node
class AxisCheck(Node):
    def __init__(self):
        super().__init__('rviz_axis_check')
        self.js = None
        self.recording = None
        self.create_subscription(JointState, '/joint_states', self._on_js, 50)
        self.urdf = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, '/robot_description', self._on_urdf, qos)
        self.cart = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.ik = self.create_client(GetPositionIK, '/compute_ik')
        self.jtc = ActionClient(self, FollowJointTrajectory, '/jaka_zu5_controller/follow_joint_trajectory')
        self.exe = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')

    def _on_js(self, msg):
        d = dict(zip(msg.name, msg.position))
        if all(j in d for j in ARM_JOINTS):
            self.js = {j: d[j] for j in ARM_JOINTS}
            if self.recording is not None:
                self.recording.append((time.monotonic(), dict(self.js)))

    def _on_urdf(self, msg):
        self.urdf = msg.data

    def wait_for(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return
        raise RuntimeError(f'timed out waiting for {what}')

    def spin_future(self, fut, timeout, what):
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f'timed out waiting for {what}')
        return fut.result()

    def run_jtc(self, traj, timeout):
        goal = FollowJointTrajectory.Goal(); goal.trajectory = traj
        gh = self.spin_future(self.jtc.send_goal_async(goal), 10, 'controller goal acceptance')
        if not gh.accepted:
            raise RuntimeError('controller rejected the goal')
        res = self.spin_future(gh.get_result_async(), timeout, 'controller result')
        if res.result.error_code != 0:
            raise RuntimeError(f'controller error {res.result.error_code}: {res.result.error_string}')


def ensure_simulation(node):
    names = [n for n, _ in node.get_node_names_and_namespaces()]
    hits = [n for n in names if any(r in n for r in REAL_ROBOT_NODES)]
    if hits:
        sys.exit(f'REFUSING: real-robot nodes are running ({", ".join(hits)}). '
                 'This script is for the mock-hardware RViz demo only.')
    if 'controller_manager' not in names:
        sys.exit('No controller_manager found. Start the mock demo first:\n'
                 '  ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true')


# ----------------------------------------------------------------- path
def build_targets(args, T0):
    """Tool-tip targets (list of 4x4) and a description of the ideal path for scoring."""
    p0, R0 = T0[:3, 3], T0[:3, :3]
    step = args.waypoint_mm / 1000.0
    if args.mode == 'line':
        ia = 'XYZ'.index(args.axis.upper())
        d = np.zeros(3); d[ia] = 1.0
        L = abs(args.dist) / 1000.0
        n = max(1, int(math.ceil(L / step)))
        sgn = math.copysign(1.0, args.dist)
        pts = [p0 + sgn * d * L * k / n for k in range(1, n + 1)]
        ideal = dict(kind='line', p0=p0, d=sgn * d, L=L, axis=ia)
    else:
        e = {'XY': (0, 1), 'XZ': (0, 2), 'YZ': (1, 2)}[args.plane.upper()]
        e1, e2 = np.eye(3)[e[0]], np.eye(3)[e[1]]
        r = args.radius / 1000.0
        phi0 = math.radians(args.phi0)
        c = p0 - r * (e1 * math.cos(phi0) + e2 * math.sin(phi0))   # start point lies ON the circle
        L = 2 * math.pi * r * args.laps
        n = max(8, int(math.ceil(L / step)))
        pts = [c + r * (e1 * math.cos(phi0 + args.dir * 2 * math.pi * args.laps * k / n)
                        + e2 * math.sin(phi0 + args.dir * 2 * math.pi * args.laps * k / n))
               for k in range(1, n + 1)]
        ideal = dict(kind='circle', c=c, e1=e1, e2=e2, n=np.cross(e1, e2), r=r, L=L)
    targets = []
    for p in pts:
        T = np.eye(4); T[:3, :3] = R0; T[:3, 3] = p
        targets.append(T)
    return targets, ideal


def score(p, ideal):
    """Returns (path coordinate s [m], off-path error vector [m], named errors dict [mm])."""
    if ideal['kind'] == 'line':
        v = p - ideal['p0']
        s = float(v @ ideal['d'])
        off = v - s * ideal['d']
        held = [i for i in range(3) if i != ideal['axis']]
        return s, off, {f'd{"xyz"[i]}_mm': off[i] * 1000 for i in held}
    v = p - ideal['c']
    out = float(v @ ideal['n'])
    inplane = v - out * ideal['n']
    rad = np.linalg.norm(inplane) - ideal['r']
    return None, None, {'radial_mm': rad * 1000, 'out_of_plane_mm': out * 1000}


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['line', 'circle'])
    ap.add_argument('--start-joints', type=float, nargs=6, metavar='DEG', required=True,
                    help='J1..J6 in degrees, as shown on the JAKA pendant')
    ap.add_argument('--axis', default='Z', help='line: X, Y or Z')
    ap.add_argument('--dist', type=float, default=100.0, help='line: signed distance along the axis [mm]')
    ap.add_argument('--plane', default='XY', help='circle: XY, XZ or YZ')
    ap.add_argument('--radius', type=float, default=50.0, help='circle radius [mm]')
    ap.add_argument('--phi0', type=float, default=0.0,
                    help='circle: where the START pose sits on the circle [deg] (0 = +first-axis side)')
    ap.add_argument('--dir', type=int, default=1, choices=[1, -1], help='circle direction')
    ap.add_argument('--laps', type=float, default=1.0)
    ap.add_argument('--vmax', type=float, default=40.0, help='cruise speed along the path [mm/s]')
    ap.add_argument('--amax', type=float, default=80.0, help='acceleration [mm/s^2]')
    ap.add_argument('--waypoint-mm', type=float, default=1.0, help='spacing of the dense IK waypoints [mm]')
    ap.add_argument('--max-step-mm', type=float, default=1.0, help='MoveIt interpolation step [mm]')
    ap.add_argument('--jump-threshold', type=float, default=5.0,
                    help='MoveIt configuration-jump guard (0 disables)')
    ap.add_argument('--qdlim', type=float, default=180.0, help='joint speed limit [deg/s]')
    ap.add_argument('--execute', choices=['dense', 'moveit'], default='dense',
                    help='which path runs on the mock arm: dense 1 mm IK (default) or MoveIt\'s resampled one')
    ap.add_argument('--no-execute', action='store_true', help='plan + score only, do not move the mock arm')
    ap.add_argument('--csv', default=None, help='output CSV (default: calibration_julie/rviz_<mode>_<axis>.csv)')
    args = ap.parse_args()

    rclpy.init()
    node = AxisCheck()
    try:
        time.sleep(1.0); rclpy.spin_once(node, timeout_sec=0.5)
        ensure_simulation(node)
        node.wait_for(lambda: node.urdf is not None and node.js is not None, 15,
                      '/robot_description and /joint_states')
        chain_tool = UrdfChain(node.urdf, BASE, TOOL)
        chain_tip = UrdfChain(node.urdf, BASE, IK_TIP)

        # Link_6 -> tool_tip, fixed (gripper closed), from the same URDF
        q_any = {j: 0.0 for j in ARM_JOINTS}
        T_tip_tool = np.linalg.inv(chain_tip.fk(q_any)[0]) @ chain_tool.fk(q_any)[0]

        # ---- 1. joint limits of the start + move the mock arm there
        q_start = {j: math.radians(v) for j, v in zip(ARM_JOINTS, args.start_joints)}
        for j, v in q_start.items():
            lo, hi = chain_tool.limits[j]
            if not lo <= v <= hi:
                sys.exit(f'Start {j} = {math.degrees(v):.2f} deg is outside the URDF limit '
                         f'[{math.degrees(lo):.1f}, {math.degrees(hi):.1f}] deg — MoveIt will refuse it.')
        print('Moving the MOCK arm to the start joints ...')
        tr = JointTrajectory(); tr.joint_names = ARM_JOINTS
        travel = max(abs(q_start[j] - node.js[j]) for j in ARM_JOINTS)
        dur = max(3.0, travel / 0.5)
        pt = JointTrajectoryPoint(); pt.positions = [q_start[j] for j in ARM_JOINTS]
        pt.time_from_start = Duration(sec=int(dur), nanosec=int((dur % 1) * 1e9))
        tr.points = [pt]
        node.wait_for(lambda: node.jtc.server_is_ready(), 10, 'jaka_zu5_controller action server')
        node.run_jtc(tr, dur + 15)
        time.sleep(0.5)
        node.wait_for(lambda: max(abs(node.js[j] - q_start[j]) for j in ARM_JOINTS) < 1e-3, 5,
                      'mock arm to settle at the start')

        T0 = chain_tool.fk(q_start)[0]
        print('\n================ START (URDF tool_tip) ================')
        print('x=%9.3f y=%9.3f z=%9.3f mm | rpy=%9.3f %9.3f %9.3f deg  <- compare with the pendant'
              % (*(T0[:3, 3] * 1000), *np.degrees(R_to_rpy(T0[:3, :3]))))

        # ---- 2. MoveIt /compute_cartesian_path: feasibility + collision check,
        #         and the trajectory Julie's own pipeline would send. NOTE: on
        #         Humble this comes back RESAMPLED by time parameterisation
        #         (~0.1 s apart), not at max_step — so it is coarse.
        targets, ideal = build_targets(args, T0)
        inv_tt = np.linalg.inv(T_tip_tool)
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE
        req.group_name = 'jaka_zu5'
        req.link_name = IK_TIP
        rs = RobotState(); rs.joint_state.name = ARM_JOINTS
        rs.joint_state.position = [q_start[j] for j in ARM_JOINTS]
        req.start_state = rs
        req.max_step = args.max_step_mm / 1000.0
        req.jump_threshold = args.jump_threshold
        req.avoid_collisions = True
        for Tt in targets:
            req.waypoints.append(to_pose(Tt @ inv_tt))
        node.wait_for(lambda: node.cart.service_is_ready(), 10, '/compute_cartesian_path')
        res = node.spin_future(node.cart.call_async(req), 60, 'cartesian path')
        traj = res.solution.joint_trajectory
        print('\n================ MOVEIT CARTESIAN PATH ================')
        print(f'fraction planned = {res.fraction * 100:.1f} %  ({len(traj.points)} points returned for '
              f'{len(targets)} waypoints, jump_threshold {args.jump_threshold}, collisions ON)')
        if res.error_code.val != MoveItErrorCodes.SUCCESS or len(traj.points) < 2:
            sys.exit(f'MoveIt could not plan the path (error code {res.error_code.val}).')
        idx = [traj.joint_names.index(j) for j in ARM_JOINTS]
        Q_moveit = np.array([[pt.positions[i] for i in idx] for pt in traj.points])

        # ---- 3. dense path: MoveIt's IK (KDL, seeded by the previous point, so
        #         it stays on MoveIt's branch) at every waypoint, then polished
        #         with the URDF Jacobian so solver tolerance does not pollute
        #         the micrometre numbers.
        node.wait_for(lambda: node.ik.service_is_ready(), 10, '/compute_ik')
        Q_dense = [np.array([q_start[j] for j in ARM_JOINTS])]
        for k, Tt in enumerate(targets[:int(round(res.fraction * len(targets)))]):
            ik = GetPositionIK.Request()
            ik.ik_request.group_name = 'jaka_zu5'
            ik.ik_request.ik_link_name = IK_TIP
            ik.ik_request.avoid_collisions = False
            seed = RobotState(); seed.joint_state.name = ARM_JOINTS
            seed.joint_state.position = [float(v) for v in Q_dense[-1]]
            ik.ik_request.robot_state = seed
            ik.ik_request.pose_stamped.header.frame_id = BASE
            ik.ik_request.pose_stamped.pose = to_pose(Tt @ inv_tt)
            ik.ik_request.timeout = Duration(sec=0, nanosec=50_000_000)
            r = node.spin_future(node.ik.call_async(ik), 10, 'IK')
            if r.error_code.val != MoveItErrorCodes.SUCCESS:
                print(f'IK failed at waypoint {k + 1}/{len(targets)} (code {r.error_code.val}) — path cut here')
                break
            d = dict(zip(r.solution.joint_state.name, r.solution.joint_state.position))
            Q_dense.append(polish(chain_tool, np.array([d[j] for j in ARM_JOINTS]), Tt))
        Q_dense = np.array(Q_dense)

        # ---- 4. score both: at the points, and 20 sub-steps between points
        #         with joints interpolated linearly (what a joint controller does)
        R0 = T0[:3, :3]

        def row(source, t, q):
            T, _, _ = chain_tool.fk(dict(zip(ARM_JOINTS, q)))
            _, _, err = score(T[:3, 3], ideal)
            return dict(source=source, t_s=t, **{f'J{i + 1}_deg': math.degrees(q[i]) for i in range(6)},
                        x_mm=T[0, 3] * 1000, y_mm=T[1, 3] * 1000, z_mm=T[2, 3] * 1000,
                        **dict(zip(['roll_deg', 'pitch_deg', 'yaw_deg'], np.degrees(R_to_rpy(T[:3, :3])))),
                        ori_dev_mdeg=math.degrees(rot_angle(T[:3, :3] @ R0.T)) * 1000,
                        sigma_min=chain_tool.sigma_min(dict(zip(ARM_JOINTS, q))), **err)

        rows = []
        timed = {}
        for name, Q in (('moveit', Q_moveit), ('dense', Q_dense)):
            tp, Qd = retime(chain_tool, Q, args.vmax, args.amax)
            timed[name] = (Q, tp, Qd)
            for k in range(len(Q)):
                rows.append(row(name, tp[k], Q[k]))
                if k < len(Q) - 1:
                    for u in np.linspace(0, 1, 21)[1:-1]:
                        rows.append(row(name + '_between', tp[k] + u * (tp[k + 1] - tp[k]),
                                        Q[k] + u * (Q[k + 1] - Q[k])))

        # ---- 5. execute the chosen one on the mock arm, record /joint_states
        Q, tp, Qd = timed[args.execute]
        if not args.no_execute:
            out = JointTrajectory(); out.joint_names = ARM_JOINTS
            for k in range(len(Q)):
                pt = JointTrajectoryPoint()
                pt.positions = [float(v) for v in Q[k]]
                pt.velocities = [float(v) for v in Qd[k]]
                pt.time_from_start = Duration(sec=int(tp[k]), nanosec=int((tp[k] % 1) * 1e9))
                out.points.append(pt)
            print(f'\nExecuting the {args.execute.upper()} path on the MOCK arm: {tp[-1]:.2f} s '
                  f'at {args.vmax} mm/s (watch RViz) ...')
            node.recording = []
            node.run_jtc(out, tp[-1] + 20)
            rec, node.recording = node.recording, None
            t0 = rec[0][0] if rec else 0.0
            for tm, q in rec:
                rows.append(row('executed', tm - t0, np.array([q[j] for j in ARM_JOINTS])))

        # ---- 6. report
        errkeys = [k for k in rows[0] if k.endswith('_mm') and k not in ('x_mm', 'y_mm', 'z_mm')]
        print('\n================ RESULT (tool_tip, URDF model) ================')
        if ideal['kind'] == 'line':
            ax = 'xyz'[ideal['axis']]
            last = [r for r in rows if r['source'] == ('dense' if args.no_execute else 'executed')][-1]
            print(f'Line along {args.axis.upper()}: {args.dist:+.1f} mm | end {ax} = {last[ax + "_mm"]:.3f} mm '
                  f'(target {(T0[ideal["axis"], 3] + args.dist / 1000) * 1000:.3f} mm)')
        else:
            print(f'Circle in {args.plane.upper()}: R = {args.radius} mm, centre = '
                  f'{np.round(ideal["c"] * 1000, 3).tolist()} mm, laps {args.laps}')
        print(f'{"source":15s} {"points":>6s} ' + ' '.join(f'{("max|" + k[:-3] + "|"):>16s}' for k in errkeys)
              + f' {"max ori":>10s} {"min sigma":>10s}   [mm, mdeg]')
        for src in ('moveit', 'moveit_between', 'dense', 'dense_between', 'executed'):
            rr = [r for r in rows if r['source'] == src]
            if rr:
                print(f'{src:15s} {len(rr):6d} ' + ' '.join(f'{max(abs(r[k]) for r in rr):16.4f}' for k in errkeys)
                      + f' {max(r["ori_dev_mdeg"] for r in rr):10.4f} {min(r["sigma_min"] for r in rr):10.4f}')

        jd = np.degrees(Q)
        qd_deg = np.degrees(np.abs(Qd)).max(axis=0)
        jump = np.degrees(np.abs(np.diff(Q, axis=0))).max()
        sweep = np.degrees(np.abs(np.diff(Q, axis=0))).sum(axis=0)
        print(f'\nJoints on the {args.execute.upper()} path')
        print('Joint   start      min      max    range    sweep  peak deg/s   URDF limit')
        for i, j in enumerate(ARM_JOINTS):
            lo, hi = (math.degrees(v) for v in chain_tool.limits[j])
            print(f'J{i + 1}  {jd[0, i]:8.2f} {jd[:, i].min():8.2f} {jd[:, i].max():8.2f} '
                  f'{np.ptp(jd[:, i]):8.2f} {sweep[i]:8.2f} {qd_deg[i]:10.2f}   [{lo:.0f}, {hi:.0f}]')

        chk = [r for r in rows if r['source'] in (args.execute, args.execute + '_between', 'executed')]
        worst = max(max(abs(r[k]) for r in chk) for k in errkeys)
        smin = min(r['sigma_min'] for r in chk)
        reached = len(Q_dense) - 1 == len(targets)
        checks = [
            ('path complete', res.fraction > 0.999 and reached,
             f'MoveIt {res.fraction * 100:.1f} %, dense IK {len(Q_dense) - 1}/{len(targets)} waypoints'),
            ('off-path error < 0.1 mm', worst < 0.1, f'worst {worst:.4f} mm'),
            ('orientation held < 10 mdeg', max(r['ori_dev_mdeg'] for r in chk) < 10,
             f'worst {max(r["ori_dev_mdeg"] for r in chk):.3f} mdeg'),
            ('joint speed < limit', qd_deg.max() < args.qdlim, f'peak {qd_deg.max():.1f} deg/s'),
            ('no joint jump > 2 deg/point', jump < 2.0, f'largest step {jump:.3f} deg'),
            ('sigma_min >= 0.05 (away from singularity)', smin >= 0.05, f'min {smin:.4f}'),
        ]
        print()
        for name, ok, info in checks:
            print(f'[{"PASS" if ok else "WARN"}] {name}: {info}')

        path = args.csv or os.path.join(
            HERE, f'rviz_{args.mode}_{args.axis.upper() if args.mode == "line" else args.plane.upper()}.csv')
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f'\nCSV ({len(rows)} rows, column source = moveit / moveit_between / dense / dense_between / executed) -> {path}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
