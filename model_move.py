#!/usr/bin/env python3
"""model_move.py — run the robot through MY model (the 12-row DH of jaka_zu5_fk_validate.m, URDF values).

MY model does the maths: forward kinematics, IK, Jacobian (singularity, joint speeds). The arm gets the
joint angles MY model computes, and the controller app shows where it really is. The DH table and the
tcp live in fk_compare.py (one place for MY model, edit it there).

Three ways to run it, all from a pose you jogged to (J1..J6 and x y z rx ry rz from the controller app):

  --goto J1..J6   joint move to the joints you give. MY model predicts the pose the app will show there.
                  Afterwards type the app pose: it is compared with MY model and with the URDF for the
                  joints the arm really reached. This tests MY model at a new posture.
  --move X +100   straight line computed by MY model (same method as axis_move.py: q0 = IK from the real
                  joints to the app pose, ramp to q0, then the line). Afterwards the app pose is compared
                  with the desired end pose -> REACHED / NOT REACHED.

  --circle PLANE R  one continuous circle computed by MY model (XY / XZ / YZ, radius in mm, --centre x y z rx ry rz, --dir,
                  --phi0, --laps, speed as for --move): the whole path is solved and checked first, then sent as ONE
                  trajectory (ramp to the start point, hold, once round, back to the start point) with no stop on the
                  way. Used by ik_circle_complete_check.py: the app is read only before and after.

RViz first (mock arm):
    ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true
    python3 model_move.py --joints <J1..J6> --pose <x y z rx ry rz> --goto <J1..J6>
    python3 model_move.py --joints <J1..J6> --pose <x y z rx ry rz> --move X +100
    python3 model_move.py --joints <J1..J6> --pose <x y z rx ry rz> --circle XY 100 --centre <x y z rx ry rz> --dir ccw

Real arm (moveit_server running), add --real. Dry run first with --check-only:
    python3 model_move.py --real --joints ... --pose ... --goto <J1..J6>

Safety is the same as axis_move.py: limits (MY model's .m limits and the URDF's, the stricter one), joint
speed (MoveIt 90 deg/s), tool speed (100 mm/s on the real arm), singularity, collisions (MoveIt scene, URDF
geometry), ghost + 3 s Ctrl-C window, stall / off-line / Ctrl-C cancel. Any FAIL = no motion.

Outputs: model_move_results/<time>_<axis or J>_<rviz|real>/  report.txt, planned.csv, executed.csv
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import axis_move as am
import fk_compare as fc
import rviz_axis_check as rac


class DhChain:
    """MY model with the interface of rac.UrdfChain: fk(joints) -> (T [m], joint axes, points on them [m]), limits."""

    def __init__(self, urdf_xml):
        u = rac.UrdfChain(urdf_xml, rac.BASE, rac.TOOL)
        lo = np.radians(fc.LIMITS_DEG)
        self.limits = {j: (max(u.limits[j][0], lo[i, 0]), min(u.limits[j][1], lo[i, 1])) for i, j in enumerate(rac.ARM_JOINTS)}

    def fk(self, joints):
        q = [joints[j] for j in rac.ARM_JOINTS]
        T, Z, O = np.eye(4), [], []
        for alpha, a, theta, d, j in fc.DH:                  # same maths as fk_compare.fkine_points (the .m)
            if j > 0:
                theta = theta + q[int(j) - 1]
            ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
            T = T @ np.array([[ct, -st, 0, a], [ca * st, ca * ct, -sa, -sa * d], [sa * st, sa * ct, ca, ca * d], [0, 0, 0, 1]])
            if j > 0:                                        # Rz(theta) turns about this frame's z, through its origin
                Z.append(T[:3, 2].copy()); O.append(T[:3, 3] / 1000.0)
        Tt = np.eye(4); Tt[:3, 3] = fc.TCP_MM
        T = T @ Tt
        T[:3, 3] /= 1000.0
        return T, Z, O

    def describe(self):
        print('12-row X-first DH from jaka_zu5_fk_validate.m (fk_compare.py), A = Rx(alpha) Tx(a) Rz(theta) Tz(d)')
        print('  alpha [rad]      a [mm]   d [mm]  joint')
        for alpha, a, _, d, j in fc.DH:
            print('  %+.6f  %9.3f %8.3f   %s' % (alpha, a, d, 'J%d' % j if j else 'fixed'))
        print('tcp %s mm (pure translation). Limits: the stricter of the .m and the URDF.' % fc.TCP_MM)


if __name__ == '__main__':
    am.main(model=DhChain, label='MY model', results='model_move_results', doc=__doc__)