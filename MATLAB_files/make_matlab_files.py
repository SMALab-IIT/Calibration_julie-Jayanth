#!/usr/bin/env python3
"""Generate the 24 standalone MATLAB speed-experiment files (6 motions x 4 speeds) in this folder.

  python3 make_matlab_files.py

Templates: templates/AXIS_BASE.m.tpl (X/Y/Z_MOVEMENT) and templates/CIRCLE_BASE.m.tpl (XY/XZ/YZ_CIRCLE).
One base per motion = template + the motion's fixed values below; the 4 speed files of a motion are then
identical except for block 0 (the experiment block). Edit the templates and re-run, not the generated files.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

EXPS = [(1, 50, 100), (2, 75, 150), (3, 100, 200), (4, 150, 300)]      # Exp, vmax mm/s, amax mm/s^2

# real controller values (app), joints deg, pose x y z mm + rpy deg (R = Rz*Ry*Rx)
JXZ = '-241.525 32.674 73.671 66.636 68.484 90.985'
PXZ = '-263.034 443.494 799.769 -166.283 83.280 -69.380'
JXY = '0.529 0.446 87.873 181.486 100.165 -40.466'
PXY = '335.058 170.175 747.693 6.489 -7.844 -130.365'
JYZ = '-4.966 26.723 69.531 81.804 100.261 0.006'
PYZ = '615.376 118.261 783.234 -91.911 0.352 -84.711'

MOTIONS = [
    # name, template, fixed values of this motion
    ('X_MOVEMENT', 'AXIS_BASE.m.tpl', dict(AXIS='X', JOINTS=JXZ, POSE=PXZ, PREFIX='x_move')),
    ('Y_MOVEMENT', 'AXIS_BASE.m.tpl', dict(AXIS='Y', JOINTS=JXZ, POSE=PXZ, PREFIX='y_move')),
    ('Z_MOVEMENT', 'AXIS_BASE.m.tpl', dict(AXIS='Z', JOINTS=JXZ, POSE=PXZ, PREFIX='z_move')),
    # 3D animation limits as in the old XY / XZ / YZ_CIRCLE.m files
    ('XY_CIRCLE', 'CIRCLE_BASE.m.tpl', dict(PLANE='XY', JOINTS=JXY, POSE=PXY, PREFIX='xy_circle',
                                            AXLIM='[-300 900; -600 600; -100 1000]')),
    ('XZ_CIRCLE', 'CIRCLE_BASE.m.tpl', dict(PLANE='XZ', JOINTS=JXZ, POSE=PXZ, PREFIX='xz_circle',
                                            AXLIM='[-500 900; -600 600; -100 1000]')),
    ('YZ_CIRCLE', 'CIRCLE_BASE.m.tpl', dict(PLANE='YZ', JOINTS=JYZ, POSE=PYZ, PREFIX='yz_circle',
                                            AXLIM='[-300 900; -600 900; -100 1000]')),
]


def exp_block(n, v, a):
    return ('%% ======================= 0) SPEED EXPERIMENT (the ONLY block that differs between E1..E4) ==\n'
            'EXP_ID    = %d;                 %% experiment number\n'
            "expName   = 'Exp %d';\n"
            'vmax_mms  = %d;               %% cruise speed along the path [mm/s]\n'
            'amax_mms2 = %d;               %% acceleration [mm/s^2] (trapezoid)\n'
            "expTag    = sprintf('E%%d_v%%g_a%%g', EXP_ID, vmax_mms, amax_mms2);   %% E%d_v%d_a%d\n"
            % (n, n, v, a, n, v, a))


def main():
    made = []
    for name, tpl, vals in MOTIONS:
        base = open(os.path.join(HERE, 'templates', tpl)).read()
        for k, val in vals.items():
            base = base.replace('@@%s@@' % k, val)
        for n, v, a in EXPS:
            src = base.replace('@@EXP_BLOCK@@', exp_block(n, v, a))
            assert '@@' not in src, (name, src[src.index('@@'):src.index('@@') + 40])
            fn = '%s_E%d_v%d_a%d.m' % (name, n, v, a)
            tmp = os.path.join(HERE, fn + '.tmp')
            with open(tmp, 'w') as f:
                f.write(src)
            os.replace(tmp, os.path.join(HERE, fn))
            made.append(fn)
    print('\n'.join(made))
    print('%d files written to %s' % (len(made), HERE))


if __name__ == '__main__':
    main()
