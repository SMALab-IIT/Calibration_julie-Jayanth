Overleaf Editor file : https://www.overleaf.com/project/6ac66babdf5bfae4908b5d91/share#db1ce493adca0b64bc467aef37b30886c0b120c1d0781530

# JAKA ZU5 – Kinematic Modelling, Validation, Linear & Circular Motion Experiments

12-row modified-DH model of the JAKA ZU5 (from the URDF), FK/IK validation against the
controller, and a speed-variation experiment (Exp 1–4: 50/75/100/150 mm/s) for +100 mm
X/Y/Z lines and R100 XY/XZ/YZ circles, run in RViz and on the real arm, analysed in MATLAB.

| Step | Files |
|---|---|
| 1 Model (DH, FK) | `fk_compare.py`, `dh_vs_urdf.py`, `MATLAB_files/SKELETON_URDF_0.m`, `SKELETON_F0_F12.m` |
| 2 FK/IK validation | `MATLAB_files/Jaka_zu5_fk_validate1-7.m`, `IK_VALIDATION_ALL_CASES.m`, `ik_goto_check.py` |
| 3 Model planning | `MATLAB_files/{X,Y,Z}_MOVEMENT_E1-4*.m`, `{XY,XZ,YZ}_CIRCLE_E1-4*.m` (from `templates/` via `make_matlab_files.py`) |
| 4 Experiments | `relative_motion_check.py` (lines), `relative_circle_check.py` (circles) → `model_move.py` → `axis_move.py` |
| 5 Dataset | `experiment_record.py`, `trajectory_dataset.py`, `excel_report.py`, `process_trajectory_dataset.m`, `compare_matlab_python.py` |
| 6 Analysis | `MATLAB_files/AXIS_MOVEMENT_REAL.m`, `AXIS_MOVEMENT_RVIZ.m`, `CIRCLE_MOVEMENT_REAL_RVIZ.m` |

Data: `relative_motion_results/`, `relative_circle_results/` (25 Nov 2026, 24 real + 24 RViz runs),
summary in `speed_experiment_summary.csv`. MATLAB figure/video output folders are not tracked: re-run the `.m` files.

Requires ROS 2 Humble + MoveIt and the Julie workspace packages `jaka_description`,
`jaka_zu5_moveit_config`, `jaka_planner`, `jaka_msgs`, `ergo_agent` (sourced), Python numpy/scipy/openpyxl, MATLAB.
Pipeline details: `VALIDATION_PIPELINE.md`. Run commands: `COMMANDS`.

Note: `make_matlab_files.py` regenerates the 24 E-files from the templates; the templates do not yet
contain the SPEED TABLE section that the current E-files have.
