# JAKA ZU5 trajectory validation: data pipeline

Written on 17 Nov 2026. All work on this date was offline: code, simulation, and processing of recorded files. Nothing was run on the real robot.

## 1. Existing project: what each file does

| File | Purpose | Input | Output | Time source and zero | Interval | Data kind |
|---|---|---|---|---|---|---|
| `fk_compare.py` | MY model (12-row DH + TCP) vs URDF vs app at test poses | joints, app poses | `fk_compare_results/` | none | none | calculated |
| `ik_goto_check.py` | pose → IK → joint move → read the app → compare | app pose + joints | `ik_goto_results/` | none | none | milestone-type |
| `model_move.py` | wraps MY model (`DhChain`) and runs `axis_move` with it (`--goto`, `--move`, `--circle`) | app pose + joints | `report.txt`, `planned.csv`, `executed.csv` | `planned.csv`: zero = first line or circle sample. `executed.csv`: zero = first `/joint_states` callback of the goal (monotonic **arrival** time) | planned: 24 ms; executed: about 8 ms real, 1 ms mock | planned = calculated; executed = measured joints through MY FK |
| `axis_move.py` | planning, safety checks, ghost, execution, watchdog, `--trace` | the above | `--trace` CSV at 125 Hz | zero = goal sent; `header.stamp` converted to monotonic | 8 ms grid | measured, resampled |
| `ik_distance_check.py` | axis experiment (case 2) | app pose + joints | `report.txt`, `summary.csv`, traces | none | none | milestones (app values typed) + trace |
| `ik_circle_complete_check.py` | circle experiment (case 2) | app pose + joints | `attempts.csv`, `points.csv`, `summary.csv`, trace | none | none | milestones + trace |
| `ik_circle_check.py` | older circle method: joint moves from point to point | the same | `circle_check_results/` | none | none | milestones only. Superseded and left unchanged |
| `ik_circle_sdk.py` | **does not exist** in the project. Nothing was invented for it. | | | | | |
| `jaka_status_reader.py` | read-only client of controller port 10000 | TCP | samples | arrival time (monotonic) | measured at about 2 s | measured |
| `X/Y/Z_MOVEMENT.m`, `XY/XZ/YZ_CIRCLE.m` | **offline** MATLAB planners: checks, plots, animation | start pose (typed) | `*_results.csv`, figures, video | zero = path start | 20 ms | calculated only. They never talk to the robot. |
| `Jaka_zu5_fk_validate1..6.m` | FK at single poses | joints and poses | printout | none | none | calculated |

### Where positioning data and trajectory data were mixed

1. **One goal holds both.** Each `model_move` goal is *ramp to q0 + hold + motion*, in one trajectory. The old trace started at **goal sent**, so it contained the ramp and hold. The old `executed.csv` starts at the first sample of the goal for the same reason.
2. **The radial move was traced.** On 17 Nov morning, the circle's centre→radius move was a traced straight line, written to `trace_<plane>_radial_*.csv`.
3. **Three different time zeros:**
   - `planned.csv`: zero = first motion sample
   - `executed.csv`: zero = first callback, by arrival time
   - trace: zero = goal sent, by header stamp
   - MATLAB: zero = path start, 20 ms steps

## 2. Feedback and timing problems: causes

| Problem | Cause | Status |
|---|---|---|
| `/joint_states` silent at the start of each real move | `moveit_server.cpp` `goalCb` sends **all** points to the controller first (`servo_j`, holding `sdk_mutex`). Its 125 Hz publisher uses `try_lock` and loses. Sending takes **8.2–8.4 ms per point**: on 16 Nov the line's sending ended at 1.407 s after 168 points, and on 15 Nov the circle's ended at 4.96 s after 608 points. The controller plays one point every 24 ms. | **Confirmed** (code + two real runs agree) |
| Effect on the 16 Nov X line | Sending ended at 1.407 s and the line started at 1.512 s, so the **line itself was fully measured**. The 1080 ms + 320 ms holes were the ramp and hold. | **Confirmed** |
| Effect on the 15 Nov XY circle | Sending ended at 4.96 s and the circle started at 1.512 s, so **about 3.4 s of the circle was lost** | **Confirmed** |
| Port 10000 gives almost no samples | 3 samples about 2.03 s apart during a move. The parser handles about 1600 of these 8.9 KB messages per second (tested offline on the real message), and the JSON is valid (`joint_actual_position` in degrees, `actual_position` = controller Cartesian). So the controller **pushes about every 2 s** on this port. | Parser **confirmed** fine; push rate **probable** (the probe printout was not saved) |
| 0.956° "disagreement" in the old report | Sparse samples (2 s apart) stamped with arrival time, compared during motion. The offset search hit its ±50 ms limit. The stream is stale, not wrong. | **Confirmed** from the data |
| Port 10004 | The JAKA SDK header (`JAKAZuRobot.h`) says the SDK gets its status data on port **10004**, and `moveit_server`'s 125 Hz `/joint_states` comes from it | Possible fast stream. **Not tested**: probing it means connecting to the real controller |
| 20 ms commanded points | The driver plays a point in `int(dt / 8 ms)` controller cycles, so 20 ms → 2 cycles = 16 ms → **25% too fast** (62.5 mm/s instead of 50) | **Confirmed** from the code. Commanded points stay at 24 ms; the **analysis grid** is 20 ms |
| Different time origins | Each file chose its own zero (section 1) | Fixed: one master clock, events, one grid |

## 3. New movement and data sequence (case 2)

**Axis** (`ik_distance_check.py --axis x|y|z --dist 100`, or `--all-axes`):
1. `t_positioning_start`: one joint move to MY IK of the typed pose (the existing procedure). **Not recorded.**
2. The arm settles and the app is read. **Milestone `Axis_Start`** (pose, J1–J6, capture time, source). Event `t_axis_start_reached`.
3. The line runs from the reached pose to reached + 100 mm (other axes and orientation held), using only MY model's IK, seeded with the reached joints. It is one trajectory, trapezoid 50 mm/s and 100 mm/s².
4. Continuous data: on the real arm, the arm first **holds still until `moveit_server` has sent every point** (about 1.5 s for the line), so `/joint_states` is live when the line starts. The 20 ms timeline runs from **`t_axis_motion_start`** to `t_axis_settle_end`.
5. The arm settles and the app is read. **Milestone `Axis_End`**.

**Circle** (`ik_circle_complete_check.py --plane XY|XZ|YZ --radius 100`, or `--all-planes`):
1. `t_centre_positioning_start`: one move to MY IK of the desired centre. **Not recorded.** Then **milestone `Circle_Centre`** (reached pose), followed by a re-plan around it.
2. `t_radius_positioning_start`: a straight line of MY IK from the reached centre to centre + R. **Not recorded** (no trace any more). Then **milestone `Circle_Radius_Start`**.
3. **Radius-start check before the circle:** in-plane radius, out-of-plane offset, and the distance from the reached start to the planned first point. It is printed and kept, never hidden by shifting the circle.
4. One circle about the **reached centre**, R = 100, CCW, exactly 360°, starting at the reached start. On the real arm, about 8.4 s of hold first, until sending is done. Continuous data from **`t_circle_motion_start`**.
5. **Milestone `Circle_End`**. Closure = `Circle_End` − `Circle_Radius_Start`.

Positioning moves physically run, but they give **one milestone record each and no continuous data**.

## 4. Architecture

```
ik_distance_check.py / ik_circle_complete_check.py
   │  experiment_record.Experiment: events (monotonic) + milestones (single records)
   │  spawns model_move.py ... --trace  (the EXPERIMENTAL motion only)
   ▼
axis_move.py (inside model_move): plan + checks + ghost + execute + watchdog (unchanged)
   │  stream-out hold on --real; records /joint_states (header stamp + arrival + master time)
   │  writes <move>/dataset_raw/: commanded.csv, planned_pose.csv, actual_joint_states.csv,
   │                              [actual_controller.csv], events.json (t0, wall/ROS mapping, events)
   ▼
trajectory_dataset.build(exp_dir) ── one rule set ──  process_trajectory_dataset.m (MATLAB twin)
   │  20 ms grid from motion_start, 40 ms gap rule, flags,        │
   │  FK (fk_compare, unchanged), errors, lag (separate), 38 QC     ▼
   ▼                                                    compare_matlab_python.py (QC 31)
excel_report.py: <kind>_<key>_synchronized.xlsx, JAKA_ZU5_trajectory_validation_master.xlsx, templates
```

**Master clock:** `time.monotonic()`, which is CLOCK_MONOTONIC, shared by every process on the PC.
- `events.json` stores t0 (goal sent), the wall time, and ROS − monotonic. ROS header stamps are kept per sample, as `ros_stamp_s`.
- Commanded clock: point k is played k × 24 ms after the goal. The mock uses `time_from_start`.
- Motion start = the first point after ramp + hold.

**Resampling rules** (Python and MATLAB identical; checked to 5×10⁻⁷):
- Linear interpolation between the two original samples around a row, with joints unwrapped.
- If those two samples are more than 40 ms apart, the row stays blank and is flagged MISSING.
- Orientation uses slerp.
- The planned pose is held at the end pose while settling.
- Flags: VALID / INTERPOLATED / MISSING / INVALID. Missing values are never filled with 0 or with FK.
- `x_real..rz_real` is filled only from the controller's own `actual_position`, and only when its joints agree with `/joint_states`. Otherwise it is blank.

## 5. Excel workbooks

Each workbook is named `<kind>_<key>_synchronized.xlsx`, saved in the experiment folder.

| Sheet | Content |
|---|---|
| Summary | experiment, model, parameters; **milestone values** kept apart from **trajectory statistics**; quality; PASS / WARN / FAIL / INCOMPLETE |
| Milestone_Poses | the 2 (axis) or 3 (circle) single records. Not on the grid. |
| Common_Timeline_20ms | the 57 columns of the spec, plus `path_error_mm` and `radial_error_mm` |
| Raw_Planned / Raw_Commanded / Raw_Actual | the files in `dataset_raw/`, unchanged |
| Resampling_Info | clocks, events, source rates and gaps, source choice, flag counts, lag |
| Error_Analysis | max / min / mean / RMS / std / max-abs, with units; milestone FK checks; axis or circle results |
| QC_Checks | the automatic checks with PASS / WARN / FAIL / N/A and the reason |
| Charts | positions, orientation, J1–J6, errors, feedback, time vs path error. Circles also get the path in the plane, radial error and closure. |

The master workbook `validation_results/JAKA_ZU5_trajectory_validation_master.xlsx` has:
- an Overview of all six experiments, marked RUN or NOT RUN
- the Historical_Baseline values
- per experiment: summary, milestones, errors, 20 ms timeline and checks

Empty `templates/` workbooks cover the experiments not yet run on the real arm.

## 6. Modified and new files

| File | Change | Why |
|---|---|---|
| `axis_move.py` | `stream_hold_points` + `with_ramp(real=True)`: the real arm holds at the start until sending is done | gives `/joint_states` coverage of the whole motion |
| | `dataset_meta`, `write_dataset_raw`: the raw data of each motion | the experimental motion only, one clock |
| | `trace_cb` keeps the ROS header stamp | keeps the original timestamps |
| `jaka_status_reader.py` | diagnostics (bytes, objects, bad JSON, raw dump); also keeps `actual_position` | the investigation; controller Cartesian pose |
| `ik_distance_check.py` | `Axis_Start` / `Axis_End` milestones, events, experiment folder `axis_<X>_trial<n>/`, dataset + workbook; `move_line(trace=None)` | spec parts 3, 4 and 7 |
| `ik_circle_complete_check.py` | `Circle_Centre` / `Circle_Radius_Start` / `Circle_End` milestones, events; radial move **not traced**; radius-start check; dataset + workbook | spec part 5 |
| `trajectory_dataset.py` (new) | synchronization, resampling, flags, errors, lag, QC; `--historical-axis` | spec parts 6–10 and 14 |
| `excel_report.py` (new) | per-experiment workbooks, master workbook, templates | spec part 11 |
| `experiment_record.py` (new) | milestones, events, end-of-experiment processing | keeps the two data types apart |
| `process_trajectory_dataset.m` (new), `compare_matlab_python.py` (new) | MATLAB twin + automatic comparison | spec part 12 |
| `X/Y/Z_MOVEMENT.m` | 50 mm/s, 100 mm/s², trapezoid; end = start + 100 mm along the axis (previously 40/80, and +413 mm X, +263 mm Y, −250 mm Z) | spec part 4.2 |
| `XY/XZ/YZ_CIRCLE.m` | R = 100 (previously 200 / 150 / 150), 50 mm/s, 100 mm/s² (previously 100 / 200) | spec part 5.1 |

Unchanged:
- **Model:** DH, TCP, joint offsets, limits, FK, IK, frames, configuration.
- **Safety:** checks, ghost, Ctrl-C window, watchdog, pass limits.
- **Interface:** `--real` flag, CLI options, result-folder names.

Backups are in `backup_2026-11-17_before_case2/`.

## 7. Commands

**Simulation** (the RViz mock arm must be running and no real nodes; `P` and `J` are your app values):
```bash
cd ~/Videos/Julie-inspectionfinal && source /opt/ros/humble/setup.bash && source install/setup.bash && cd calibration_julie
ros2 launch jaka_zu5_moveit_config demo.launch.py use_rviz_sim:=true          # terminal 1
P="-263.036 443.493 799.769 -166.283 83.280 -69.380"; J="-241.525 32.674 73.671 66.636 68.484 90.985"
python3 ik_distance_check.py --pose $P --joints $J --all-axes --dist 100
python3 ik_circle_complete_check.py --pose $P --joints $J --all-planes --radius 100
```

**Future real experiments** (not run; `moveit_server` + RViz started as in COMMANDS; read the app first; leave out `--status-ip`):
```bash
python3 ik_distance_check.py --pose $P --joints $J --axis x --dist 100 --check-only
python3 ik_distance_check.py --pose $P --joints $J --axis x --dist 100 --real      # then y, z (or --all-axes)
python3 ik_circle_complete_check.py --pose $P --joints $J --plane XY --radius 100 --check-only
python3 ik_circle_complete_check.py --pose $P --joints $J --plane XY --radius 100 --real   # then XZ, YZ
```

**Rebuild or compare offline:**
```bash
python3 trajectory_dataset.py <experiment folder>      # dataset + checks
python3 excel_report.py <experiment folder> --master   # workbook + master + templates
python3 compare_matlab_python.py <experiment folder>   # MATLAB vs Python (QC 31)
python3 trajectory_dataset.py --historical-axis distance_check_results/2026-11-16_144203_real
```

## 8. Open items

1. **Port 10004 probe** (contacts the controller). Needs your OK before anything runs.
2. **`ik_circle_sdk.py`** is not in the project. Send it if it exists elsewhere.
3. **The circle's first point vs the reached radius start.** The circle keeps the reached centre and R = 100, so its first point differs from the reached start by the radial positioning error. The ramp before the circle closes that gap; the error is reported (QC 10), not hidden.
4. **Commanded points stay at 24 ms** because of the driver. QC 15 is a WARN by design.
5. **Hold before the circle.** On the real arm the circle stands still for about 8.4 s before it starts. That is the cost of measuring the whole circle without changing the driver.

## 9. 17 Nov afternoon: first real XZ circle and the fixes

**What happened:** the real XZ circle (`circle_check_results/2026-11-17_165612_XZ_R100_real`) never ran.
- `moveit_server` ends a goal as soon as the arm is within 0.2° of the **last** point on every joint. It checks every 0.5 s once all points are sent, then switches servo mode off, which drops the points not yet played.
- A full circle's last point is the start point, and during the new 8.4 s hold the arm was sitting exactly there. The driver ended the goal at 7.6 s, before the circle (due at 9.4 s) began.
- The arm simply stopped; nothing unsafe happened. The dataset now marks the run **INCOMPLETE** (QC 40). It had wrongly said PASS before.

**The same driver rule cuts straight lines short.** On the 16 Nov X line, every joint stopped about 0.18% of its travel early (J1 0.044°). The X error of −0.305 mm splits into:
- **−0.155 mm:** the arm stopped short (MY FK of the reached joints vs MY FK of the commanded end).
- **−0.151 mm:** controller vs MY model at the same joints (app minus MY FK of the reached joints). The Y +0.62 and Z +0.28 drift is all this part.

A driver simulation over 400 random timings reproduces both: the old line was ended early 98/400 times, the 17 Nov circle 100/100.

**Fixes (calibration code only):**
- **End tail**, on every real experimental move (`axis_move.end_tail`): after the motion the arm rests 1 s at the true end, then turns J6 by 0.5°. That turn is the new last point, so the driver can only end the goal during it.
- **J6 return** (`turn_j6_back`): a separate move from the arm's *actual* joints back to the end of the motion. Its hold is long enough that the sending ends only after the arm has arrived, so it can't be cut short.
- **Simulation result:** 0 of 400 early endings for lines and for circles, and the return always exact.
- **Early "done" check:** `execute()` now treats a "done" arriving more than 1 s before the planned end as **failed**.
- **Windows found from the data:** the end-of-motion reading and the timeline end come from the measured rest on the last point (every joint within 0.02°), not from the clock. The controller's real playback period fits between 24 and 26.5 ms per point, so clock-based windows could be off by seconds. The fitted period is reported only.
- **Radius from the reached poses** (`--radius-source reached`, the default):
  - R = the in-plane distance from the reached centre to the reached start (99.609 mm in the 17 Nov run).
  - phi0 = its direction; centre = the reached centre moved into the plane of the reached start (the shift is reported); orientation = that of the reached start.
  - The first circle point is then exactly the reached start. `--radius-source nominal` keeps R = 100.
- **Bug fix:** a tiny negative phi0 is now passed as `--phi0=value`, so argparse can't mistake it for an option.
- **Test switch:** `AXIS_MOVE_FORCE_END_TAIL=1` enables the tail on the mock arm. It is test only. Mock runs with it pass: circle XZ, line Z; MATLAB = Python to 5×10⁻⁷.

**New QC checks:**
- 39: motion completed
- 40: recording covers the motion
- 41: arm reached the commanded last point

**Backups:** `backup_2026-11-17_before_circle_fix/`.

## 10. 17 Nov evening: second real XZ circle (`2026-11-17_173941_XZ_R100_real`)

**The lap ran and was recorded:** 2368 samples; feedback came back at 8.45 s, before the circle started at 10.4 s.

**Result after reprocessing** (`circle_XZ_synchronized.xlsx`):

| Quantity | Value |
|---|---|
| Turned | 359.9° |
| Fitted radius (MY FK of the measured joints) | **98.807 mm**, vs 99.844 commanded (**−1.04 mm**, FAIL > 0.5) |
| Plane tilt | 0.04° |
| Flatness | 0.30 mm |
| Path error | 1.13 mm rms |
| Best-fit lag | 0.6 s |

**Interpretation:**
- **Radius 1% small.** A pure time lag doesn't change the radius. A smoothing filter in the controller does: it shrinks a circle by about 1/√(1+(ωτ)²). At 50 mm/s, ω = 0.5 rad/s, so 1% needs τ ≈ 0.28 s. This is a hypothesis. **Test:** run the same circle at `--vmax 25`. A filter would shrink it only about 0.25%; a model error would not change with speed.
- **"Closure" 0.695 mm** is the start-correction shift, not the lap. The lap's end joints equal its start joints within 0.003°.

**Issues found in this run, now fixed:**
1. **End rest too short.** The arm trails the command by about 0.6 s plus about 1.5 ms per point. At the commanded end it was still 4.2° away, and it got within 0.046° only as the J6 turn began. The rest is now 1.8 s + 2.5 ms per point: about 2.2 s for a line, 3.3–4.2 s for a circle.
2. **Rest search matched the hold before the circle** (a circle's end = its start). It now searches only after 90% of the motion. If no settled rest is found, the timeline ends at the start of the J6 exit turn, read from the data.
3. **Start-correction ramp** (`--start-from pose`) moved the real tool by the model error (about 0.7 mm) before every line and circle. On the 16 Nov X line, the start shift was (−0.27, +0.60, +0.28) mm, close to the measured end offset of (−0.305, +0.626, +0.283) mm. So the "cross-axis drift" was mostly this, not error along the line. **The ik scripts now pass `--start-from joints`:** the path starts at the arm's actual joints and is built in MY model from MY FK of them. No jump; every joint sent is still MY model's IK.
4. **Circle path geometry** (fit, turn, radial and path error) now uses the whole recorded path. The arm finishes after the command-clock end because it trails. Time-based tracking stays on the commanded window.
5. **Crash** in the circle report when no samples were flagged on the circle: guarded.

All of these are tested on the fake arm (with `AXIS_MOVE_FORCE_END_TAIL=1`) and in MATLAB = Python. They have **not yet run on the real arm**.

**Backups:** `backup_2026-11-17_before_start_from_joints/`.

## 11. Relative-motion calibration check (`relative_motion_check.py`, 18 Nov)

Measures how far the real robot moves when MY model moves 100 mm. Absolute offsets between MY model and the robot cancel in end − start, so they are ignored. The script follows the 10-step flow:

1. Start = where the robot is (app q_real, P_real). More starts can come from `--random-starts N --spread DEG --seed S` (reproducible), or from `--starts-file`.
2. P_model_start = FK(q_real). The offset from P_real is reported, not used.
3. Self-consistency: IK(FK(q_real)) seeded with q_real must return q_real within 0.001°.
4. Path in MY model: FK(q_real) → FK(q_real) + 100 mm along the axis.
5. IK every 1 mm along the path: FK = target, limits, sigma_min.
6. q_start = q_real, q_end = q_N.
7. Run with `model_move.py --move --start-from joints`. The first joints sent are the actual joints, so there is no jump. The run also gets the end tail, the J6 return and the 20 ms dataset.
8. Computed from the app readings: e = d_real − 100, ‖Δ‖, off-axis drift, orientation change. Also "real − model(reached)", which uses the joints really reached and so excludes the arm stopping short.
9. Before the next axis, the robot goes back to the start joints and the app is read again.
10. Outputs: `runs.csv`, `statistics.csv` (mean, std, max |e|, overall and per axis), `relative_motion_summary.xlsx`.

Tested: check-only with 5 starts (all pass steps 3–5); fake arm, 2 starts × 3 axes, all runs complete. Not yet run on the real arm.

## 12. Relative circle check (`relative_circle_check.py`, 18 Nov)

The robot's start pose is the circle **centre**. In MY model, starting from the actual joints, ONE move runs:
- a line from C_model = FK(q_real) to S = C + R·u (u = +X for XY and XZ, +Y for YZ), ending at speed 0 at S;
- then one full circle S → S, with no pause.

**How it runs:** the new `model_move.py --line-circle PLANE R` mode (`axis_move.run_line_circle`).
- **Checks before moving:** the line and the circle are each checked with `check_plan` (IK, limits, joint and tool speed, sigma_min, collisions), and the joint step at S must be < 0.001°.
- **Real arm:** the same stream-out hold, end rest, J6 exit turn and J6 return as the other experiments.
- `--move` and `--circle` are unchanged.

**Evaluation** uses the end pose only, with delta = app end − app centre:
- radius error = |delta| − R
- out-of-plane error = delta · n
- direction error = angle(delta, u)
- orientation error: geodesic angle, plus drpy
- REACHED if |end − (centre + R·u)| ≤ 0.5 mm and the orientation change ≤ 0.1°

The same quantities are also computed from MY model's FK of the joints really reached (real − model).

**Dataset:** the line rows are labelled `experiment_phase = radial_line`. The circle fit and turn use only the circle rows.

**Outputs:** `relative_circle_results/<time>_<mode>/`, containing `runs.csv`, `statistics.csv` (mean / std / max |·| per plane and overall), `relative_circle_summary.xlsx`, and one folder per run.

**Tested:** check-only with 5 starts × 3 planes, all pass; fake arm, 1 start × 3 planes (with the end-tail test switch), all REACHED. Not yet run on the real arm.
