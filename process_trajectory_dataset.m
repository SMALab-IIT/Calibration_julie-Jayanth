function T = process_trajectory_dataset(raw_dir, out_csv, max_gap_s)
%PROCESS_TRAJECTORY_DATASET  MATLAB twin of trajectory_dataset.py (same rules, same model) for ONE experimental motion.
%   T = process_trajectory_dataset(RAW_DIR, OUT_CSV)  reads RAW_DIR = <experiment>/.../dataset_raw/ written by
%   axis_move.py (commanded.csv, planned_pose.csv, actual_joint_states.csv, events.json) and writes the 20 ms common
%   timeline with the columns compare_matlab_python.py checks against Python.
%
%   Rules (identical to Python):
%     common grid  t_common = 0:0.020:... from motion_start_cmd to settle_end (seconds after the goal was sent)
%     actual       linear between the two original samples around a row (joints unwrapped), only if they are
%                  <= max_gap_s (default 0.040) apart, else NaN + MISSING. No FK, no zero fill.
%     commanded    same rule; after the last point the last point is held
%     planned      position linear, orientation slerp (R = Rz*Ry*Rx), held at the end pose while settling
%     model        12-row X-first DH, A = Rx(alpha) Tx(a) Rz(theta) Tz(d), TCP [-10.687 1.676 153.578] mm (unchanged)
%     errors       J_error = actual - commanded; tracking = FK(actual) - planned; orientation = geodesic angle
%   Milestones are NOT handled here (they are single records, never resampled).
if nargin < 3, max_gap_s = 0.040; end
dtc = 0.020;
ev  = jsondecode(fileread(fullfile(raw_dir, 'events.json')));
e   = ev.events_rel_t0_s;
t_ms = e.motion_start_cmd;  t_me = e.motion_end_cmd;
if isfield(e, 'settle_end'), t_end = e.settle_end; else, t_end = t_me; end
C = readmatrix(fullfile(raw_dir, 'commanded.csv'));            % k t_cmd J1..J6 phase
P = readmatrix(fullfile(raw_dir, 'planned_pose.csv'));         % t x y z rx ry rz
A = readmatrix(fullfile(raw_dir, 'actual_joint_states.csv'));  % t recv ros_stamp J1..J6
if ~isempty(A), t_end = min(t_end, max(A(end,1), t_me)); end  % no grid row after the last feedback sample (as Python)
if isfield(e, 'timeline_end_cmd')                          % end tail: stop at the measured rest on the last motion point
    cm = C(C(:,9) == 2, :);  if isempty(cm), cm = C; end
    at = all(abs(A(:,4:9) - cm(end,3:8)) < 0.02, 2) & A(:,1) > t_ms + 0.9*(t_me - t_ms);   % after the motion (as Python)
    ex = C(C(:,9) == 4, :);  dep = false(size(A,1),1);
    if ~isempty(ex), dep = A(:,1) > t_ms + 0.9*(t_me - t_ms) & (A(:,9) - cm(end,8))*sign(ex(end,8) - cm(end,8)) > 0.02; end
    if any(at)
        t_end = A(find(at, 1, 'last'), 1);
    elseif any(dep) && any(A(:,1) < A(find(dep,1),1))
        t_end = A(find(A(:,1) < A(find(dep,1),1), 1, 'last'), 1);       % the start of the J6 exit turn (as Python)
    else
        t_end = min(t_end, e.timeline_end_cmd);
    end
end
n = floor((t_end - t_ms)/dtc + 1e-9) + 1;
t_common = (0:n-1)'*dtc;
g = t_ms + t_common;

% commanded
[Qc, ~, ~] = resample_rule(C(:,2), unwrap(deg2rad(C(:,3:8))), min(g, C(end,2)), max_gap_s);
Qc = rad2deg(Qc);
% planned
gp = min(max(g, P(1,1)), P(end,1));
pos = [interp1(P(:,1), P(:,2), gp), interp1(P(:,1), P(:,3), gp), interp1(P(:,1), P(:,4), gp)];
Rp = cell(n,1); rpy_p = zeros(n,3);
for i = 1:n
    Rp{i} = slerp_keyframes(P(:,1), P(:,5:7), gp(i));
    rpy_p(i,:) = rad2deg(R2rpy(Rp{i}));
end
plan = [pos rpy_p];
% actual (/joint_states)
[Qa, flag, gap] = resample_rule(A(:,1), unwrap(deg2rad(A(:,4:9))), g, max_gap_s);
Qa = rad2deg(Qa);
valid = flag == 1 | flag == 2;
DH = dh_table();  tcp = [-10.687 1.676 153.578];
fkc = nan(n,6); fka = nan(n,6); oerr = nan(n,1);
for i = 1:n
    if all(isfinite(Qc(i,:)))
        [p, R] = fk(DH, tcp, deg2rad(Qc(i,:)));  fkc(i,:) = [p' rad2deg(R2rpy(R))'];
    end
    if valid(i)
        [p, R] = fk(DH, tcp, deg2rad(Qa(i,:)));  fka(i,:) = [p' rad2deg(R2rpy(R))'];
        Rr = Rp{i}'*R;  v = [Rr(3,2)-Rr(2,3); Rr(1,3)-Rr(3,1); Rr(2,1)-Rr(1,2)]/2;
        oerr(i) = rad2deg(atan2(norm(v), (trace(Rr) - 1)/2));        % same atan2 form as Python (accurate near 0)
    end
end
jerr = Qa - Qc;  terr = fka(:,1:3) - plan(:,1:3);  perr = sqrt(sum(terr.^2, 2));
names = [{'t_common_s'}, {'x_plan_mm','y_plan_mm','z_plan_mm','rx_plan_deg','ry_plan_deg','rz_plan_deg'}, ...
         arrayfun(@(j) sprintf('J%d_cmd_deg', j), 1:6, 'uni', 0), arrayfun(@(j) sprintf('J%d_actual_deg', j), 1:6, 'uni', 0), ...
         {'x_cmd_fk_mm','y_cmd_fk_mm','z_cmd_fk_mm','rx_cmd_fk_deg','ry_cmd_fk_deg','rz_cmd_fk_deg'}, ...
         {'x_actual_fk_mm','y_actual_fk_mm','z_actual_fk_mm','rx_actual_fk_deg','ry_actual_fk_deg','rz_actual_fk_deg'}, ...
         arrayfun(@(j) sprintf('J%d_error_deg', j), 1:6, 'uni', 0), ...
         {'x_tracking_error_mm','y_tracking_error_mm','z_tracking_error_mm','position_error_mm','orientation_error_deg', ...
          'feedback_gap_ms','actual_data_valid','actual_interpolated'}];
T = array2table([t_common plan Qc Qa fkc fka jerr terr perr oerr gap double(valid) double(flag == 2)], 'VariableNames', names);
writetable(T, out_csv);
end

% ---------------------------------------------------------------- the resampling rule (same as Python)
function [Yg, flag, gap] = resample_rule(ts, Y, grid, max_gap)
% flag: 1 VALID (sample on the row), 2 INTERPOLATED, 0 MISSING, 3 INVALID
n = numel(grid); Yg = nan(n, size(Y,2)); flag = zeros(n,1); gap = nan(n,1);
for i = 1:n
    gi = grid(i);
    k = find(ts >= gi, 1, 'first');                       % = searchsorted (left) + 1
    if ~isempty(k) && abs(ts(k) - gi) < 1e-6
        lo = k; hi = k;
    elseif ~isempty(k) && k > 1 && abs(ts(k-1) - gi) < 1e-6
        lo = k-1; hi = k-1;
    elseif isempty(k) || k == 1
        continue
    else
        lo = k-1; hi = k;
    end
    if hi ~= lo, gap(i) = (ts(hi) - ts(lo))*1000; else, gap(i) = 0; end
    if hi ~= lo && ts(hi) - ts(lo) > max_gap + 1e-9, continue, end
    if ~(all(isfinite(Y(lo,:))) && all(isfinite(Y(hi,:)))), flag(i) = 3; continue, end
    if hi == lo
        Yg(i,:) = Y(lo,:); flag(i) = 1;
    else
        u = (gi - ts(lo))/(ts(hi) - ts(lo));
        Yg(i,:) = Y(lo,:) + u*(Y(hi,:) - Y(lo,:)); flag(i) = 2;
    end
end
end

% ---------------------------------------------------------------- orientation
function R = slerp_keyframes(t, rpy_deg, ti)
k = find(t <= ti, 1, 'last');
if isempty(k), k = 1; end
if k >= numel(t), R = rpy2R(deg2rad(rpy_deg(end,:))); return, end
u = (ti - t(k))/(t(k+1) - t(k));
R0 = rpy2R(deg2rad(rpy_deg(k,:)));  R1 = rpy2R(deg2rad(rpy_deg(k+1,:)));
R = R0 * axang2R(rotvec(R0'*R1) * u);
end

function R = rpy2R(r)        % R = Rz(yaw) Ry(pitch) Rx(roll)
cr = cos(r(1)); sr = sin(r(1)); cp = cos(r(2)); sp = sin(r(2)); cy = cos(r(3)); sy = sin(r(3));
R = [cy -sy 0; sy cy 0; 0 0 1] * [cp 0 sp; 0 1 0; -sp 0 cp] * [1 0 0; 0 cr -sr; 0 sr cr];
end

function r = R2rpy(R)        % same formula as fk_compare.R2rpy
sy = hypot(R(1,1), R(2,1));
if sy > 1e-9
    r = [atan2(R(3,2), R(3,3)); atan2(-R(3,1), sy); atan2(R(2,1), R(1,1))];
else
    r = [atan2(-R(2,3), R(2,2)); atan2(-R(3,1), sy); 0];
end
end

function w = rotvec(R)
c = max(-1, min(1, (trace(R) - 1)/2)); th = acos(c);
if th < 1e-12, w = [0;0;0]; return, end
w = th/(2*sin(th)) * [R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)];
end

function R = axang2R(w)
th = norm(w);
if th < 1e-15, R = eye(3); return, end
k = w/th; K = [0 -k(3) k(2); k(3) 0 -k(1); -k(2) k(1) 0];
R = eye(3) + sin(th)*K + (1-cos(th))*K*K;
end

% ---------------------------------------------------------------- MY model (= fk_compare.DH, Jaka_zu5_fk_validate6.m)
function DH = dh_table()
%      alpha     a          theta0   d       joint (0 = fixed)
DH = [ 0        0          0        120.15  1
       1.5708   0          0        0       2
       0        430        0        0       3
       0        0          pi/2     0       0
       0       -0.01185   -pi/2     0       0
       0        368.5      0       -114     4
       0        0          pi/2     0       0
       0       -113.5     -pi/2     0       0
       1.5708   0          0        0       5
       0        0          pi/2     0       0
       0        107       -pi/2     0       0
      -1.5708   0          0        0       6 ];
end

function [p, R] = fk(DH, tcp, q)
T = eye(4);
for i = 1:size(DH,1)
    al = DH(i,1); a = DH(i,2); th = DH(i,3); d = DH(i,4); j = DH(i,5);
    if j > 0, th = th + q(j); end
    ca = cos(al); sa = sin(al); ct = cos(th); st = sin(th);
    T = T * [ct -st 0 a; ca*st ca*ct -sa -sa*d; sa*st sa*ct ca ca*d; 0 0 0 1];
end
Tt = eye(4); Tt(1:3,4) = tcp(:);
T = T*Tt;
p = T(1:3,4); R = T(1:3,1:3);
end
