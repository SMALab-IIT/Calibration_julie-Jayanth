%% ===================================================================
%  JAKA ZU5 : straight-line move along ONE Cartesian axis (default Y)
%  The other two axes and the orientation are held.
%  inputs  -> real start (joints+pose), end position, speed profile
%  checks  -> reach, joint limits, singularity (shoulder/elbow/wrist/Jacobian), joint speed, hold quality
%  outputs -> table every 1 s, CSV, plots (each in its OWN window), looping animation,
%             video of the first animation pass (saved automatically)
%  Figures: 1 Position | 2 Orientation | 3 Gripper speed | 4 Joint angles | 5 Joint speeds
%           6 Joint rotation from start | 7 Singularity | 8 Range & total sweep | Animation
%% ===================================================================
clear; clc; close all;

% --- force WHITE background + dark text/axes/grid in every figure (also when MATLAB is in dark theme)
try, theme(groot,'light'); catch, end                     % R2025a+ only, ignored on older versions
set(groot, 'defaultFigureColor','w', 'defaultAxesColor','w', ...
    'defaultAxesXColor','k', 'defaultAxesYColor','k', 'defaultAxesZColor','k', ...
    'defaultAxesGridColor','k', 'defaultAxesMinorGridColor','k', ...
    'defaultTextColor','k', 'defaultLegendColor','w', 'defaultLegendTextColor','k', ...
    'defaultLegendEdgeColor',[0.5 0.5 0.5]);

%% ============================ 1) INPUTS ============================
% ---- START: read from the real robot controller (replace these) ----
q_start_deg   = [-241.525 32.674 73.671 66.636 68.484 90.985];        % real joint angles J1..J6 [deg]
pos_start_mm  = [-263.034 443.503 799.764];   % real EE position [x y z] [mm]
rpy_start_deg = [-166.283 83.279 -69.381];               % real EE [roll pitch yaw] [deg], R = Rz*Ry*Rx
startFrom     = 'pose';                      % 'fk' | 'pose'
% ---- END ----
moveAxis      = 'Y';                       % 'X' | 'Y' | 'Z'  <-- axis that moves
end_pos_mm    = [-263.034 543.503 799.764];   % = start + 100 mm in Y (17 Nov 2026 task)   % desired EE position [mm] (only moveAxis entry used if forceAxisOnly)
end_rpy_deg   = [-166.283 83.279 -69.381];               % desired EE orientation [deg]
forceAxisOnly = true;                      % true : only the moveAxis coordinate of the end is used; others + orientation held
                                           % false: straight line to full end position + smooth orientation change
% ---- SPEED ----
speedMode  = 'trapezoid';  % 'trapezoid' | 'quintic'  (trapezoid for the 17 Nov 2026 task)
vmax_mms   = 50;           % cruise speed [mm/s]
amax_mms2  = 100;          % acceleration [mm/s^2]
Tend_s     = 6;            % duration [s] (quintic)
dt         = 0.02;         % sample time [s]
% ---- LIMITS / THRESHOLDS (VERIFY against your robot manual) ----
qlim_deg   = [-360 360; -85 265; -175 175; -85 265; -360 360; -150 150];   % J6 +-150 = URDF joint_6
qdlim_degs = 180*ones(1,6);
sigma_warn = 0.05;  sigma_fail = 0.01;
angThr     = 8;                   % deg, wrist (J4||J6) and elbow (arm stretched/folded) flags
rshThr     = 30;                  % mm, wrist centre close to joint-1 axis (shoulder singularity)
tolPos_mm  = 1e-3;  tolOri_deg = 1e-3;
% ---- OUTPUT ----
tableStep_s = 1.0;  csvFile = 'y_move_results.csv';
% ---- ANIMATION ----
playSpeed = 1.0;  drawEvery = 2;  loopAnim = true;
saveVideo = true;  videoFile = 'y_move.mp4';
                          % loopAnim = true -> animation + plot cursors repeat until you close the animation window
                          % saveVideo = true -> the FIRST pass is recorded to videoFile while you watch it live,
                          %                     and the video is saved automatically when that pass ends

%% ===================== axis bookkeeping ============================
axNames = {'X','Y','Z'};
ia  = find(strcmpi(moveAxis, axNames), 1);
if isempty(ia), error('moveAxis must be ''X'', ''Y'' or ''Z''.'); end
oth = setdiff(1:3, ia);                          % the two held axes
aN  = axNames{ia};  o1N = axNames{oth(1)};  o2N = axNames{oth(2)};

%% ===================== 2) START POSE + FK CHECK ====================
q0 = deg2rad(q_start_deg(:));
[p_fk, R_fk] = fk_zu5(q0);
p_real = pos_start_mm(:)/1000;  R_real = rpy2R(deg2rad(rpy_start_deg));
rpy_fk    = rad2deg(R2rpy(R_fk));
e_pos_mm  = (p_real - p_fk)*1e3;
e_rpy_deg = wrap180(rpy_start_deg(:) - rpy_fk(:));
e_rot_deg = rad2deg(norm(rotvec(R_real*R_fk')));

fprintf('\n================ START POSE CHECK (real - FK) ================\n');
fprintf('Real  : x=%9.3f y=%9.3f z=%9.3f mm | rpy=%9.3f %9.3f %9.3f deg\n', pos_start_mm, rpy_start_deg);
fprintf('FK(q) : x=%9.3f y=%9.3f z=%9.3f mm | rpy=%9.3f %9.3f %9.3f deg\n', p_fk*1e3, rpy_fk);
fprintf('Error : dx=%9.3f dy=%9.3f dz=%9.3f mm | drpy=%7.3f %7.3f %7.3f deg | rot err %.3f deg\n', ...
        e_pos_mm, e_rpy_deg, e_rot_deg);
if norm(e_pos_mm) > 1 || e_rot_deg > 0.1
    warning('FK differs from the real pose (|dp|=%.2f mm, rot=%.2f deg): check DH/offsets, units or RPY convention.', ...
            norm(e_pos_mm), e_rot_deg);
end

if strcmpi(startFrom,'pose')
    qref = deg2rad(q_start_deg(:));
    [q0, n0] = ik_dls(qref, p_real, R_real);
    if n0 > 1e-6, error('IK could not reach the entered start pose.'); end
    q0 = qref + atan2(sin(q0-qref), cos(q0-qref));      % nearest equivalent to the real joints (removes extra turns)
    p0 = p_real;  R0 = R_real;
    fprintf('Start = entered real pose (IK). Joint difference vs real joints [deg]: %s\n', ...
            mat2str(round(rad2deg(q0)' - q_start_deg, 3)));
else
    p0 = p_fk;  R0 = R_fk;
end

%% ===================== END POSE + MOTION SUMMARY ===================
pe = end_pos_mm(:)/1000;  Re = rpy2R(deg2rad(end_rpy_deg));
if forceAxisOnly
    dOth = (pe(oth) - p0(oth))*1e3;  dRot = rad2deg(norm(rotvec(Re*R0')));
    if norm(dOth) > 1e-3 || dRot > 1e-3
        fprintf('NOTE: entered end %s/%s differ from start by [%.3f %.3f] mm and orientation by %.3f deg -> IGNORED (forceAxisOnly = true)\n', ...
                o1N, o2N, dOth, dRot);
    end
    pe = p0;  pe(ia) = end_pos_mm(ia)/1000;  Re = R0;
end
L_mm     = norm(pe - p0)*1e3;
dA_mm    = (pe(ia) - p0(ia))*1e3;
dRot_deg = rad2deg(norm(rotvec(Re*R0')));
if L_mm < 1e-6, error('Start and end positions are identical.'); end

[T, sfun] = make_profile(L_mm, speedMode, vmax_mms, amax_mms2, Tend_s);
t = unique(round([0:dt:T, 0:tableStep_s:T, T], 9));
s = sfun(t);  N = numel(t);

fprintf('\n================ MOTION ================\n');
fprintf('Start %s = %.3f mm | End %s = %.3f mm | distance along %s = %+.3f mm\n', aN, p0(ia)*1e3, aN, pe(ia)*1e3, aN, dA_mm);
fprintf('Path length = %.3f mm | orientation change = %.4f deg | mode: %s\n', L_mm, dRot_deg, ...
        ternary(forceAxisOnly, sprintf('%s-only (%s,%s,orientation held)', aN, o1N, o2N), 'full pose'));
fprintf('Duration = %.3f s | average speed = %.2f mm/s | ', T, L_mm/T);
if strcmpi(speedMode,'quintic')
    fprintf('peak speed = %.2f mm/s\n', 1.875*L_mm/T);
else
    fprintf('cruise speed = %.2f mm/s | accel = %.1f mm/s^2\n', min(vmax_mms, sqrt(L_mm*amax_mms2)), amax_mms2);
end

%% ===================== 3) IK ALONG THE PATH ========================
tFull = t;  sFull = s;
P = nan(3,N); Q = nan(6,N); RPY = nan(3,N); Rt = nan(3,3,N); Chain = nan(3,14,N);
SIG = nan(1,N); COND = nan(1,N); VMIN = nan(6,N);
ANGW = nan(1,N); ANGE = nan(1,N); RSH = nan(1,N);
posErr = nan(1,N); oriErr = nan(1,N); dRotS = nan(1,N);
w = rotvec(Re*R0');
q = q0;  failIdx = [];
for k = 1:N
    pT = p0 + (pe - p0)*s(k);
    RT = rodrigues(s(k)*w)*R0;
    [q, ~] = ik_dls(q, pT, RT);
    [p, R, info] = fk_zu5(q);
    ePos = norm(p - pT)*1e3;  eOri = rad2deg(norm(rotvec(R*RT')));
    if ePos > tolPos_mm || eOri > tolOri_deg
        failIdx = k;  break;
    end
    [~, S, V] = svd(jac_geo(p, info));
    P(:,k) = p;  Q(:,k) = q;  Rt(:,:,k) = R;  RPY(:,k) = R2rpy(R);  Chain(:,:,k) = info.chain;
    SIG(k) = S(6,6);  COND(k) = S(1,1)/S(6,6);  VMIN(:,k) = V(:,6);
    [ANGW(k), ANGE(k), RSH(k)] = sing_angles(info);
    posErr(k) = ePos;  oriErr(k) = eOri;  dRotS(k) = rad2deg(norm(rotvec(R*R0')))*1e3;   % mdeg
end
if isempty(failIdx), nOK = N; else, nOK = failIdx - 1; end
if nOK < 3, error('Path not feasible: IK fails almost immediately (start singular or end out of reach).'); end
idx = 1:nOK;
t = t(idx); s = s(idx); P = P(:,idx); Q = Q(:,idx); RPY = RPY(:,idx); Rt = Rt(:,:,idx);
Chain = Chain(:,:,idx); SIG = SIG(idx); COND = COND(idx); VMIN = VMIN(:,idx);
ANGW = ANGW(idx); ANGE = ANGE(idx); RSH = RSH(idx);
posErr = posErr(idx); oriErr = oriErr(idx); dRotS = dRotS(idx); N = nOK;

% ---- derived signals ----
Pmm    = P*1e3;  Qdeg = rad2deg(Q);
RPYdeg = rad2deg(unwrap(RPY,[],2));
RPYdeg = RPYdeg + 360*round((rpy_start_deg(:) - RPYdeg(:,1))/360);
v      = tgrad(Pmm, t);                                  % [vx;vy;vz] mm/s
Vee    = sqrt(sum(v.^2, 1));                             % |v| mm/s
Qd     = rad2deg(tgrad(Q, t));                           % deg/s
d1_um  = (Pmm(oth(1),:) - Pmm(oth(1),1))*1e3;            % deviation of 1st held axis [um]
d2_um  = (Pmm(oth(2),:) - Pmm(oth(2),1))*1e3;            % deviation of 2nd held axis [um]
qrel   = Qdeg - Qdeg(:,1);                               % rotation relative to start [deg]
sweep  = cumsum([zeros(6,1), abs(diff(Qdeg,1,2))], 2);   % total angle travelled [deg]
rangeJ = max(Qdeg,[],2) - min(Qdeg,[],2);                % max - min [deg]
sShoulder = RSH  < rshThr;   sElbow = ANGE < angThr;   sWrist = ANGW < angThr;   sSigma = SIG < sigma_warn;
isSing    = sShoulder | sElbow | sWrist | sSigma;

%% ===================== 4) FEASIBILITY REPORT =======================
fprintf('\n================ FEASIBILITY REPORT ================\n');
nFail = 0;  nWarn = 0;  lo = qlim_deg(:,1);  hi = qlim_deg(:,2);

% (a) reach
if isempty(failIdx)
    fprintf('[PASS] IK solved on all %d samples (max pos err %.1e mm, max ori err %.1e deg)\n', N, max(posErr), max(oriErr));
else
    nFail = nFail + 1;
    aFail = (p0(ia) + (pe(ia)-p0(ia))*sFull(failIdx))*1e3;
    fprintf('[FAIL] IK lost the solution at t = %.2f s (%s = %.1f mm). Only %.1f of the %.1f mm path is possible.\n', ...
            tFull(failIdx), aN, aFail, s(end)*L_mm, L_mm);
    rng(1);  found = false;  lo_s = max(lo,-180);  hi_s = min(hi,180);
    for r = 1:40
        qs = deg2rad(lo_s + rand(6,1).*(hi_s - lo_s));
        [qq, nn] = ik_dls(qs, pe, Re);
        qqd = rad2deg(qq);
        if nn < 1e-6 && all(qqd >= lo-1e-6 & qqd <= hi+1e-6), found = true; break; end
    end
    if found
        fprintf('       End pose IS reachable in another configuration (q = %s deg), so this straight line needs a\n', mat2str(round(qqd',1)));
        fprintf('       configuration change through a singularity. Try another start configuration or a shorter move.\n');
    else
        fprintf('       No IK solution for the end pose from 40 random starts -> end pose is outside the workspace.\n');
    end
end
% (b) joint limits
marg = min(Qdeg - lo, hi - Qdeg);                        % margin to nearest limit [deg] (report only)
[mMin, jMin] = min(min(marg,[],2));
if mMin < 0
    nFail = nFail + 1;  kv = find(any(marg<0,1),1);  jv = find(marg(:,kv)<0,1);
    fprintf('[FAIL] J%d leaves its limit [%g, %g] deg at t = %.2f s (q = %.1f deg)\n', jv, lo(jv), hi(jv), t(kv), Qdeg(jv,kv));
elseif mMin < 5
    nWarn = nWarn + 1;  fprintf('[WARN] J%d comes within %.1f deg of its limit\n', jMin, mMin);
else
    fprintf('[PASS] joint limits OK (closest approach %.1f deg, J%d)\n', mMin, jMin);
end
% (c) singularity
[sMin, kS] = min(SIG);  [~, ord] = sort(abs(VMIN(:,kS)), 'descend');
msg = sprintf('sigma_min = %.4f (cond %.1f) at t = %.2f s, %s = %.1f mm; weakest direction mainly J%d and J%d (start sigma_min = %.4f)', ...
              sMin, COND(kS), t(kS), aN, Pmm(ia,kS), ord(1), ord(2), SIG(1));
if sMin < sigma_fail,     nFail = nFail+1; fprintf('[FAIL] singular: %s\n', msg);
elseif sMin < sigma_warn, nWarn = nWarn+1; fprintf('[WARN] near singular: %s\n', msg);
else,                     fprintf('[PASS] no singularity: %s\n', msg);
end
fprintf('       shoulder: min wrist-centre distance to J1 axis = %.1f mm | elbow: min angle = %.1f deg | wrist: min angle (J4||J6) = %.1f deg\n', ...
        min(RSH), min(ANGE), min(ANGW));
if any(sShoulder | sElbow | sWrist)
    nWarn = nWarn+1;
    fprintf('[WARN] shoulder/elbow/wrist proximity flagged: shoulder %d, elbow %d, wrist %d of %d samples\n', ...
            sum(sShoulder), sum(sElbow), sum(sWrist), N);
end
% (d) joint speed
[rMax, jr] = max(max(abs(Qd),[],2)./qdlim_degs(:));  [~, kr] = max(abs(Qd(jr,:)));
if rMax > 1
    nFail = nFail+1;
    fprintf('[FAIL] J%d needs %.1f deg/s (limit %.0f) at t = %.2f s -> reduce vmax_mms to about %.0f mm/s\n', ...
            jr, abs(Qd(jr,kr)), qdlim_degs(jr), t(kr), 0.9*vmax_mms/rMax);
elseif rMax > 0.8
    nWarn = nWarn+1;  fprintf('[WARN] J%d reaches %.0f%% of its speed limit\n', jr, 100*rMax);
else
    fprintf('[PASS] joint speeds OK (peak %.1f deg/s on J%d = %.0f%% of limit)\n', abs(Qd(jr,kr)), jr, 100*rMax);
end
% (e) hold quality
dev1 = max(abs(d1_um));  dev2 = max(abs(d2_um));  devO = max(dRotS);
if forceAxisOnly
    if max([dev1 dev2 devO]) > 10
        nWarn = nWarn+1;  fprintf('[WARN] hold error: max d%s = %.2f um, d%s = %.2f um, orientation = %.2f mdeg\n', lower(o1N), dev1, lower(o2N), dev2, devO);
    else
        fprintf('[PASS] %s/%s/orientation held: max d%s = %.3f um, d%s = %.3f um, orientation = %.3f mdeg\n', o1N, o2N, lower(o1N), dev1, lower(o2N), dev2, devO);
    end
else
    fprintf('[INFO] full-pose mode: orientation changes by %.3f deg along the path\n', dRotS(end)/1e3);
end
% (f) rpy gimbal lock
if max(abs(RPYdeg(2,:))) > 85
    nWarn = nWarn+1;  fprintf('[WARN] |pitch| > 85 deg: roll/yaw readouts become ill-defined (robot motion itself is fine)\n');
end
if nFail == 0, fprintf('RESULT: motion is feasible (%d warning(s))\n', nWarn);
else,          fprintf('RESULT: NOT feasible as requested (%d failure(s), %d warning(s))\n', nFail, nWarn); end

fprintf('\n---- Which joints move? ----\n');
for j = 1:6
    fprintf('J%d: range %8.3f deg | total sweep %8.3f deg | peak speed %7.2f deg/s -> %s\n', j, rangeJ(j), sweep(j,end), ...
            max(abs(Qd(j,:))), ternary(rangeJ(j) > 0.01,'MOVES','constant'));
end

%% ===================== 5) VALUES EVERY tableStep_s =================
tt = unique(round([0:tableStep_s:t(end), t(end)], 9));
ti = arrayfun(@(x) find(abs(t-x) < 1e-7, 1), tt);
fprintf('\n=========== VALUES EVERY %.1f s ===========\n', tableStep_s);
fprintf(' t[s] |   x[mm]     y[mm]     z[mm] |  roll[deg] pitch[deg]  yaw[deg] |     J1      J2      J3      J4      J5      J6 [deg] | v[mm/s] | sig_min | d%s[um] d%s[um] ori[mdeg]\n', lower(o1N), lower(o2N));
for k = ti
    fprintf('%5.2f | %9.3f %9.3f %9.3f | %10.4f %10.4f %10.4f | %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f | %7.2f | %7.4f | %6.2f %6.2f %8.3f\n', ...
            t(k), Pmm(:,k), RPYdeg(:,k), Qdeg(:,k), Vee(k), SIG(k), d1_um(k), d2_um(k), dRotS(k));
end
names = {'t_s','x_mm','y_mm','z_mm','roll_deg','pitch_deg','yaw_deg','J1_deg','J2_deg','J3_deg','J4_deg','J5_deg','J6_deg', ...
         'speed_mms','sigma_min','cond',['d' lower(o1N) '_um'],['d' lower(o2N) '_um'],'rot_dev_mdeg', ...
         'shoulder_dist_mm','elbow_ang_deg','wrist_ang_deg'};
tbl = array2table([t(:), Pmm', RPYdeg', Qdeg', Vee(:), SIG(:), COND(:), d1_um(:), d2_um(:), dRotS(:), RSH(:), ANGE(:), ANGW(:)], ...
                  'VariableNames', names);
writetable(tbl, csvFile);
fprintf('\nFull-rate data (%d rows) saved to %s\n', N, csvFile);

%% ===================== 6) PLOTS (one window per plot) ==============
lab = {'x','y','z'};  rlab = {'roll','pitch','yaw'};  jl = arrayfun(@(j) sprintf('J%d',j), 1:6, 'UniformOutput', false);
cols = lines(6);  cur = gobjects(1,0);          % cur = time cursors that follow the animation

% ---- Fig 1: position (unchanged) ----
figure('Name','1 Position','Color','w','Position',[40 40 1250 780]);
for i = 1:3
    ax = subplot(3,2,2*i-1);  plot(t, Pmm(i,:), 'LineWidth',1.6);  hold on;  grid on;
    plot(t(ti), Pmm(i,ti), 'ro', 'MarkerFaceColor','r');
    ylabel(sprintf('%s [mm]', lab{i}));  if i ~= ia, setflat(ax, Pmm(i,:), 1); end
    if i == 1, title('Absolute position (red = table rows)'); end
    if i == 3, xlabel('time [s]'); end
    ax = subplot(3,2,2*i);
    if i == ia
        d = Pmm(i,:) - Pmm(i,1);  ylabel(sprintf('\\Delta%s from start [mm]', lab{i}));
        title(sprintf('Change from start | distance covered = %.3f mm', d(end)));
    else
        d = (Pmm(i,:) - Pmm(i,1))*1e3;  ylabel(sprintf('\\Delta%s [\\mum]', lab{i}));
        setflat(ax, d, 1);  title(sprintf('max |\\Delta%s| = %.3f \\mum', lab{i}, max(abs(d))));
    end
    hold on;  plot(t, d, 'LineWidth',1.6);  plot(t(ti), d(ti), 'ro', 'MarkerFaceColor','r');  grid on;
    if i == 3, xlabel('time [s]'); end
end
% ---- Fig 2: orientation (unchanged) ----
figure('Name','2 Orientation','Color','w','Position',[70 60 1250 780]);
for i = 1:3
    ax = subplot(3,2,2*i-1);  plot(t, RPYdeg(i,:), 'LineWidth',1.6);  hold on;  grid on;
    plot(t(ti), RPYdeg(i,ti), 'ro', 'MarkerFaceColor','r');
    ylabel(sprintf('%s [deg]', rlab{i}));  setflat(ax, RPYdeg(i,:), 0.5);
    if i == 1, title('Absolute orientation (R = Rz*Ry*Rx)'); end
    if i == 3, xlabel('time [s]'); end
    ax = subplot(3,2,2*i);  d = (RPYdeg(i,:) - RPYdeg(i,1))*1e3;
    plot(t, d, 'LineWidth',1.6);  hold on;  grid on;  plot(t(ti), d(ti), 'ro', 'MarkerFaceColor','r');
    ylabel(sprintf('\\Delta%s [mdeg]', rlab{i}));  setflat(ax, d, 1);
    title(sprintf('max |\\Delta%s| = %.3f mdeg', rlab{i}, max(abs(d))));
    if i == 3, xlabel('time [s]'); end
end

% ---- Fig 3: gripper speed |v|, vx, vy, vz ----
[~,a] = newfig_px('3 Gripper speed', 3, 620);
plot(a, t, Vee, 'k', 'LineWidth',1.6);  plot(a, t, v(1,:), 'r:', t, v(2,:), 'g:', t, v(3,:), 'b:', 'LineWidth',1.4);
ylabel(a,'mm/s');  xlabel(a,'t (s)');  title(a,'Gripper speed |v| (black), vx vy vz');  xlim(a,[t(1) t(end)]);
legend(a, {'|v|','vx','vy','vz'}, 'Location','best');  cur(end+1) = add_cursor(a);

% ---- Fig 4: joint angles (J1 thick, J6 dashed) ----
[~,a] = newfig_px('4 Joint angles', 4, 620);
plot_joints(a, t, Qdeg, cols, jl);
ylabel(a,'deg');  xlabel(a,'t (s)');  title(a,'Joint angles (J1 thick, J6 dashed)');  xlim(a,[t(1) t(end)]);  cur(end+1) = add_cursor(a);

% ---- Fig 5: joint speeds ----
[~,a] = newfig_px('5 Joint speeds', 5, 620);
plot_joints(a, t, Qd, cols, jl);
ylabel(a,'deg/s');  xlabel(a,'t (s)');  title(a,'Joint speeds (J1 thick, J6 dashed on top)');  xlim(a,[t(1) t(end)]);  cur(end+1) = add_cursor(a);

% ---- Fig 6: joint rotation from start ----
[~,a] = newfig_px('6 Joint rotation from start', 6, 620);
plot_joints(a, t, qrel, cols, jl);
ylabel(a,'deg');  xlabel(a,'t (s)');  title(a,'Joint rotation from start (J1 thick, J6 dashed on top)');  xlim(a,[t(1) t(end)]);  cur(end+1) = add_cursor(a);

% ---- Fig 7: singularity - shoulder, elbow, wrist, overall Jacobian sigma_min ----
fS = figure('Name','7 Singularity: shoulder / elbow / wrist','NumberTitle','off','Color','w','Position',[60+35*7 40 1000 780]);
aS1 = subplot(4,1,1,'Parent',fS);  hold(aS1,'on');  grid(aS1,'on');
plot(aS1, t, RSH, 'b', 'LineWidth',1.5);  plot(aS1, t([1 end]), [1 1]*rshThr, 'r--');
ylabel(aS1,'mm');  title(aS1,'SHOULDER: wrist-centre distance from J1 axis (singular when -> 0)');  xlim(aS1,[t(1) t(end)]);
aS2 = subplot(4,1,2,'Parent',fS);  hold(aS2,'on');  grid(aS2,'on');
plot(aS2, t, ANGE, 'Color',[0.85 0.33 0.1], 'LineWidth',1.5);  plot(aS2, t([1 end]), [1 1]*angThr, 'r--');
ylabel(aS2,'deg');  title(aS2,'ELBOW: angle between upper arm and forearm (singular when -> 0 or 180)');  xlim(aS2,[t(1) t(end)]);
aS3 = subplot(4,1,3,'Parent',fS);  hold(aS3,'on');  grid(aS3,'on');
plot(aS3, t, ANGW, 'Color',[0.47 0.67 0.19], 'LineWidth',1.5);  plot(aS3, t([1 end]), [1 1]*angThr, 'r--');
ylabel(aS3,'deg');  title(aS3,'WRIST: angle between J4 and J6 axes (singular when -> 0, i.e. J5 = 0)');  xlim(aS3,[t(1) t(end)]);
aS4 = subplot(4,1,4,'Parent',fS);  hold(aS4,'on');  grid(aS4,'on');
plot(aS4, t, SIG, 'k', 'LineWidth',1.5);  plot(aS4, t([1 end]), [1 1]*sigma_warn, '--', 'Color',[0.9 0.6 0]);
plot(aS4, t([1 end]), [1 1]*sigma_fail, 'r--');
ylabel(aS4,'\sigma_{min}(J)');  xlabel(aS4,'t (s)');  title(aS4,'Overall Jacobian minimum singular value');  xlim(aS4,[t(1) t(end)]);
cur = [cur, add_cursor(aS1), add_cursor(aS2), add_cursor(aS3), add_cursor(aS4)];

% ---- Fig 8: range and total sweep (bar chart, no cursor) ----
[~,a] = newfig_px('8 Joint range and sweep', 8, 620);
bar(a, categorical(jl, jl), [rangeJ, sweep(:,end)]);
legend(a, {'range (max-min)','total sweep'}, 'Location','best');
ylabel(a,'deg');  title(a,'How much each joint rotates');
drawnow;

%% ===================== 7) ANIMATION (looping + video of first pass) ======================
jointIdx = [2 3 4 7 10 13];   % chain columns of J1..J6 (DH row + 1; the other columns are the fixed rows)
figA = figure('Name','Animation','NumberTitle','off','Color','w','Position',[80 50 1300 720]);
ax3 = axes('Parent',figA,'Position',[0.04 0.08 0.60 0.86]);  hold(ax3,'on');  grid(ax3,'on');  axis(ax3,'equal');  view(ax3,135,25);
xlabel(ax3,'X [mm]');  ylabel(ax3,'Y [mm]');  zlabel(ax3,'Z [mm]');
allpts = reshape(Chain*1e3, 3, []);  lo3 = min(allpts,[],2) - 150;  hi3 = max(allpts,[],2) + 150;
lo3(3) = min(lo3(3), -50);
xlim(ax3,[lo3(1) hi3(1)]);  ylim(ax3,[lo3(2) hi3(2)]);  zlim(ax3,[lo3(3) hi3(3)]);
plot3(ax3, Pmm(1,:), Pmm(2,:), Pmm(3,:), '--', 'Color',[.7 .7 .7], 'LineWidth',1);
hLink  = plot3(ax3, nan,nan,nan, '-', 'Color',[0.15 0.35 0.75], 'LineWidth',5);
hJoint = gobjects(6,1);
for j = 1:6
    hJoint(j) = plot3(ax3, nan,nan,nan, 'o', 'MarkerSize',10, 'MarkerFaceColor',cols(j,:), 'MarkerEdgeColor','k');
end
hEE    = plot3(ax3, nan,nan,nan, 's', 'MarkerSize',11, 'MarkerFaceColor','y', 'MarkerEdgeColor','k');
hTrace = plot3(ax3, nan,nan,nan, 'r-', 'LineWidth',2);
hAx = gobjects(3,1);  axCol = {'r','g','b'};
for a = 1:3, hAx(a) = plot3(ax3, nan,nan,nan, axCol{a}, 'LineWidth',2.5); end
plot3(ax3, 0,0,0, 'ks', 'MarkerSize',12, 'MarkerFaceColor','k');
legend(ax3, [hLink hEE hTrace hJoint(1)], {'links','end effector','EE path','joints'}, 'Location','northeast');
axT = axes('Parent',figA,'Position',[0.67 0.05 0.31 0.90]);  axis(axT,'off');
hTxt = text(axT, 0, 1, '', 'Units','normalized', 'FontName','FixedWidth', 'FontSize',10, ...
            'VerticalAlignment','top', 'Interpreter','none');

% ---- video: recorded on the FIRST pass only, while the animation plays live ----
rec = saveVideo;
if rec
    try
        vw = VideoWriter(videoFile, 'MPEG-4');
    catch
        videoFile = [regexprep(videoFile,'\.\w+$',''), '.avi'];   % MPEG-4 not available -> AVI fallback
        vw = VideoWriter(videoFile, 'Motion JPEG AVI');
    end
    vw.FrameRate = max(1, round(playSpeed/(dt*max(1,drawEvery))));  % video plays at real speed
    open(vw);
    fprintf('\nRecording animation (first pass) ...\n');
end
idxA = 1:max(1,drawEvery):N;  if idxA(end) ~= N, idxA(end+1) = N; end
axLen = 60;
while isgraphics(figA)
    tic0 = tic;
    for k = idxA
        if ~isgraphics(figA), break; end
        C = Chain(:,:,k)*1e3;
        set(hLink, 'XData',C(1,:), 'YData',C(2,:), 'ZData',C(3,:));
        for j = 1:6
            set(hJoint(j), 'XData',C(1,jointIdx(j)), 'YData',C(2,jointIdx(j)), 'ZData',C(3,jointIdx(j)));
        end
        set(hEE, 'XData',C(1,end), 'YData',C(2,end), 'ZData',C(3,end));
        set(hTrace, 'XData',Pmm(1,1:k), 'YData',Pmm(2,1:k), 'ZData',Pmm(3,1:k));   % trail restarts every loop
        for a = 1:3                                % tool axes: stay parallel -> orientation is held
            d = Rt(:,a,k)*axLen;
            set(hAx(a), 'XData',[C(1,end) C(1,end)+d(1)], 'YData',[C(2,end) C(2,end)+d(2)], 'ZData',[C(3,end) C(3,end)+d(3)]);
        end
        for hc = cur                               % cursors in all plot windows follow (and restart with the loop)
            if isgraphics(hc), set(hc, 'XData',[t(k) t(k)]); end
        end
        set(hTxt, 'String', sprintf(['t = %6.2f s\nspeed = %7.2f mm/s\nsigma_min = %.4f\n\n' ...
            'x = %9.3f mm\ny = %9.3f mm\nz = %9.3f mm\n\n' ...
            'roll  = %9.4f deg\npitch = %9.4f deg\nyaw   = %9.4f deg\n\n' ...
            'J1 = %8.3f deg\nJ2 = %8.3f deg\nJ3 = %8.3f deg\nJ4 = %8.3f deg\nJ5 = %8.3f deg\nJ6 = %8.3f deg\n\n' ...
            'd%s = %+7.2f um\nd%s = %+7.2f um\norientation dev. = %6.2f mdeg'], ...
            t(k), Vee(k), SIG(k), Pmm(:,k), RPYdeg(:,k), Qdeg(:,k), lower(o1N), d1_um(k), lower(o2N), d2_um(k), dRotS(k)));
        flags = '';
        if sShoulder(k), flags = [flags ' SHOULDER']; end
        if sElbow(k),    flags = [flags ' ELBOW'];    end
        if sWrist(k),    flags = [flags ' WRIST'];    end
        if sSigma(k),    flags = [flags ' JACOBIAN']; end
        title(ax3, sprintf('JAKA ZU5   t = %.2f s   %s = %.1f mm   %s', t(k), lower(aN), Pmm(ia,k), ...
              ternary(isSing(k), ['NEAR SINGULARITY:' flags], 'OK')), ...
              'Color', ternary(isSing(k), [0.85 0 0], [0 0 0]));
        if rec, drawnow; else, drawnow limitrate; end     % full redraw while recording
        if rec, writeVideo(vw, getframe(figA)); end       % save this frame (first pass only)
        pause(max(0, t(k)/playSpeed - toc(tic0)));        % always real-time, so the animation keeps moving
    end
    if rec
        close(vw);  rec = false;                          % first pass finished -> video saved automatically
        fprintf('Video saved: %s\n', fullfile(pwd, videoFile));
    end
    if ~loopAnim, break; end
    if isgraphics(figA), pause(0.5); end           % short pause, then replay from t = 0
end
if rec                                            % window closed before the first pass finished
    close(vw);
    fprintf('Video saved (partial): %s\n', fullfile(pwd, videoFile));
end

%% ================= functions =================
function [p, R, info] = fk_zu5(q)
    % Modified DH, T_i = Rx(alpha) Tx(a) Rz(theta) Tz(d), copied from the URDF
    % (src/jaka_description/urdf/arm.xacro). Joint zeros match the JAKA controller.
    % rows = [alpha_{i-1}, a_{i-1} (mm), theta_offset, d_i (mm), joint#]
    DH = [ 0,        0,        0,      120.15,  1;     % row 1  Joint 1 (origin z 120.15)
           1.5708,   0,        0,      0,       2;     % row 2  Joint 2 (rotation only, as URDF rx)
           0,        430,      0,      0,       3;     % row 3  Joint 3 (move x 430, then rotate)
           0,        0,        pi/2,   0,       0;     % row 4  Fixed, turn so x points along the old y
           0,        -0.01185, -pi/2,  0,       0;     % row 5  Fixed, J4 y offset, then turn back
           0,        368.5,    0,      -114,    4;     % row 6  Joint 4 (move x 368.5, z -114, then rotate)
           0,        0,        pi/2,   0,       0;     % row 7  Fixed, turn so x points along the old y
           0,        -113.5,   -pi/2,  0,       0;     % row 8  Fixed, move y -113.5, then turn back
           1.5708,   0,        0,      0,       5;     % row 9  Joint 5 (rotation only)
           0,        0,        pi/2,   0,       0;     % row 10 Fixed, turn so x points along the old y
           0,        107,      -pi/2,  0,       0;     % row 11 Fixed, move y +107, then turn back
           -1.5708,  0,        0,      0,       6 ];   % row 12 Joint 6 (rotation only)
    tcp = [-10.687; 1.676; 153.578];            % URDF tool_tip in the flange frame [mm] (gripper CLOSED)
    n = size(DH,1);  T = eye(4);
    chain = zeros(3, n+2);  Zax = zeros(3,6);  Org = zeros(3,6);
    for i = 1:n
        al = DH(i,1);  a = DH(i,2);  d = DH(i,4);  j = DH(i,5);
        th = DH(i,3);  if j > 0, th = th + q(j); end
        ca = cos(al); sa = sin(al); ct = cos(th); st = sin(th);
        T = T*[ ct,     -st,     0,    a;
                st*ca,   ct*ca, -sa,  -sa*d;
                st*sa,   ct*sa,  ca,   ca*d;
                0,       0,      0,   1 ];
        chain(:,i+1) = T(1:3,4)/1000;
        if j > 0, Zax(:,j) = T(1:3,3);  Org(:,j) = T(1:3,4)/1000; end
    end
    T = T*[eye(3) tcp; 0 0 0 1];                 % flange -> tool tip
    chain(:,end) = T(1:3,4)/1000;                % draw the arm up to the tool tip
    p = T(1:3,4)/1000;  R = T(1:3,1:3);
    if nargout > 2, info.chain = chain;  info.Z = Zax;  info.O = Org; end
end

function J = jac_geo(p, info)                       % geometric Jacobian [m ; rad]
    J = zeros(6,6);
    for i = 1:6
        J(1:3,i) = cross(info.Z(:,i), p - info.O(:,i));
        J(4:6,i) = info.Z(:,i);
    end
end

function [angW, angE, rsh] = sing_angles(info)      % wrist / elbow angle [deg], shoulder distance [mm]
    Z = info.Z;  O = info.O*1000;                   % joint axes, joint origins [mm]
    angW = asind(min(1, norm(cross(Z(:,4), Z(:,6)))));          % J4 axis vs J6 axis (wrist, J5 = 0)
    u = O(:,3) - O(:,2);  f = O(:,4) - O(:,3);                  % upper arm, forearm
    u = u - (u'*Z(:,2))*Z(:,2);  f = f - (f'*Z(:,3))*Z(:,3);   % offsets along the joint axes removed
    angE = asind(min(1, norm(cross(u,f))/(norm(u)*norm(f))));   % elbow (J3 = 0 or 180)
    rsh  = hypot(O(1,5), O(2,5));                               % wrist centre distance from joint-1 axis
end

function [q, nrm] = ik_dls(q, pT, RT)
    lam = 1e-4;  h = 1e-7;
    for it = 1:200
        e = pose_err(q, pT, RT);
        if norm(e) < 1e-10, break; end
        J = zeros(6,6);
        for j = 1:6
            dq = zeros(6,1);  dq(j) = h;
            J(:,j) = (pose_err(q+dq, pT, RT) - e)/h;
        end
        q = q - (J'*J + lam*eye(6)) \ (J'*e);
    end
    nrm = norm(pose_err(q, pT, RT));
end

function e = pose_err(q, pT, RT)
    [p, R] = fk_zu5(q);
    e = [p - pT; rotvec(R*RT')];
end

function w = rotvec(R)
    ang = acos(max(-1, min(1, (trace(R)-1)/2)));
    if ang < 1e-10, w = zeros(3,1);
    else, w = ang/(2*sin(ang)) * [R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)]; end
end

function R = rodrigues(w)
    th = norm(w);  if th < 1e-12, R = eye(3); return; end
    k = w/th;  K = [0 -k(3) k(2); k(3) 0 -k(1); -k(2) k(1) 0];
    R = eye(3) + sin(th)*K + (1-cos(th))*(K*K);
end

function R = rpy2R(r)                               % R = Rz(yaw)*Ry(pitch)*Rx(roll)
    cr = cos(r(1)); sr = sin(r(1)); cp = cos(r(2)); sp = sin(r(2)); cy = cos(r(3)); sy = sin(r(3));
    R = [cy -sy 0; sy cy 0; 0 0 1]*[cp 0 sp; 0 1 0; -sp 0 cp]*[1 0 0; 0 cr -sr; 0 sr cr];
end

function rpy = R2rpy(R)
    rpy = [atan2(R(3,2), R(3,3)); atan2(-R(3,1), hypot(R(1,1), R(2,1))); atan2(R(2,1), R(1,1))];
end

function a = wrap180(a), a = mod(a + 180, 360) - 180; end

function [T, sfun] = make_profile(L, mode, vmax, amax, Tq)   % L in mm; sfun(t) -> 0..1
    if strcmpi(mode,'quintic')
        T = Tq;  sfun = @(t) quintic(min(max(t/T,0),1));
    else
        if L < vmax^2/amax, ta = sqrt(L/amax); vp = amax*ta; tc = 0;
        else,               ta = vmax/amax;    vp = vmax;    tc = (L - vmax*ta)/vmax; end
        T = 2*ta + tc;  sfun = @(t) trap_s(t, ta, tc, vp, amax, T, L);
    end
end
function s = quintic(u), s = 10*u.^3 - 15*u.^4 + 6*u.^5; end
function s = trap_s(t, ta, tc, vp, a, T, L)
    t = min(max(t,0),T);  d = zeros(size(t));
    i1 = t < ta;  i2 = t >= ta & t < ta+tc;  i3 = t >= ta+tc;
    d(i1) = 0.5*a*t(i1).^2;
    d(i2) = 0.5*a*ta^2 + vp*(t(i2) - ta);
    d(i3) = L - 0.5*a*(T - t(i3)).^2;
    s = d/L;
end
function D = tgrad(F, t)
D = zeros(size(F));
for i = 1:size(F,1)
    D(i,:) = gradient(F(i,:), t);
end
end

function [f, ax] = newfig_px(name, n, h)            % n-th plot window (cascaded), with one axes
    f  = figure('Name',name,'NumberTitle','off','Color','w','Position',[60+35*n 90+10*n 1000 h]);
    ax = axes('Parent',f);  hold(ax,'on');  grid(ax,'on');
end
function plot_joints(ax, t, Y, cols, names)         % J1 thick underneath, J6 dashed on top so identical curves both stay visible
    lw = [4 1.3 1.3 1.3 1.3 1.6];
    ls = {'-','-','-','-','-','--'};
    for i = 1:6
        plot(ax, t, Y(i,:), ls{i}, 'Color', cols(i,:), 'LineWidth', lw(i));
    end
    legend(ax, names, 'NumColumns',6, 'Location','north', 'FontSize',8);
end
function setflat(ax, y, minHalf)
    c = (max(y) + min(y))/2;  h = max(minHalf, 0.6*(max(y) - min(y)));  ylim(ax, [c-h c+h]);
end
function h = add_cursor(ax)
    hold(ax,'on');  yl = ylim(ax);  ylim(ax, yl);  h = plot(ax, [0 0], yl, 'k:', 'LineWidth',1);
    set(get(get(h,'Annotation'),'LegendInformation'),'IconDisplayStyle','off');   % keep cursor out of legends
end
function out = ternary(c, a, b), if c, out = a; else, out = b; end, end