%% ===================================================================
%  JAKA ZU5 (RViz / simulation) : X move, Exp 1 (v50 / a100)  -  PLANNED vs ACTUAL from TWO CSV files
%    PLANNED = commanded.csv            (t_cmd_s, J1..J6_cmd_deg, phase_code)
%    ACTUAL  = actual_joint_states.csv  (t_s, J1..J6_actual_deg)
%    NAME    = exp1_v50_a100_X_robot_8ms_1.csv  -> NOT read, used ONLY to name the results folder:
%              <file name before _robot_8ms>_RVIZ_RESULTS   e.g.  exp1_v50_a100_X_RVIZ_RESULTS
%  You select 3 CSV files (any order); one folder is created per run, named from the 3rd file.
%  Both data files hold joint angles only, so everything else is computed here:
%    pose        : forward kinematics fk_zu5(q) at the tool tip, R = Rz*Ry*Rx
%    joint speed : qdot = dq/dt
%    gripper speed formula :  [vx; vy; vz] = Jv(q) * qdot ,   |v| = sqrt(vx^2 + vy^2 + vz^2)
%                  Jv = first 3 rows of the geometric Jacobian at the tool tip
%  GAP: if the actual log jumps in time, the last value is held (8 ms samples) over the gap; the log starts at t = 0.
%  CUTOFF: commanded data uses phase_code 0-2 only (the RViz commanded.csv has no phase 3/4 anyway). Actual data stops at the first
%           sample matching the final phase-2 commanded J1..J6 values rounded to 3 decimals.
%           Phase codes 3/4 and all later actual settling/rest data are excluded from plots.
%  TIME: both files are plotted on their own logged time (no shift), so any delay of the
%        robot behind the command is visible up to the phase-2 endpoint.
%  Figures (PNG + .fig saved in <prefix>_RVIZ_RESULTS/):
%     1 Position   2 Orientation   3 Gripper speed   4 Joint angles   5 Joint speeds
%     6 Joint rotation from start  7 Singularity     8 Joint range and sweep   9 Tracking error
%  Report ends with a SPEED TABLE: speed | reached along the moving axis | max actual gripper speed |
%     max deviation of the 2 held axes | max change of rx, ry, rz (one row per speed run already processed)
%% ===================================================================
diary off;  clear;  clc;  close all;

% --- WHITE background + dark text in every figure (also when MATLAB is in dark theme)
try, theme(groot,'light'); catch, end
set(groot, 'defaultFigureColor','w', 'defaultAxesColor','w', ...
    'defaultAxesXColor','k', 'defaultAxesYColor','k', 'defaultAxesZColor','k', ...
    'defaultAxesGridColor','k', 'defaultAxesMinorGridColor','k', ...
    'defaultTextColor','k', 'defaultLegendColor','w', 'defaultLegendTextColor','k', ...
    'defaultLegendEdgeColor',[0.5 0.5 0.5]);

%% ============================ 1) INPUTS ============================
% The 3 CSV files of ONE run. Leave all three EMPTY ('') -> a window opens, select the 3 files (Ctrl-click, any order):
%    *command*.csv  = PLANNED | *actual*.csv = ACTUAL | the third file (e.g. exp1_v50_a100_X_robot_8ms_1.csv) = NAME ONLY
% Or type the names here (files next to this .m file).
cmdName = '';      % e.g. 'commanded.csv'                          PLANNED
actName = '';      % e.g. 'actual_joint_states.csv'                ACTUAL
refName = '';      % e.g. 'exp1_v50_a100_X_robot_8ms_1.csv'        only gives the run name (not read)
tFrom_s   = 0;        % plots start here [s]
tTo_s     = Inf;      % plots end here [s]; Inf = end of the data
gapThr_s  = 0.1;      % a time jump larger than this in the actual log is filled by holding the last value
dtFill_s  = 0.008;    % sample time of the filled values [s]
winS      = 0.08;     % [s] window for ACTUAL joint speeds (local straight-line fit; time stamps jitter)
sigma_warn = 0.05;  sigma_fail = 0.01;   % thresholds on sigma_min(J)
angThr     = 8;                          % deg, wrist and elbow flags
rshThr     = 30;                         % mm, shoulder flag

here = fileparts(mfilename('fullpath'));  if isempty(here), here = pwd; end
[cmdFile, actFile, refFile] = pick_csvs(here, cmdName, actName, refName);
[~, cmdN] = fileparts(cmdFile);  cmdName = [cmdN '.csv'];
[~, actN] = fileparts(actFile);  actName = [actN '.csv'];
[~, refN] = fileparts(refFile);
prefix  = regexprep(refN, '_(robot|model)_8ms.*$', '');               % exp1_v50_a100_X_robot_8ms_1 -> exp1_v50_a100_X
expTag  = strrep(prefix, '_', ' ');                                   % written in the title of every plot
resultsSuffix = 'RVIZ_RESULTS';                                       % RViz runs (use 'REAL_RESULTS' for the real robot)
outDir  = fullfile(here, [prefix '_' resultsSuffix]);                 % ONE results folder per run
if ~exist(outDir, 'dir'), mkdir(outDir); end
if exist(fullfile(outDir, 'report.txt'), 'file'), delete(fullfile(outDir, 'report.txt')); end
diary(fullfile(outDir, 'report.txt'));

%% ============================ 2) READ THE CSV FILES ================
C = readtable(cmdFile);  A = readtable(actFile);

% ---- PHASE-CODE CUTOFF: use only phases 0, 1 and 2 ----
% Phase codes 3 and 4 are intentionally excluded from ALL calculations and plots.
if ~ismember('phase_code', C.Properties.VariableNames)
    error('commanded.csv must contain a phase_code column.');
end
C = C(C.phase_code <= 2, :);
if isempty(C)
    error('No commanded samples found for phase_code <= 2.');
end

% Final commanded joint state of phase 2, compared at 3 decimal places.
cmdCols = arrayfun(@(j) sprintf('J%d_cmd_deg',j), 1:6, 'UniformOutput', false);
actCols = arrayfun(@(j) sprintf('J%d_actual_deg',j), 1:6, 'UniformOutput', false);
phase2Target = zeros(1,6);
for j = 1:6
    cmdValues = C.(cmdCols{j});
    phase2Target(j) = cmdValues(end);
end
phase2Target3 = round(phase2Target, 3);

% Stop ACTUAL joint-state data at the FIRST sample that matches the final
% phase-2 commanded joint state to 3 decimals. Later settling/rest data is
% not used in calculations, summaries, or plots.
actualQAll = A{:,actCols};
matchPhase2End = all(round(actualQAll, 3) == phase2Target3, 2);
idxPhase2End = find(matchPhase2End, 1, 'first');
if isempty(idxPhase2End)
    error(['Actual joint states never match the final phase-2 commanded ', ...
           'joint angles to 3 decimal places. Check the CSV data.']);
end
A = A(1:idxPhase2End, :);

fprintf('RUN NAME (from %s): %s  ->  results folder %s\n', refN, prefix, outDir);
fprintf('PHASE CUTOFF: commanded data limited to phase_code <= 2.\n');
fprintf('Final phase-2 command time: %.6f s\n', C.t_cmd_s(end));
fprintf('Final phase-2 target [J1..J6] at 3 decimals: %s\n', ...
    sprintf('%.3f ', phase2Target3));
fprintf('Actual data stopped at first 3-decimal match: t = %.6f s (row %d).\n', ...
    A.t_s(end), idxPhase2End);
fprintf('Phase-code 3/4 commands and all later actual samples are excluded.\n');

jn = arrayfun(@(j) sprintf('J%d',j), 1:6, 'UniformOutput', false);
lab = {'x','y','z'};  rlab = {'roll','pitch','yaw'};

tP = C.t_cmd_s';  QP = zeros(6,numel(tP));
tA = A.t_s';      QA = zeros(6,numel(tA));
for j = 1:6
    QP(j,:) = C.(cmdCols{j})';
    QA(j,:) = A.(actCols{j})';
end
nRaw = numel(tA);

% ---- fill only time gaps that occur BEFORE the phase-2 actual cutoff ----
[tA, QA, gaps] = hold_gaps(tA, QA, gapThr_s, dtFill_s);

%% ============ 3) DERIVED SIGNALS ===================================
QdP = tgrad(QP, tP);                      % planned joint speeds [deg/s]
QdA = lslope(QA, tA, winS);               % actual joint speeds [deg/s]
[PP, RP, vP, SIGP, ANGWP, ANGEP, RSHP] = kin_all(QP, QdP);   % mm, deg, mm/s
[PA, RA, vA, SIGA, ANGWA, ANGEA, RSHA] = kin_all(QA, QdA);
VeeP = sqrt(sum(vP.^2, 1));  VeeA = sqrt(sum(vA.^2, 1));     % gripper speed [mm/s]
RP = rad2deg(unwrap(deg2rad(RP), [], 2));
RA = rad2deg(unwrap(deg2rad(RA), [], 2));
RA = RA + 360*round((RP(:,1) - RA(:,1))/360);

qrelP = QP - QP(:,1);                   qrelA = QA - QA(:,1);
sweepP = sum(abs(diff(QP,1,2)), 2);     sweepA = sum(abs(diff(QA,1,2)), 2);
rangeP = max(QP,[],2) - min(QP,[],2);   rangeA = max(QA,[],2) - min(QA,[],2);

% tracking error actual - planned (planned held at its end value after the command file ends)
tq    = min(max(tA, tP(1)), tP(end));
ePos  = PA - interp1(tP(:), PP', tq(:))';
eRot  = wrap180(RA - interp1(tP(:), RP', tq(:))');
eJnt  = QA - interp1(tP(:), QP', tq(:))';

[~, ia] = max(max(PP,[],2) - min(PP,[],2));  aN = upper(lab{ia});   % moving axis
tEnd = max(tA(end), tP(end));  if isfinite(tTo_s), tEnd = tTo_s; end
xl = [tFrom_s tEnd];

%% ============ 4) SUMMARY IN THE COMMAND WINDOW =====================
fprintf('================ PLANNED vs ACTUAL ================\n');
fprintf('planned : %s | %d samples, t = %.3f ... %.3f s\n', cmdName, numel(tP), tP(1), tP(end));
fprintf('actual  : %s | %d logged samples, %d after filling, t = %.3f ... %.3f s\n', actName, nRaw, numel(tA), tA(1), tA(end));
for g = 1:size(gaps,1)
    fprintf('gap held: t = %.6f ... %.6f s (%.6f s)\n', gaps(g,1), gaps(g,2), gaps(g,2)-gaps(g,1));
end
kP = find(max(abs(QP - QP(:,1)),[],1) > 0.005, 1);
kA = find(max(abs(QA - QA(:,1)),[],1) > 0.005, 1);
fprintf('motion start: planned %.3f s | actual %.3f s\n', tP(kP), tA(kA));
fprintf('moving axis: %s\n', aN);
fprintf('\n---- Distance along %s ----\n', aN);
fprintf('planned: %+.3f mm (%.3f -> %.3f) | actual: %+.3f mm (%.3f -> %.3f) | difference %+.3f mm\n', ...
    PP(ia,end)-PP(ia,1), PP(ia,1), PP(ia,end), PA(ia,end)-PA(ia,1), PA(ia,1), PA(ia,end), ...
    (PA(ia,end)-PA(ia,1)) - (PP(ia,end)-PP(ia,1)));
fprintf('peak gripper speed: planned %.2f mm/s | actual %.2f mm/s\n', max(VeeP), max(VeeA));
fprintf('\n---- Joints: range / total sweep / peak speed (planned | actual) ----\n');
for j = 1:6
    fprintf('J%d: range %7.3f | %7.3f deg   sweep %7.3f | %7.3f deg   peak %6.2f | %6.2f deg/s\n', j, ...
        rangeP(j), rangeA(j), sweepP(j), sweepA(j), max(abs(QdP(j,:))), max(abs(QdA(j,:))));
end
fprintf('\n---- Singularity (planned | actual) ----\n');
fprintf('sigma_min(J) minimum : %.4f | %.4f   (warn %.2f, fail %.2f)\n', min(SIGP), min(SIGA), sigma_warn, sigma_fail);
fprintf('shoulder min distance: %.1f | %.1f mm   (flag < %g)\n', min(RSHP), min(RSHA), rshThr);
fprintf('elbow min angle      : %.1f | %.1f deg  (flag < %g)\n', min(ANGEP), min(ANGEA), angThr);
fprintf('wrist min angle      : %.1f | %.1f deg  (flag < %g)\n', min(ANGWP), min(ANGWA), angThr);
fprintf('\n---- Tracking error actual - planned ----\n');
fprintf('max |error| position   : dx %.4f, dy %.4f, dz %.4f mm (includes time delay)\n', max(abs(ePos),[],2));
fprintf('max |error| orientation: %.4f %.4f %.4f deg\n', max(abs(eRot),[],2));
fprintf('max |error| joints     : %s deg\n', sprintf('%.3f ', max(abs(eJnt),[],2)));
fprintf('final error position   : %.4f mm | joints: %s deg\n', norm(ePos(:,end)), sprintf('%.4f ', eJnt(:,end)));

%% ---- SPEED TABLE (one row per speed; the table of all speeds of this axis already processed) ----
% reached = distance the gripper really moved along the moving axis (ACTUAL log, FK of the actual joints)
% deviations = max |change| of the two held axes over the whole move; rx ry rz = roll pitch yaw (R = Rz*Ry*Rx)
oth = setdiff(1:3, ia);  o1N = lab{oth(1)};  o2N = lab{oth(2)};            % the two held axes
tk = regexp(prefix, 'exp(\d+)_v([\d.]+)_a([\d.]+)', 'tokens', 'once', 'ignorecase');   % speed from the run name
if numel(tk) == 3
    expId = str2double(tk{1});  spdCmd = str2double(tk{2});  accCmd = str2double(tk{3});
else
    expId = NaN;  spdCmd = max(VeeP);  accCmd = NaN;                       % name not in exp<N>_v<V>_a<A> form
end
reachedMm = PA(ia,end) - PA(ia,1);                                         % [mm] reached along the moving axis
vActMax   = max(VeeA);                                                     % [mm/s] max actual gripper speed
devMax    = max(abs(PA(oth,:) - PA(oth,1)), [], 2);                        % [mm] max deviation of the 2 held axes
dRPYmax   = max(abs(RA - RA(:,1)), [], 2);                                 % [deg] max change of rx ry rz
rowNow    = [expId, spdCmd, accCmd, reachedMm, vActMax, devMax(1), devMax(2), dRPYmax(1), dRPYmax(2), dRPYmax(3)];
rowNames  = {'exp_id','speed_mms','accel_mms2','reached_mm','max_gripper_speed_mms', ...
             ['max_dev_' o1N '_mm'], ['max_dev_' o2N '_mm'], 'max_change_rx_deg','max_change_ry_deg','max_change_rz_deg'};
writetable(array2table(rowNow, 'VariableNames', rowNames), fullfile(outDir, 'speed_row.csv'));   % this run's row

% rows of the other speeds of this axis already processed (their results folders next to this file)
rowsAll = rowNow;
dd = dir(fullfile(here, ['*_' aN '_RVIZ_RESULTS']));
for i = 1:numel(dd)
    fRow = fullfile(here, dd(i).name, 'speed_row.csv');
    if dd(i).isdir && ~strcmp(fullfile(here, dd(i).name), outDir) && exist(fRow, 'file')
        try
            r = table2array(readtable(fRow));
            dup = false;
            for q = 1:size(rowsAll,1), if isequaln(rowsAll(q,1:3), r(1:3)), dup = true; end, end
            if numel(r) == numel(rowNow) && ~dup, rowsAll(end+1,:) = r(:)'; end   %#ok<AGROW>
        catch
        end
    end
end
[~, so] = sort(rowsAll(:,2));  rowsAll = rowsAll(so,:);

colT = {'speed [mm/s] (accel)', sprintf('reached along %s [mm]', aN), 'max actual gripper speed [mm/s]', ...
        sprintf('max deviation of %s [mm]', o1N), sprintf('max deviation of %s [mm]', o2N), ...
        'max change rx [deg]', 'max change ry [deg]', 'max change rz [deg]'};
wc = cellfun(@numel, colT);
fprintf('\n================ SPEED TABLE: move along %s (actual = logged joint states) ================\n', aN);
fprintf('|');  for c = 1:numel(colT), fprintf(' %*s |', wc(c), colT{c}); end;  fprintf('\n');
fprintf('|');  for c = 1:numel(colT), fprintf('%s|', repmat('-', 1, wc(c)+2)); end;  fprintf('\n');
for i = 1:size(rowsAll,1)
    rr = rowsAll(i,:);
    cells = {sprintf('%g (a%g)', rr(2), rr(3)), sprintf('%.4f', rr(4)), sprintf('%.3f', rr(5)), sprintf('%.4f', rr(6)), ...
             sprintf('%.4f', rr(7)), sprintf('%.4f', rr(8)), sprintf('%.4f', rr(9)), sprintf('%.4f', rr(10))};
    fprintf('|');  for c = 1:numel(colT), fprintf(' %*s |', wc(c), cells{c}); end;
    if isequaln(rr(1:3), rowNow(1:3)), fprintf('   <- this run (%s)\n', prefix); else, fprintf('\n'); end
end
fprintf('%d speed(s) in the table. The other speeds of axis %s appear here once their runs have been processed (rows are read from the *_%s_RVIZ_RESULTS/speed_row.csv folders next to this file).\n', ...
        size(rowsAll,1), aN, aN);
writetable(array2table(rowsAll(:, 2:end), 'VariableNames', rowNames(2:end)), fullfile(outDir, 'speed_table.csv'));
fprintf('Speed table saved to %s\n', fullfile(outDir, 'speed_table.csv'));

%% ============================ 5) PLOTS =============================
cols = lines(6);
cP = 'b';  cA = 'r';                                       % planned blue, actual red

% ---- Fig 1: position (absolute | change from start) ----
figure('Name','1 Position','Color','w','Position',[40 40 1250 780]);
for i = 1:3
    ax = subplot(3,2,2*i-1);  hold on;  grid on;
    plot(tP, PP(i,:), cP, 'LineWidth',1.8);  plot(tA, PA(i,:), [cA '--'], 'LineWidth',1.3);
    ylabel(sprintf('%s [mm]', lab{i}));  xlim(xl);
    if i ~= ia, setflat(ax, [PP(i,:) PA(i,:)], 1); end
    if i == 1, title('Absolute position'); legend({'planned','actual'}, 'Location','best'); end
    if i == 3, xlabel('time [s]'); end
    ax = subplot(3,2,2*i);  hold on;  grid on;
    dP = PP(i,:) - PP(i,1);  dA = PA(i,:) - PA(i,1);
    if i == ia
        ylabel(sprintf('\\Delta%s from start [mm]', lab{i}));
        title(sprintf('Change from start | covered: planned %.3f mm, actual %.3f mm', dP(end), dA(end)));
    else
        dP = dP*1e3;  dA = dA*1e3;  ylabel(sprintf('\\Delta%s [\\mum]', lab{i}));
        title(sprintf('max |\\Delta%s|: planned %.2f \\mum, actual %.2f \\mum', lab{i}, max(abs(dP)), max(abs(dA))));
    end
    plot(tP, dP, cP, 'LineWidth',1.8);  plot(tA, dA, [cA '--'], 'LineWidth',1.3);  xlim(xl);
    if i ~= ia, setflat(ax, [dP dA], 1); end
    if i == 3, xlabel('time [s]'); end
end

% ---- Fig 2: orientation (absolute | change from start) ----
figure('Name','2 Orientation','Color','w','Position',[70 60 1250 780]);
for i = 1:3
    ax = subplot(3,2,2*i-1);  hold on;  grid on;
    plot(tP, RP(i,:), cP, 'LineWidth',1.8);  plot(tA, RA(i,:), [cA '--'], 'LineWidth',1.3);
    ylabel(sprintf('%s [deg]', rlab{i}));  xlim(xl);  setflat(ax, [RP(i,:) RA(i,:)], 0.5);
    if i == 1, title('Absolute orientation (R = Rz*Ry*Rx)'); legend({'planned','actual'}, 'Location','best'); end
    if i == 3, xlabel('time [s]'); end
    ax = subplot(3,2,2*i);  hold on;  grid on;
    dP = RP(i,:) - RP(i,1);  dA = RA(i,:) - RA(i,1);
    plot(tP, dP, cP, 'LineWidth',1.8);  plot(tA, dA, [cA '--'], 'LineWidth',1.3);  xlim(xl);
    ylabel(sprintf('\\Delta%s [deg]', rlab{i}));  setflat(ax, [dP dA], 0.05);
    title(sprintf('max |\\Delta%s|: planned %.4f deg, actual %.4f deg', rlab{i}, max(abs(dP)), max(abs(dA))));
    if i == 3, xlabel('time [s]'); end
end

% ---- Fig 3: gripper (tool) speed  v = Jv(q)*qdot ----
[~, a1, a2] = stackfig('3 Gripper speed', 3, 780);
plot(a1, tP, VeeP, 'k', 'LineWidth',1.6);  plot(a1, tP, vP(1,:), 'r:', tP, vP(2,:), 'g:', tP, vP(3,:), 'b:', 'LineWidth',1.4);
plot(a2, tA, VeeA, 'k', 'LineWidth',1.6);  plot(a2, tA, vA(1,:), 'r:', tA, vA(2,:), 'g:', tA, vA(3,:), 'b:', 'LineWidth',1.4);
samey(a1, a2, [VeeP vP(:)'], [VeeA vA(:)']);
title(a1, sprintf('PLANNED gripper speed |v| (black), vx vy vz | peak %.1f mm/s', max(VeeP)));
title(a2, sprintf('ACTUAL gripper speed |v| (black), vx vy vz | peak %.1f mm/s', max(VeeA)));
legend(a1, {'|v|','vx','vy','vz'}, 'Location','best');
legend(a2, {'|v|','vx','vy','vz'}, 'Location','best');
ylabel(a1,'mm/s');  ylabel(a2,'mm/s');  xlabel(a2,'t (s)');  set([a1 a2], 'XLim', xl);

% ---- Fig 4: joint angles ----
[~, a1, a2] = stackfig('4 Joint angles', 4, 780);
plot_joints(a1, tP, QP, cols, jn);  plot_joints(a2, tA, QA, cols, jn);  samey(a1, a2, QP, QA);
title(a1, 'PLANNED joint angles (J1 thick, J6 dashed)');  title(a2, 'ACTUAL joint angles (J1 thick, J6 dashed)');
ylabel(a1,'deg');  ylabel(a2,'deg');  xlabel(a2,'t (s)');  set([a1 a2], 'XLim', xl);

% ---- Fig 5: joint speeds ----
[~, a1, a2] = stackfig('5 Joint speeds', 5, 780);
plot_joints(a1, tP, QdP, cols, jn);  plot_joints(a2, tA, QdA, cols, jn);  samey(a1, a2, QdP, QdA);
title(a1, 'PLANNED joint speeds (J1 thick, J6 dashed)');
title(a2, sprintf('ACTUAL joint speeds (%.0f ms fit window)', 1e3*winS));
ylabel(a1,'deg/s');  ylabel(a2,'deg/s');  xlabel(a2,'t (s)');  set([a1 a2], 'XLim', xl);

% ---- Fig 6: joint rotation from start ----
[~, a1, a2] = stackfig('6 Joint rotation from start', 6, 780);
plot_joints(a1, tP, qrelP, cols, jn);  plot_joints(a2, tA, qrelA, cols, jn);  samey(a1, a2, qrelP, qrelA);
title(a1, 'PLANNED joint rotation from start (J1 thick, J6 dashed)');  title(a2, 'ACTUAL joint rotation from start');
ylabel(a1,'deg');  ylabel(a2,'deg');  xlabel(a2,'t (s)');  set([a1 a2], 'XLim', xl);

% ---- Fig 7: singularity - shoulder, elbow, wrist, overall Jacobian sigma_min ----
fS = figure('Name','7 Singularity: shoulder / elbow / wrist','NumberTitle','off','Color','w','Position',[60+35*7 40 1000 780]);
aS1 = sing_axes(fS, 1, tP, RSHP, tA, RSHA, rshThr, 'mm',  'SHOULDER: wrist-centre distance from J1 axis (singular when -> 0)', xl, cP, cA);
legend(aS1, {'planned','actual'}, 'Location','best');
sing_axes(fS, 2, tP, ANGEP, tA, ANGEA, angThr, 'deg', 'ELBOW: angle between upper arm and forearm (singular when -> 0 or 180)', xl, cP, cA);
sing_axes(fS, 3, tP, ANGWP, tA, ANGWA, angThr, 'deg', 'WRIST: angle between J4 and J6 axes (singular when -> 0, i.e. J5 = 0)', xl, cP, cA);
aS4 = sing_axes(fS, 4, tP, SIGP, tA, SIGA, sigma_warn, '\sigma_{min}(J)', 'Overall Jacobian minimum singular value', xl, cP, cA);
plot(aS4, xl, [1 1]*sigma_fail, 'r--', 'HandleVisibility','off');
xlabel(aS4, 't (s)');

% ---- Fig 8: range and total sweep (planned vs actual) ----
[~, a] = newfig_px('8 Joint range and sweep', 8, 620);
bar(a, categorical(jn, jn), [rangeP rangeA sweepP sweepA]);
legend(a, {'range planned','range actual','total sweep planned','total sweep actual'}, 'Location','best');
ylabel(a,'deg');  title(a,'How much each joint rotates: range (max-min) and total sweep');

% ---- Fig 9 (extra): tracking error actual - planned ----
fE = figure('Name','9 Tracking error actual minus planned','NumberTitle','off','Color','w','Position',[60+35*9 40 1000 780]);
b1 = subplot(3,1,1,'Parent',fE);  hold(b1,'on');  grid(b1,'on');
plot(b1, tA, ePos(1,:), 'r', tA, ePos(2,:), 'g', tA, ePos(3,:), 'b', 'LineWidth',1.3);
plot(b1, tA, sqrt(sum(ePos.^2,1)), 'k', 'LineWidth',1.6);
ylabel(b1,'mm');  title(b1,'Position error actual - planned (dx dy dz, |e| black; planned held at its end value)');
legend(b1, {'dx','dy','dz','|e|'}, 'Location','best');
b2 = subplot(3,1,2,'Parent',fE);  hold(b2,'on');  grid(b2,'on');
plot(b2, tA, eRot(1,:), 'r', tA, eRot(2,:), 'g', tA, eRot(3,:), 'b', 'LineWidth',1.3);
ylabel(b2,'deg');  title(b2,'Orientation error actual - planned (roll pitch yaw)');  legend(b2, rlab, 'Location','best');
b3 = subplot(3,1,3,'Parent',fE);  hold(b3,'on');  grid(b3,'on');
plot_joints(b3, tA, eJnt, cols, jn);
ylabel(b3,'deg');  xlabel(b3,'t (s)');  title(b3,'Joint angle error actual - planned');
set([b1 b2 b3], 'XLim', xl);

tag_titles(expTag, []);                          % experiment tag in the title of every plot window
drawnow;
save_figures(outDir);                            % every plot window -> results folder (PNG + .fig)
fprintf('\nReport saved: %s\n', fullfile(outDir, 'report.txt'));
diary off;

%% ================= functions =================
function [cf, af, rf] = pick_csvs(here, cName, aName, rName)   % planned, actual, and the file that only gives the run name
    if ~isempty(cName) && ~isempty(aName) && ~isempty(rName)
        cf = fullfile(here, cName);  af = fullfile(here, aName);  rf = fullfile(here, rName);
        for c = {cf, af, rf}
            if exist(c{1}, 'file') ~= 2, error('File not found: %s', c{1}); end
        end
        return;
    end
    [fn, pn] = uigetfile(fullfile(here, '*.csv'), 'Select the 3 CSV files: commanded, actual joint states, robot_8ms_1 (name only)', 'MultiSelect', 'on');
    if isequal(fn, 0), error('No CSV files selected.'); end
    if ischar(fn), fn = {fn}; end
    cf = '';  af = '';  rf = '';
    for i = 1:numel(fn)
        low = lower(fn{i});
        if contains(low, 'command'),                         cf = fullfile(pn, fn{i});
        elseif contains(low, 'actual'),                      af = fullfile(pn, fn{i});
        else,                                                rf = fullfile(pn, fn{i});   % e.g. exp1_v50_a100_X_robot_8ms_1.csv
        end
    end
    if isempty(cf) || isempty(af) || isempty(rf)
        error('Select exactly 3 files: *command*.csv, *actual*.csv and the robot_8ms_1 file (used only for the folder name).');
    end
end

function [t2, Q2, gaps] = hold_gaps(t, Q, thr, dt)  % hold the previous value across time jumps, start at t = 0
    if t(1) > 0, t = [0 t];  Q = [Q(:,1) Q]; end
    t2 = [];  Q2 = [];  gaps = zeros(0,2);  s = 1;
    for k = find(diff(t) > thr)
        tf = t(k)+dt : dt : t(k+1)-dt/2;
        t2 = [t2, t(s:k), tf];                                   %#ok<AGROW>
        Q2 = [Q2, Q(:,s:k), repmat(Q(:,k), 1, numel(tf))];       %#ok<AGROW>
        gaps(end+1,:) = [t(k) t(k+1)];                           %#ok<AGROW>
        s = k + 1;
    end
    t2 = [t2, t(s:end)];  Q2 = [Q2, Q(:,s:end)];
end

function [P, RPY, v, SIG, ANGW, ANGE, RSH] = kin_all(Qdeg, Qddeg)  % FK, gripper velocity, singularity
    n = size(Qdeg,2);
    P = nan(3,n);  RPY = nan(3,n);  v = nan(3,n);
    SIG = nan(1,n);  ANGW = nan(1,n);  ANGE = nan(1,n);  RSH = nan(1,n);
    for k = 1:n
        [p, R, info] = fk_zu5(deg2rad(Qdeg(:,k)));
        J = jac_geo(p, info);
        P(:,k)   = 1000*p;                                   % mm
        RPY(:,k) = [atan2d(R(3,2), R(3,3)); asind(max(-1, min(1, -R(3,1)))); atan2d(R(2,1), R(1,1))];
        v(:,k)   = 1000*J(1:3,:)*deg2rad(Qddeg(:,k));        % gripper velocity [mm/s]
        s = svd(J);  SIG(k) = s(end);
        [ANGW(k), ANGE(k), RSH(k)] = sing_angles(info);
    end
end

function a = sing_axes(fig, n, tP, yP, tA, yA, thr, ylab, ttl, xl, cP, cA)   % one singularity subplot, planned + actual
    a = subplot(4,1,n,'Parent',fig);  hold(a,'on');  grid(a,'on');
    plot(a, tP, yP, cP, 'LineWidth',1.8);  plot(a, tA, yA, [cA '--'], 'LineWidth',1.3);
    plot(a, xl, [1 1]*thr, 'Color',[0.9 0.6 0], 'LineStyle','--', 'HandleVisibility','off');
    ylabel(a, ylab);  title(a, ttl);  xlim(a, xl);
end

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
    chain(:,end) = T(1:3,4)/1000;
    p = T(1:3,4)/1000;  R = T(1:3,1:3);
    if nargout > 2, info.chain = chain;  info.Z = Zax;  info.O = Org; end
end

function J = jac_geo(p, info)                       % geometric Jacobian [m ; rad] at the TCP p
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

function a = wrap180(a), a = mod(a + 180, 360) - 180; end

function D = tgrad(F, t)                            % derivative of every row of F against t
    D = zeros(size(F));
    for i = 1:size(F,1)
        D(i,:) = gradient(F(i,:), t);
    end
end

function D = lslope(F, t, win)                      % slope of a straight line fitted in a +-win/2 window
    n = numel(t);  D = tgrad(F, t);                 % fallback = plain derivative (isolated samples)
    for k = 1:n
        idx = find(abs(t - t(k)) <= win/2);
        if numel(idx) < 4, continue; end
        dtk = t(idx) - mean(t(idx));
        D(:,k) = (F(:,idx) - mean(F(:,idx),2)) * dtk(:) / sum(dtk.^2);
    end
end

function [f, a1, a2] = stackfig(name, n, h)         % window with 2 stacked axes: planned (top), actual (bottom)
    f  = figure('Name',name,'NumberTitle','off','Color','w','Position',[60+35*n 40+10*n 1000 h]);
    a1 = subplot(2,1,1,'Parent',f);  hold(a1,'on');  grid(a1,'on');
    a2 = subplot(2,1,2,'Parent',f);  hold(a2,'on');  grid(a2,'on');
end

function samey(a1, a2, Y1, Y2)                      % same y-range on both axes, so they can be compared
    lo = min([Y1(:); Y2(:)]);  hi = max([Y1(:); Y2(:)]);  pad = 0.06*max(hi - lo, 1e-9);
    set([a1 a2], 'YLim', [lo - pad, hi + pad]);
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

function tag_titles(tag, skipFig)                   % prefix the experiment tag to the top title(s) of every plot window
    figs = findobj(groot, 'Type','figure');
    tag = strrep(tag, '_', '\_');
    for f = figs(:)'
        if ~isempty(skipFig) && isequal(f, skipFig), continue; end
        axs = findobj(f, 'Type','axes');  if isempty(axs), continue; end
        top = -inf;
        for ax = axs(:)', p = get(ax,'Position'); top = max(top, p(2)); end
        for ax = axs(:)'
            p = get(ax,'Position');  if abs(p(2) - top) > 1e-3, continue; end
            h = get(ax,'Title');  s = get(h,'String');
            if iscell(s), if isempty(s), s = {''}; end, s{1} = [tag ' | ' s{1}]; else, s = [tag ' | ' s]; end
            set(h, 'String', s);
        end
    end
end

function save_figures(outDir)                       % every open window -> PNG (picture) + .fig (open again in MATLAB)
    figs = findobj(groot, 'Type', 'figure');
    if isempty(figs), return; end
    [~, o] = sort(arrayfun(@(f) double(f.Number), figs));  figs = figs(o);
    for i = 1:numel(figs)
        nm = regexprep(get(figs(i), 'Name'), '[^A-Za-z0-9]+', '_');  nm = regexprep(nm, '^_|_$', '');
        if isempty(nm), nm = sprintf('figure_%d', i); end
        base = fullfile(outDir, sprintf('fig%02d_%s', i, nm));
        try, print(figs(i), [base '.png'], '-dpng', '-r150'); catch err, fprintf('  (PNG not saved for %s: %s)\n', nm, err.message); end
        try, savefig(figs(i), [base '.fig']);                 catch err, fprintf('  (.fig not saved for %s: %s)\n', nm, err.message); end
    end
    fprintf('\nPlot windows saved (PNG + .fig): %d windows in %s\n', numel(figs), outDir);
end