%% ===================================================================
%  JAKA ZU5 : CIRCLE move (XY / YZ / XZ) - REAL and RVIZ in ONE file, drawn on the SAME scales
%  STEP 1  a window opens: select the 3 CSV files of the REAL run  (commanded, actual_joint_states, *_robot_8ms)
%          -> all REAL plots + report in <run>_REAL_RESULTS/
%          -> the Draw-circle plots 2, 3, 4 (3-D view, radial error, plane drift) get their UNITS (mm or um),
%             axis RANGE and TICK spacing from the REAL errors, so the real error is shown clearly
%  STEP 2  a second window opens: select the 3 CSV files of the RVIZ run
%          -> all RVIZ plots + report in <run>_RVIZ_RESULTS/, drawn with EXACTLY the same units / ranges / ticks
%             as the REAL run (if an RVIZ value falls outside, the range grows by whole ticks and [SCALE] is printed)
%  Per run (unchanged from CIRCLE_MOVEMENT_REAL.m / CIRCLE_MOVEMENT_RVIZ.m):
%    PLANNED = commanded.csv (t_cmd_s, J1..J6_cmd_deg, phase_code), ACTUAL = actual_joint_states.csv (t_s, J1..J6_actual_deg)
%    NAME    = <run>_robot_8ms.csv (not read, only names the results folder)
%    pose = fk_zu5(q) at the tool tip (R = Rz*Ry*Rx); gripper speed v = Jv(q)*qdot
%    CUTOFF: commanded phase_code 0-2; actual stops at the FIRST (REAL) / SECOND (RVIZ) 3-decimal match of the
%            final phase-2 joints (cutReal / cutRviz below)
%    CIRCLE: approach centre -> radius point not counted; plane XY / YZ / XZ detected automatically
%  Figures per run (PNG + .fig): 1 Position 2 Orientation 3 Gripper speed 4 Joint angles 5 Joint speeds
%    6 Joint rotation 7 Singularity 8 Joint range and sweep 9 Tracking error 10 Draw circle
%  Each report (REAL and RVIZ) ends its text part with a SPEED TABLE (one row per speed run already processed): speed |
%    actual fitted radius | radius error max/min | tilt | max drift | gripper speed | closure | centre shift | max change rx, ry, rz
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
% Leave the names EMPTY ('') -> a file window opens for each run (REAL first, then RVIZ; Ctrl-click the 3 files).
% Or type them: a name relative to this .m file's folder, or a full path.
realCmd = '';  realAct = '';  realRef = '';    % REAL: commanded.csv, actual_joint_states.csv, *_robot_8ms.csv
rvizCmd = '';  rvizAct = '';  rvizRef = '';    % RVIZ: the same 3 files of the RViz run
cutReal = 'first';    % REAL actual data stops at the FIRST 3-decimal match of the final phase-2 joints
cutRviz = 'second';   % RVIZ actual data stops at the SECOND distinct match episode (circle return)

P.tFrom_s   = 0;        % plots start here [s]
P.tTo_s     = Inf;      % plots end here [s]; Inf = end of the data
P.gapThr_s  = 0.1;      % a time jump larger than this in the actual log is filled by holding the last value
P.dtFill_s  = 0.008;    % sample time of the filled values [s]
P.winS      = 0.08;     % [s] window for ACTUAL joint speeds (local straight-line fit; time stamps jitter)
P.sigma_warn = 0.05;  P.sigma_fail = 0.01;   % thresholds on sigma_min(J)
P.angThr     = 8;                            % deg, wrist and elbow flags
P.rshThr     = 30;                           % mm, shoulder flag
% ---- circle settings ----
P.rTolP_mm    = 0.01;   % PLANNED circle starts at the first point with radius >= R - rTolP_mm
P.rTolA_mm    = 0.2;    % ACTUAL  circle starts at the first point with radius >= R - rTolA_mm
P.closeTol_mm = 0.5;    % circle counts as closed / reached if the end is within this distance of the start point
P.sweepTol_deg = 1;     % circle counts as complete if the swept angle >= 360 - sweepTol_deg
% ---- Draw-circle plot 1 (plane view) is the same fixed frame for both runs ----
P.planeHalf_mm = 125;   P.planeStep_mm = 50;     % plane view + 3-D in-plane axes: centre +- 125 mm, ticks 50 mm
P.angStep_deg  = 45;                             % plots 3 + 4: angle axis -5..365 deg, ticks every 45 deg
P.nTicks       = 8;                              % plots 2-4: about this many tick intervals across the REAL data

here = fileparts(mfilename('fullpath'));  if isempty(here), here = pwd; end

%% ============================ 2) STEP 1: REAL ======================
[f1, f2, f3] = pick_csvs(here, realCmd, realAct, realRef, 'STEP 1 of 2: select the 3 REAL CSV files (commanded, actual_joint_states, robot_8ms)');
SC = circle_run('REAL', f1, f2, f3, cutReal, P, here, []);      % SC = units / ranges / ticks taken from the REAL errors

%% ============================ 3) STEP 2: RVIZ ======================
[f1, f2, f3] = pick_csvs(here, rvizCmd, rvizAct, rvizRef, 'STEP 2 of 2: select the 3 RVIZ CSV files (commanded, actual_joint_states, robot_8ms)');
circle_run('RVIZ', f1, f2, f3, cutRviz, P, here, SC);           % same scales as REAL
fprintf('\nDONE: REAL and RVIZ Draw-circle plots use the same units, ranges and ticks.\n');

%% ================= functions =================
function SC = circle_run(kind, cmdFile, actFile, refFile, cutMode, P, here, SCin)   % one run: report + 10 figures
    tFrom_s = P.tFrom_s;  tTo_s = P.tTo_s;  gapThr_s = P.gapThr_s;  dtFill_s = P.dtFill_s;  winS = P.winS;
    sigma_warn = P.sigma_warn;  sigma_fail = P.sigma_fail;  angThr = P.angThr;  rshThr = P.rshThr;
    rTolP_mm = P.rTolP_mm;  rTolA_mm = P.rTolA_mm;  closeTol_mm = P.closeTol_mm;  sweepTol_deg = P.sweepTol_deg;
    planeLabels = {'X','Y','Z'};
    figsBefore = findobj(groot, 'Type','figure');

    [~, cmdN] = fileparts(cmdFile);  cmdName = [cmdN '.csv'];
    [~, actN] = fileparts(actFile);  actName = [actN '.csv'];
    [~, refN] = fileparts(refFile);
    prefix  = regexprep(refN, '_(robot|model)_8ms.*$', '');           % exp1_v50_a100_XY_robot_8ms -> exp1_v50_a100_XY
    expTag  = [kind ' ' strrep(prefix, '_', ' ')];                    % written in the title of every plot
    outDir  = fullfile(here, [prefix '_' kind '_RESULTS']);           % ONE results folder per run
    if ~exist(outDir, 'dir'), mkdir(outDir); end
    if exist(fullfile(outDir, 'report.txt'), 'file'), delete(fullfile(outDir, 'report.txt')); end
    diary off;  diary(fullfile(outDir, 'report.txt'));
    fprintf('\n#################### %s RUN ####################\n', kind);

    % ---- read, phase-code cutoff (phases 0-2 only) ----
    C = readtable(cmdFile);  A = readtable(actFile);
    if ~ismember('phase_code', C.Properties.VariableNames), error('%s: commanded.csv must contain a phase_code column.', kind); end
    C = C(C.phase_code <= 2, :);
    if isempty(C), error('%s: no commanded samples found for phase_code <= 2.', kind); end
    cmdCols = arrayfun(@(j) sprintf('J%d_cmd_deg',j), 1:6, 'UniformOutput', false);
    actCols = arrayfun(@(j) sprintf('J%d_actual_deg',j), 1:6, 'UniformOutput', false);
    phase2Target = zeros(1,6);
    for j = 1:6, cmdValues = C.(cmdCols{j});  phase2Target(j) = cmdValues(end); end
    phase2Target3 = round(phase2Target, 3);
    % ---- actual cutoff: FIRST match (REAL) or SECOND distinct match episode (RVIZ) of the final phase-2 joints ----
    matchPhase2End = all(round(A{:,actCols}, 3) == phase2Target3, 2);
    matchStarts = find(diff([false; matchPhase2End; false]) == 1);
    if isempty(matchStarts)
        error('%s: actual joint states never match the final phase-2 commanded joint angles to 3 decimal places.', kind);
    end
    if strcmpi(cutMode, 'second')
        if numel(matchStarts) < 2
            error(['%s: only one distinct actual-joint match episode was found at t = %.6f s; the second (return) match ', ...
                   'was not found, so the circle endpoint cannot be confirmed.'], kind, A.t_s(matchStarts(1)));
        end
        idxPhase2End = matchStarts(2);
    else
        idxPhase2End = matchStarts(1);
    end
    A = A(1:idxPhase2End, :);
    fprintf('RUN NAME (from %s): %s  ->  results folder %s\n', refN, prefix, outDir);
    fprintf('PHASE CUTOFF: commanded data limited to phase_code <= 2. Final phase-2 command time: %.6f s\n', C.t_cmd_s(end));
    fprintf('Final phase-2 target [J1..J6] at 3 decimals: %s\n', sprintf('%.3f ', phase2Target3));
    fprintf('Actual data stopped at the %s 3-decimal match: t = %.6f s (row %d); match episodes in the full log: %d.\n', ...
        upper(cutMode), A.t_s(end), idxPhase2End, numel(matchStarts));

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

    % ---- AUTOMATIC CIRCLE-PLANE DETECTION FROM PLANNED PHASE-2 FK ----
    % Phase 2 contains centre -> radius approach + the complete circle.
    % The two largest Cartesian spans are the in-plane axes; the smallest
    % span is the nominal plane-normal (constant) axis.
    phase2Mask = (C.phase_code == 2)';
    if nnz(phase2Mask) < 5
        error('Not enough phase_code == 2 samples to detect the circle plane.');
    end
    phase2Span = max(PP(:,phase2Mask),[],2) - min(PP(:,phase2Mask),[],2);
    [spanSorted, spanOrder] = sort(phase2Span, 'descend');
    if spanSorted(2) < 2
        error('Cannot detect a circle plane: fewer than two Cartesian axes move sufficiently in phase 2.');
    end
    if spanSorted(3) > max(1.0, 0.10*spanSorted(2))
        error(['Ambiguous circle plane: the smallest phase-2 Cartesian span (%.3f mm) ', ...
               'is too large relative to the second-largest span (%.3f mm).'], ...
               spanSorted(3), spanSorted(2));
    end
    normalIdx = spanOrder(3);
    planeIdx = sort(spanOrder(1:2));
    switch normalIdx
        case 3, circlePlane = 'XY'; planeName = 'X-Y'; constName = 'Z';
        case 1, circlePlane = 'YZ'; planeName = 'Y-Z'; constName = 'X';
        case 2, circlePlane = 'XZ'; planeName = 'X-Z'; constName = 'Y';
    end
    fprintf('AUTOMATIC PLANE DETECTION: %s | in-plane spans %.3f, %.3f mm | %s span %.3f mm\n', ...
        circlePlane, phase2Span(planeIdx(1)), phase2Span(planeIdx(2)), ...
        constName, phase2Span(normalIdx));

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

    mv = (max(PP,[],2) - min(PP,[],2)) > 1;            % axes that move by more than 1 mm (two selected-plane axes for a circle)
    tEnd = max(tA(end), tP(end));  if isfinite(tTo_s), tEnd = tTo_s; end
    xl = [tFrom_s tEnd];

    %% ============ 3b) CIRCLE ANALYSIS ==================================
    % The centre is the planned tool position at the start of the motion.
    % The centre-to-radius-point approach is excluded from circle evaluation.
    % All calculations use the selected plane coordinates.
    cen0 = PP(:,1);
    i1 = planeIdx(1); i2 = planeIdx(2);
    rP = hypot(PP(i1,:)-cen0(i1), PP(i2,:)-cen0(i2));
    rA = hypot(PA(i1,:)-cen0(i1), PA(i2,:)-cen0(i2));
    Rpl = max(rP);
    icP = find(rP >= Rpl-rTolP_mm, 1, 'first');
    icA = find(rA >= Rpl-rTolA_mm, 1, 'first');
    if isempty(icP)
        error('Planned path never reached the selected-plane circle radius.');
    end
    if isempty(icA)
        error('Actual path never reached the %s circle radius R = %.3f mm (max radius %.3f mm).', ...
            planeName, Rpl, max(rA));
    end
    XP = PP(:,icP:end); XA = PA(:,icA:end);
    tPc = tP(icP:end); tAc = tA(icA:end);
    SP = circ_fit(XP, normalIdx); SA = circ_fit(XA, normalIdx);
    % Angle around the planned centre, measured in the selected coordinate order.
    % This gives a consistent positive direction for XY, YZ, and XZ.
    angPc = rad2deg(unwrap(atan2(XP(i2,:)-cen0(i2), XP(i1,:)-cen0(i1))));
    angAc = rad2deg(unwrap(atan2(XA(i2,:)-cen0(i2), XA(i1,:)-cen0(i1))));
    swP = angPc(end)-angPc(1);
    swA = angAc(end)-angAc(1);
    radErrA = rA(icA:end)-Rpl; radErrP = rP(icP:end)-Rpl;
    dPlanA = ((XA-SP.c0)'*SP.n)';
    dPlanP = ((XP-SP.c0)'*SP.n)';
    offStart = norm(XA(:,1)-XP(:,1));
    offEnd = norm(XA(:,end)-XP(:,end));
    closeP = norm(XP(:,end)-XP(:,1));
    closeA = norm(XA(:,end)-XA(:,1));
    closeA2 = norm(XA(:,end)-XP(:,1));
    tiltRel = acosd(min(1,abs(SA.n'*SP.n)));
    isClosed = closeA <= closeTol_mm && closeA2 <= closeTol_mm;
    isFull = abs(swA) >= 360-sweepTol_deg;
    isReached = isClosed && isFull;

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
    fprintf('peak gripper speed: planned %.2f mm/s | actual %.2f mm/s\n', max(VeeP), max(VeeA));

    fprintf('\n================ %s PLANE CIRCLE REPORT (radius point -> radius point) ================\n', upper(circlePlane));
    fprintf('Selected plane: %s | in-plane coordinates: %s and %s | constant axis: %s\n', planeName, planeLabels{i1}, planeLabels{i2}, constName);
    fprintf('Centre -> radius point approach is EXCLUDED. Only the circle itself is evaluated.\n');
    fprintf('centre (planned motion start)  : [%.3f %.3f %.3f] mm\n', cen0);
    fprintf('planned radius R               : %.3f mm\n', Rpl);
    fprintf('circle start time              : planned %.3f s | actual %.3f s  (first point with radius >= R - %.2f / %.2f mm)\n', tPc(1), tAc(1), rTolP_mm, rTolA_mm);
    fprintf('circle end time (phase-2 end)  : planned %.3f s | actual %.3f s\n', tPc(end), tAc(end));
    fprintf('circle duration                : planned %.3f s | actual %.3f s\n', tPc(end)-tPc(1), tAc(end)-tAc(1));
    fprintf('start point (radius point)     : planned [%.3f %.3f %.3f] | actual [%.3f %.3f %.3f] mm | offset %.3f mm\n', XP(:,1), XA(:,1), offStart);
    fprintf('end point                      : planned [%.3f %.3f %.3f] | actual [%.3f %.3f %.3f] mm | offset %.3f mm\n', XP(:,end), XA(:,end), offEnd);
    fprintf('closure (end - start)          : planned %.3f mm | actual %.3f mm\n', closeP, closeA);
    fprintf('actual end vs PLANNED radius point (where circle began): %.3f mm\n', closeA2);
    fprintf('swept angle                    : planned %.3f deg | actual %.3f deg\n', swP, swA);
    fprintf('\n---- Circle shape (best-fit circle in its own plane) ----\n');
    fprintf('fitted radius                  : planned %.3f | actual %.3f mm | difference %+.3f mm\n', SP.R, SA.R, SA.R - SP.R);
    fprintf('fitted centre                  : planned [%.3f %.3f %.3f] | actual [%.3f %.3f %.3f] mm\n', SP.c3, SA.c3);
    fprintf('centre shift (actual - planned): dx %+.3f, dy %+.3f, dz %+.3f mm | |d| %.3f mm\n', SA.c3 - SP.c3, norm(SA.c3 - SP.c3));
    fprintf('radial error about planned centre: max %+.3f / min %+.3f mm | rms %.3f mm (actual)\n', max(radErrA), min(radErrA), sqrt(mean(radErrA.^2)));
    fprintf('rms deviation from own fitted circle: planned %.3f | actual %.3f mm\n', sqrt(mean(SP.rres.^2)), sqrt(mean(SA.rres.^2)));
    fprintf('\n---- Circle plane: drift / tilt ----\n');
    fprintf('plane normal                   : planned [%.5f %.5f %.5f] | actual [%.5f %.5f %.5f]\n', SP.n, SA.n);
    fprintf('normal angle to nominal %s axis: planned %.3f deg | actual %.3f deg\n', constName, SP.normalAngle, SA.normalAngle);
    fprintf('TILT of actual plane vs planned plane : %.3f deg  (= %.3f mm normal offset over %.1f mm diameter)\n', tiltRel, 2*Rpl*tand(tiltRel), 2*Rpl);
    fprintf('nominal plane normal axis      : %s (positive direction)\n', constName);
    fprintf('flatness (peak-to-peak distance from own fitted plane): planned %.3f | actual %.3f mm\n', max(SP.d)-min(SP.d), max(SA.d)-min(SA.d));
    fprintf('distance from PLANNED plane    : max %+.3f / min %+.3f mm | mean %+.3f mm (actual)\n', max(dPlanA), min(dPlanA), mean(dPlanA));
    fprintf('constant-axis %s variation    : planned %.4f | actual %.4f mm (peak-to-peak)\n', constName, ...
        max(XP(normalIdx,:))-min(XP(normalIdx,:)), max(XA(normalIdx,:))-min(XA(normalIdx,:)));
    fprintf('constant-axis %s start->end drift: planned %+.4f | actual %+.4f mm\n', constName, ...
        XP(normalIdx,end)-XP(normalIdx,1), XA(normalIdx,end)-XA(normalIdx,1));
    fprintf('coordinate ranges (actual)     : X %.3f, Y %.3f, Z %.3f mm\n', ...
        max(XA(1,:))-min(XA(1,:)), max(XA(2,:))-min(XA(2,:)), max(XA(3,:))-min(XA(3,:)));
    fprintf('\n---- VERDICT ----\n');
    fprintf('closed (end within %.2f mm of start and of planned radius point): %s\n', closeTol_mm, yesno(isClosed));
    fprintf('full circle (swept >= %.1f deg)                              : %s  (%.3f deg)\n', 360-sweepTol_deg, yesno(isFull), swA);
    if isReached
        fprintf('RESULT: CIRCLE REACHED - the tool returned to the radius point where the circle started.\n');
    else
        fprintf('RESULT: CIRCLE NOT REACHED / NOT CLOSED - end is %.3f mm from the start point (limit %.2f mm), swept %.3f deg.\n', closeA, closeTol_mm, swA);
    end
    fprintf('NOTE: the actual data is cut at the first 3-decimal match of the final phase-2 joints, so the end point equals the commanded end by construction.\n');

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

    %% ---- SPEED TABLE (one row per speed; the table of all speeds of this circle plane already processed, this kind only) ----
    % actual fitted radius = best-fit circle of the ACTUAL circle (SA.R) | radius error max/min = about the planned centre, radErrA
    % tilt = actual plane vs planned plane | drift = max |distance of the actual circle from the PLANNED plane|
    % gripper speed = max actual gripper speed of the run | closure = |end - start| of the actual circle
    % centre shift = |fitted centre actual - planned| | rx ry rz = roll pitch yaw (R = Rz*Ry*Rx), max change from the start
    tk = regexp(prefix, 'exp(\d+)_v([\d.]+)_a([\d.]+)', 'tokens', 'once', 'ignorecase');   % speed from the run name
    if numel(tk) == 3
        expId = str2double(tk{1});  spdCmd = str2double(tk{2});  accCmd = str2double(tk{3});
    else
        expId = NaN;  spdCmd = max(VeeP);  accCmd = NaN;                   % name not in exp<N>_v<V>_a<A> form
    end
    dRPYmax  = max(abs(RA - RA(:,1)), [], 2);                              % [deg] max change of rx ry rz
    rowNow   = [expId, spdCmd, accCmd, SA.R, max(radErrA), min(radErrA), tiltRel, max(abs(dPlanA)), max(VeeA), ...
                closeA, norm(SA.c3 - SP.c3), dRPYmax(1), dRPYmax(2), dRPYmax(3)];
    rowNames = {'exp_id','speed_mms','accel_mms2','fitted_radius_mm','radius_err_max_mm','radius_err_min_mm','tilt_deg','max_drift_mm', ...
                'max_gripper_speed_mms','closure_mm','centre_shift_mm','max_change_rx_deg','max_change_ry_deg','max_change_rz_deg'};
    writetable(array2table(rowNow, 'VariableNames', rowNames), fullfile(outDir, 'speed_row.csv'));   % this run's row

    % rows of the other speeds of this plane and kind already processed (their results folders next to this file)
    rowsAll = rowNow;
    dd = dir(fullfile(here, ['*_' circlePlane '_' kind '_RESULTS']));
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

    colT = {'speed [mm/s] (accel)', 'actual fitted radius [mm]', 'radius error max [mm]', 'radius error min [mm]', 'tilt [deg]', ...
            'max drift [mm]', 'gripper speed max [mm/s]', 'closure end-start [mm]', 'centre shift (norm) [mm]', ...
            'max change rx [deg]', 'max change ry [deg]', 'max change rz [deg]'};
    wc = cellfun(@numel, colT);
    fprintf('\n================ SPEED TABLE (%s): %s circle, R = %.3f mm (actual = logged joint states) ================\n', kind, circlePlane, Rpl);
    fprintf('|');  for c = 1:numel(colT), fprintf(' %*s |', wc(c), colT{c}); end;  fprintf('\n');
    fprintf('|');  for c = 1:numel(colT), fprintf('%s|', repmat('-', 1, wc(c)+2)); end;  fprintf('\n');
    for i = 1:size(rowsAll,1)
        rr = rowsAll(i,:);
        cells = {sprintf('%g (a%g)', rr(2), rr(3)), sprintf('%.4f', rr(4)), sprintf('%+.4g', rr(5)), sprintf('%+.4g', rr(6)), ...
                 sprintf('%.4g', rr(7)), sprintf('%.4g', rr(8)), sprintf('%.3f', rr(9)), sprintf('%.4g', rr(10)), ...
                 sprintf('%.4g', rr(11)), sprintf('%.4g', rr(12)), sprintf('%.4g', rr(13)), sprintf('%.4g', rr(14))};
        fprintf('|');  for c = 1:numel(colT), fprintf(' %*s |', wc(c), cells{c}); end;
        if isequaln(rr(1:3), rowNow(1:3)), fprintf('   <- this run (%s)\n', prefix); else, fprintf('\n'); end
    end
    fprintf('%d speed(s) in the table. The other speeds of the %s circle (%s) appear here once their runs have been processed (rows are read from *_%s_%s_RESULTS/speed_row.csv).\n', ...
            size(rowsAll,1), circlePlane, kind, circlePlane, kind);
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
        if ~mv(i), setflat(ax, [PP(i,:) PA(i,:)], 1); end
        if i == 1, title('Absolute position'); legend({'planned','actual'}, 'Location','best'); end
        if i == 3, xlabel('time [s]'); end
        ax = subplot(3,2,2*i);  hold on;  grid on;
        dP = PP(i,:) - PP(i,1);  dA = PA(i,:) - PA(i,1);
        if mv(i)
            ylabel(sprintf('\\Delta%s from start [mm]', lab{i}));
            title(sprintf('Change from start | max |\\Delta%s|: planned %.3f mm, actual %.3f mm', lab{i}, max(abs(dP)), max(abs(dA))));
        else
            dP = dP*1e3;  dA = dA*1e3;  ylabel(sprintf('\\Delta%s [\\mum]', lab{i}));
            title(sprintf('max |\\Delta%s|: planned %.2f \\mum, actual %.2f \\mum', lab{i}, max(abs(dP)), max(abs(dA))));
        end
        plot(tP, dP, cP, 'LineWidth',1.8);  plot(tA, dA, [cA '--'], 'LineWidth',1.3);  xlim(xl);
        if ~mv(i), setflat(ax, [dP dA], 1); end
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


    % ---- Fig 10: DRAW CIRCLE (plots 2-4 scaled from the REAL errors; RVIZ uses the same) ----
    if isempty(SCin)                                       % REAL run: choose units / ranges / ticks from its own errors
        SC.cst = const_axis([XP(normalIdx,:) XA(normalIdx,:)] - cen0(normalIdx), P.nTicks);
        SC.rad = err_axis([radErrP radErrA], P.nTicks);
        SC.oop = err_axis([dPlanP dPlanA SA.d(:)'], P.nTicks);
        SC.from = expTag;
    else
        SC = SCin;                                         % RVIZ run: exactly the REAL scales
    end
    fprintf('\nDRAW-CIRCLE SCALES (taken from %s):\n', SC.from);
    fprintf('  plot 2  3-D view, constant axis %s : planned centre +- %g mm, ticks %g mm\n', constName, SC.cst.half, SC.cst.step);
    fprintf('  plot 3  radial error             : [%g %g] %s, ticks %g %s\n', SC.rad.lim, SC.rad.txt, SC.rad.step, SC.rad.txt);
    fprintf('  plot 4  distance from plane      : [%g %g] %s, ticks %g %s\n', SC.oop.lim, SC.oop.txt, SC.oop.step, SC.oop.txt);
    fC = figure('Name',['10 Draw circle ' upper(circlePlane)],'NumberTitle','off','Color','w','Position',[60+35*10 40 1250 800]);
    % (1) Selected-plane view
    c1 = subplot(2,2,1,'Parent',fC); hold(c1,'on'); grid(c1,'on');
    plot(c1, PP(i1,1:icP), PP(i2,1:icP), ':','Color',[0.55 0.55 1],'LineWidth',1.3);
    plot(c1, PA(i1,1:icA), PA(i2,1:icA), ':','Color',[1 0.55 0.55],'LineWidth',1.3);
    plot(c1, XP(i1,:), XP(i2,:), cP,'LineWidth',2);
    plot(c1, XA(i1,:), XA(i2,:), [cA '--'],'LineWidth',1.4);
    plot(c1, cen0(i1), cen0(i2), 'k+','MarkerSize',10,'LineWidth',1.5);
    plot(c1, XA(i1,1), XA(i2,1), 'go','MarkerFaceColor','g','MarkerSize',7);
    plot(c1, XA(i1,end), XA(i2,end), 'ms','MarkerFaceColor','m','MarkerSize',7);
    axis(c1,'equal'); xlabel(c1,[planeLabels{i1} ' [mm]']); ylabel(c1,[planeLabels{i2} ' [mm]']);
    same_scale(c1, 'X', cen0(i1)+[-1 1]*P.planeHalf_mm, P.planeStep_mm, [PP(i1,:) PA(i1,:)], 'plane view');
    same_scale(c1, 'Y', cen0(i2)+[-1 1]*P.planeHalf_mm, P.planeStep_mm, [PP(i2,:) PA(i2,:)], 'plane view');
    title(c1,sprintf('%s plane view | swept planned %.3f, actual %.3f deg | closure %.3f mm', planeName, swP, swA, closeA));
    legend(c1,{'planned approach (not counted)','actual approach (not counted)','planned circle','actual circle','centre','actual start','actual end'},'Location','best','FontSize',7);
    % (2) 3-D view
    c2 = subplot(2,2,2,'Parent',fC); hold(c2,'on'); grid(c2,'on');
    plot3(c2, XP(1,:),XP(2,:),XP(3,:),cP,'LineWidth',2);
    plot3(c2, XA(1,:),XA(2,:),XA(3,:),[cA '--'],'LineWidth',1.4);
    plot3(c2, XA(1,1),XA(2,1),XA(3,1),'go','MarkerFaceColor','g');
    plot3(c2, XA(1,end),XA(2,end),XA(3,end),'ms','MarkerFaceColor','m');
    view(c2,3); xlabel(c2,'X [mm]'); ylabel(c2,'Y [mm]'); zlabel(c2,'Z [mm]');
    for ii = [i1 i2]
        same_scale(c2, planeLabels{ii}, cen0(ii)+[-1 1]*P.planeHalf_mm, P.planeStep_mm, [XP(ii,:) XA(ii,:)], '3-D view');
    end
    same_scale(c2, constName, cen0(normalIdx)+[-1 1]*SC.cst.half, SC.cst.step, [XP(normalIdx,:) XA(normalIdx,:)], '3-D view constant axis');
    title(c2,sprintf('3-D view | plane tilt vs planned %.3f deg | %s drift %+.4f mm',tiltRel,constName,XA(normalIdx,end)-XA(normalIdx,1)));
    legend(c2,{'planned','actual','start','end'},'Location','best','FontSize',7);
    % (3) Radial error vs angle
    c3 = subplot(2,2,3,'Parent',fC); hold(c3,'on'); grid(c3,'on');
    f = SC.rad.fac;
    plot(c3,angPc,f*radErrP,cP,'LineWidth',1.8);
    plot(c3,angAc,f*radErrA,[cA '--'],'LineWidth',1.3);
    xlabel(c3,'angle about planned centre [deg]'); ylabel(c3,['radius - R [' SC.rad.lab ']']);
    title(c3,sprintf('Radial error (R = %.3f mm) | actual max %+.4g / min %+.4g %s',Rpl,f*max(radErrA),f*min(radErrA),SC.rad.lab));
    legend(c3,{'planned','actual'},'Location','best');
    same_scale(c3, 'X', [-5 365], P.angStep_deg, [], 'radial error angle');
    same_scale(c3, 'Y', SC.rad.lim, SC.rad.step, f*[radErrP radErrA], 'radial error');
    % (4) Out-of-plane distance vs angle
    c4 = subplot(2,2,4,'Parent',fC); hold(c4,'on'); grid(c4,'on');
    f = SC.oop.fac;
    plot(c4,angPc,f*dPlanP,cP,'LineWidth',1.8);
    plot(c4,angAc,f*dPlanA,[cA '--'],'LineWidth',1.3);
    plot(c4,angAc,f*SA.d(:)', 'k:','LineWidth',1.3);
    xlabel(c4,'angle about planned centre [deg]'); ylabel(c4,['distance from plane [' SC.oop.lab ']']);
    title(c4,sprintf('Plane drift | tilt %.3f deg | flatness actual %.4g %s',tiltRel,f*(max(SA.d)-min(SA.d)),SC.oop.lab));
    legend(c4,{'planned (from planned plane)','actual (from planned plane)','actual (from own fitted plane)'},'Location','best','FontSize',7);
    same_scale(c4, 'X', [-5 365], P.angStep_deg, [], 'plane drift angle');
    same_scale(c4, 'Y', SC.oop.lim, SC.oop.step, f*[dPlanP dPlanA SA.d(:)'], 'distance from plane');

    % ---- this run's windows only: tag the titles, name the windows, save PNG + .fig ----
    figs = setdiff(findobj(groot, 'Type','figure'), figsBefore);
    for fh = figs(:)', set(fh, 'Name', [kind ' ' get(fh,'Name')]); end
    tag_titles(expTag, figs);
    drawnow;
    save_figures(outDir, figs);
    fprintf('\nReport saved: %s\n', fullfile(outDir, 'report.txt'));
    diary off;
end

function A = err_axis(d, nT)                         % error data [mm] -> unit (mm or um), range and tick step that show it clearly
    d = d(isfinite(d));  if isempty(d), d = 0; end
    lo = min([d(:); 0]);  hi = max([d(:); 0]);       % 0 always on the axis
    if max(abs([lo hi])) >= 1, A.fac = 1;   A.lab = 'mm';    A.txt = 'mm';
    else,                      A.fac = 1e3; A.lab = '\mum';  A.txt = 'um'; end
    lo = lo*A.fac;  hi = hi*A.fac;
    span = max(hi - lo, 1);                          % never finer than 1 um (or 1 mm when in mm)
    if A.fac == 1, span = max(hi - lo, 0.1); end
    pad = 0.08*span;
    A.step = nice_step((span + 2*pad)/nT);
    A.lim  = [A.step*floor((lo - pad)/A.step), A.step*ceil((hi + pad)/A.step)];
end

function A = const_axis(dev, nT)                     % constant-axis deviation [mm] -> centre +- half, tick step (mm)
    a = max(abs(dev(isfinite(dev))));  if isempty(a) || a < 0.001, a = 0.001; end
    A.step = nice_step(2.4*a/nT);
    A.half = A.step*ceil(1.2*a/A.step);
end

function s = nice_step(x)                            % 1, 2, 2.5, 5 x 10^k, the first that is >= x
    p = 10^floor(log10(x));  m = [1 2 2.5 5 10];
    s = p*m(find(m >= x/p - 1e-9, 1));
end

function same_scale(ax, axn, lim, step, data, what)  % range + tick spacing; grows by whole ticks if the data leaves it
    data = data(isfinite(data));
    if ~isempty(data)
        lo = min(data);  hi = max(data);  lim0 = lim;
        if lo < lim(1), lim(1) = lim(1) - step*ceil((lim(1) - lo)/step); end
        if hi > lim(2), lim(2) = lim(2) + step*ceil((hi - lim(2))/step); end
        if ~isequal(lim, lim0)
            fprintf('[SCALE] %s: data %.4g ... %.4g is outside the range [%g %g] -> using [%g %g].\n', what, lo, hi, lim0, lim);
        end
    end
    set(ax, [axn 'Lim'], lim, [axn 'Tick'], step*ceil(lim(1)/step - 1e-9) : step : lim(2) + 1e-9, [axn 'TickLabelMode'], 'auto');   % ticks on round values
end

function [cf, af, rf] = pick_csvs(here, cName, aName, rName, prompt)   % planned, actual, and the file that only gives the run name
    if ~isempty(cName) && ~isempty(aName) && ~isempty(rName)
        cf = full_path(here, cName);  af = full_path(here, aName);  rf = full_path(here, rName);
        for c = {cf, af, rf}
            if exist(c{1}, 'file') ~= 2, error('File not found: %s', c{1}); end
        end
        return;
    end
    fprintf('\n%s\n', prompt);
    [fn, pn] = uigetfile(fullfile(here, '*.csv'), prompt, 'MultiSelect', 'on');
    if isequal(fn, 0), error('No CSV files selected (%s).', prompt); end
    if ischar(fn), fn = {fn}; end
    cf = '';  af = '';  rf = '';
    for i = 1:numel(fn)
        low = lower(fn{i});
        if contains(low, 'command'),      cf = fullfile(pn, fn{i});
        elseif contains(low, 'actual'),   af = fullfile(pn, fn{i});
        else,                             rf = fullfile(pn, fn{i});   % e.g. exp1_v50_a100_XY_robot_8ms.csv
        end
    end
    if isempty(cf) || isempty(af) || isempty(rf)
        error('Select exactly 3 files: *command*.csv, *actual*.csv and the robot_8ms file (used only for the folder name).');
    end
end

function p = full_path(here, name)                   % name relative to this .m file's folder, or already a full path
    if isfile(name), p = name; else, p = fullfile(here, name); end
end

function tag_titles(tag, figs)                       % prefix the run tag to the top title(s) of the given windows
    tag = strrep(tag, '_', '\_');
    for f = figs(:)'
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

function save_figures(outDir, figs)                  % the given windows -> PNG (picture) + .fig (open again in MATLAB)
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

function s = yesno(b), if b, s = 'YES'; else, s = 'NO'; end, end

function S = circ_fit(X, normalIdx)              % best-fit plane + circle of 3xN points [mm]
    c0 = mean(X,2);
    [~,~,V] = svd((X-c0)','econ');
    n = V(:,3);
    % Orient normal toward the positive nominal axis perpendicular to the selected plane.
    if n(normalIdx) < 0, n = -n; end
    % Choose the Cartesian reference axis least parallel to the normal.
    basis = eye(3); [~,idx] = min(abs(n)); ref = basis(:,idx);
    u = ref-dot(ref,n)*n; u = u/norm(u);
    v = cross(n,u);
    x = (X-c0)'*u; y = (X-c0)'*v; d = (X-c0)'*n;
    coeff = [x y ones(size(x))] \ (x.^2+y.^2);
    xc = coeff(1)/2; yc = coeff(2)/2; R = sqrt(max(0,coeff(3)+xc^2+yc^2));
    S.c0 = c0; S.n = n; S.d = d; S.R = R;
    S.c3 = c0+xc*u+yc*v;
    S.rres = hypot(x-xc,y-yc)-R;
    S.ang = rad2deg(unwrap(atan2(y-yc,x-xc)));
    S.ang = S.ang(:)'; S.d = S.d(:)'; S.rres = S.rres(:)';
    S.normalAngle = acosd(min(1,abs(n(normalIdx))));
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
