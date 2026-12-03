%% JAKA ZU5 - gripper follows a CIRCLE in a chosen plane (XY, XZ or YZ)
%  Animation + tool speed, joint speeds, joint rotation, singularity, XYZ, orientation
%  Every plot is in its OWN figure window.
%  Singularity is split into SHOULDER, ELBOW and WRIST (+ overall Jacobian check).
%  J1 is drawn thick and J6 dashed on top, so identical curves stay visible.
%  The first animation pass is recorded to a video (saved automatically) while it plays live.
%  No toolboxes needed (base MATLAB; R2018b+ because of yline and local functions at the end).
clear; clc; close all;

% --- force WHITE background + dark text/axes/grid in every figure (also when MATLAB is in dark theme)
try, theme(groot,'light'); catch, end                     % R2025a+ only, ignored on older versions
set(groot, 'defaultFigureColor','w', 'defaultAxesColor','w', ...
    'defaultAxesXColor','k', 'defaultAxesYColor','k', 'defaultAxesZColor','k', ...
    'defaultAxesGridColor','k', 'defaultAxesMinorGridColor','k', ...
    'defaultTextColor','k', 'defaultLegendColor','w', 'defaultLegendTextColor','k', ...
    'defaultLegendEdgeColor',[0.5 0.5 0.5]);

%% ======================= 1. SETTINGS ==========================================
% --- Robot model: ZU5, modified DH, T_i = Rx(alpha) Tx(a) Rz(theta) Tz(d), copied from the URDF
%     (src/jaka_description/urdf/arm.xacro). Joint zeros match the JAKA controller.
%     rows = [alpha  a  theta_off  d  joint#]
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
qlim = [-360 360; -85 265; -175 175; -85 265; -360 360; -150 150];   % deg, J6 +-150 = URDF joint_6
tcp  = [-10.687 1.676 153.578];   % URDF tool_tip in the flange frame [x y z] mm (gripper CLOSED)

% --- Circle definition
refMode   = 'cartesian'; % 'cartesian': give centre + tool-down orientation below
                           % 'joints'   : centre AND orientation taken from FK(q_ref_deg)
C_mm      = [-263.034 443.503 799.764];   % circle centre [x y z] mm
R0        = [0.0412 -0.9922 -0.1178; -0.1095 -0.1217 0.9865; -0.9931 -0.0277 -0.1137];   % tool orientation (cartesian mode): tool Z points down
q_ref_deg = [-241.525 32.674 73.671 66.636 68.484 90.985];            % e.g. [0 90 -90 0 90 0] copied from the controller (joints mode)
circlePlane = 'XZ';        % plane of the circle: 'XY' (Z const) | 'XZ' (Y const) | 'YZ' (X const)
R_mm      = 100;           % circle radius
dirCCW    = +1;            % +1 / -1 = direction of rotation about the plane normal e1 x e2 (XY: +Z, XZ: -Y, YZ: +X)
phi0_deg  = 0;             % start angle on the circle (0 = +first axis side of centre)
nLaps     = 1;
orientMode = 'fixed';      % 'fixed'   : orientation constant
                           % 'tangent' : tool orientation turns with the circle (about the plane normal)

% --- Motion profile along the arc
profile = 'trap';          % 'trap' (vmax/amax) or 'quintic' (fixed time Tq)
vmax = 50;  amax = 100;    % mm/s , mm/s^2   (trap; tangential: omega = vmax/R, alpha = amax/R)
Tq   = 10;                 % s               (quintic)
dt   = 0.02;               % s sample time

% --- Singularity thresholds
sminThr = 0.03;            % min singular value of J (m, rad units)
angThr  = 8;               % deg, wrist (J4||J6) and elbow (arm stretched/folded)
rshThr  = 30;              % mm, wrist centre close to joint-1 axis (shoulder singularity)

% --- Playback
animSpeed = 1;             % 1 = real time
loopAnim  = true;          % true -> animation + plot cursors repeat until you close the 3D window
saveVideo = true;          % true -> the FIRST pass is recorded to videoFile while you watch it live,
videoFile = 'jaka_circle.mp4';   %         and the video is saved automatically when that pass ends
saveCSV   = true;          % true -> xz_circle_data.csv

%% ======================= 2. PATH & PROFILE ====================================
Lpath = 2*pi*R_mm*nLaps;
[T, sfun] = make_profile(Lpath, profile, vmax, amax, Tq);
t   = 0:dt:T;   if t(end) < T, t(end+1) = T; end
N   = numel(t);
s   = sfun(t);
phi = deg2rad(phi0_deg) + dirCCW*2*pi*nLaps*s;            % angle on circle

if strcmpi(refMode,'joints')
    Tref = fk(DH, deg2rad(q_ref_deg(:)));
    C_mm = (Tref(1:3,4) + Tref(1:3,1:3)*tcp(:))';
    R0   = Tref(1:3,1:3);
end
C = C_mm(:);
switch upper(circlePlane)                                  % in-plane axes e1, e2 of the circle
    case 'XY', e1 = [1;0;0]; e2 = [0;1;0];
    case 'XZ', e1 = [1;0;0]; e2 = [0;0;1];
    case 'YZ', e1 = [0;1;0]; e2 = [0;0;1];
    otherwise, error('circlePlane must be ''XY'', ''XZ'' or ''YZ''.');
end
nrm  = cross(e1,e2);                                       % plane normal
cax  = find(abs(nrm) > 0.5);                               % index of the CONSTANT coordinate (1=X, 2=Y, 3=Z)
xyzn = 'xyz';  axn = xyzn(cax);                            % its name
pt = C + R_mm*(e1*cos(phi) + e2*sin(phi));                 % TCP path (coordinate 'axn' = C(cax) always)
Rt = zeros(3,3,N);
for k = 1:N
    if strcmpi(orientMode,'tangent'), Rt(:,:,k) = rotn(nrm, phi(k)-deg2rad(phi0_deg))*R0;
    else,                             Rt(:,:,k) = R0; end
end

%% ======================= 3. INVERSE KINEMATICS ALONG THE PATH =================
Tfl = @(k) [Rt(:,:,k), pt(:,k) - Rt(:,:,k)*tcp(:); 0 0 0 1];   % flange target
if strcmpi(refMode,'joints')
    q0 = deg2rad(q_ref_deg(:));
else
    [q0, found] = ik_multistart(DH, Tfl(1), qlim, 80);
    if ~found, error('Start point not reachable - change centre / radius / orientation.'); end
end
q = zeros(6,N);  okIK = false(1,N);  perr = zeros(1,N);  rerr = zeros(1,N);
qprev = q0;
for k = 1:N
    [q(:,k), okIK(k), perr(k), rerr(k)] = ik_dls(DH, Tfl(k), qprev);
    qprev = q(:,k);
end
if ~all(okIK), warning('IK did not converge on %d of %d samples (near/outside workspace).', sum(~okIK), N); end
qdeg = rad2deg(q);
inLim = all(qdeg >= qlim(:,1)-1e-6 & qdeg <= qlim(:,2)+1e-6, 1);
if ~all(inLim), warning('Joint limits violated on %d samples.', sum(~inLim)); end

%% ======================= 4. FORWARD PASS: pose, Jacobian, singularity =========
Pall = zeros(3,size(DH,1)+1,N);  tcpPos = zeros(3,N);  rpy = zeros(3,N);
smin = zeros(1,N); wman = zeros(1,N); cnd = zeros(1,N);
angW = zeros(1,N); angE = zeros(1,N); rsh = zeros(1,N);
for k = 1:N
    [Tk, P, Z, Pd] = fk(DH, q(:,k));
    Pall(:,:,k) = Pd;
    tcpPos(:,k) = Tk(1:3,4) + Tk(1:3,1:3)*tcp(:);
    Rk = Tk(1:3,1:3);
    rpy(:,k) = [atan2(Rk(3,2),Rk(3,3)); atan2(-Rk(3,1), hypot(Rk(3,2),Rk(3,3))); atan2(Rk(2,1),Rk(1,1))];
    [smin(k), wman(k), cnd(k), angW(k), angE(k), rsh(k)] = singmetrics(P, Z);
end
rpy = rad2deg(unwrap(rpy,[],2));
for i = 1:3, rpy(i,:) = rpy(i,:) - 360*floor((mean(rpy(i,:))+180)/360); end   % keep continuous, centred

v   = tgrad(tcpPos, t);                 % mm/s
spd = vecnorm(v,2,1);
qd  = tgrad(qdeg, t);                   % deg/s
qrel = qdeg - qdeg(:,1);                % rotation relative to the start (deg)
sweep = cumsum([zeros(6,1), abs(diff(qdeg,1,2))], 2);   % total angle travelled (deg)

% --- singularity flags, one per type
sShoulder = rsh  < rshThr;              % wrist centre close to joint-1 axis
sElbow    = angE < angThr;              % arm stretched / folded
sWrist    = angW < angThr;              % J4 axis parallel to J6 axis (J5 ~ 0)
sSigma    = smin < sminThr;             % overall Jacobian check
isSing    = sShoulder | sElbow | sWrist | sSigma;

%% ======================= 5. REPORT ============================================
fprintf('\n=== JAKA ZU5 circle: R = %.0f mm, centre = [%.0f %.0f %.0f] mm, T = %.2f s ===\n', R_mm, C_mm, T);
fprintf('Circle plane %s (%s const) | %s deviation of TCP: %.2e mm | max pos err IK: %.2e mm | max rot err IK: %.2e rad\n', ...
        upper(circlePlane), upper(axn), upper(axn), max(abs(tcpPos(cax,:)-C(cax))), max(perr), max(rerr));
fprintf('Tool speed: peak %.1f mm/s, mean %.1f mm/s\n', max(spd), mean(spd));
fprintf('\n%-4s %9s %9s %9s %9s %11s %10s  %s\n','J','start','min','max','range','totalSweep','peak deg/s','rotating?');
for i = 1:6
    rg = max(qdeg(i,:)) - min(qdeg(i,:));
    fprintf('J%-3d %9.2f %9.2f %9.2f %9.2f %11.2f %10.2f  %s\n', i, qdeg(i,1), min(qdeg(i,:)), ...
        max(qdeg(i,:)), rg, sweep(i,end), max(abs(qd(i,:))), ternary(rg>0.5,'YES','no'));
end
[sm, ism] = min(smin);
fprintf('\nSingularity (min value, flagged samples):\n');
fprintf('  Shoulder: min wrist-centre distance to J1 axis = %6.1f mm  | flagged %d of %d\n', min(rsh),  sum(sShoulder), N);
fprintf('  Elbow   : min elbow angle                      = %6.1f deg | flagged %d of %d\n', min(angE), sum(sElbow),    N);
fprintf('  Wrist   : min wrist angle (J4||J6)             = %6.1f deg | flagged %d of %d\n', min(angW), sum(sWrist),    N);
fprintf('  Jacobian: min sigma_min = %.4f at t = %.2f s                | flagged %d of %d\n', sm, t(ism), sum(sSigma), N);
fprintf('Samples flagged near-singular (any): %d of %d (%.1f %%)\n', sum(isSing), N, 100*mean(isSing));

if saveCSV
    tbl = table(t', tcpPos(1,:)', tcpPos(2,:)', tcpPos(3,:)', rpy(1,:)', rpy(2,:)', rpy(3,:)', spd', ...
        qdeg(1,:)', qdeg(2,:)', qdeg(3,:)', qdeg(4,:)', qdeg(5,:)', qdeg(6,:)', ...
        qd(1,:)', qd(2,:)', qd(3,:)', qd(4,:)', qd(5,:)', qd(6,:)', smin', wman', cnd', ...
        rsh', angE', angW', ...
        'VariableNames', {'t','x','y','z','roll','pitch','yaw','speed','q1','q2','q3','q4','q5','q6', ...
        'dq1','dq2','dq3','dq4','dq5','dq6','sigma_min','manip','cond', ...
        'shoulder_dist','elbow_ang','wrist_ang'});
    writetable(tbl, 'xz_circle_data.csv');
end

%% ======================= 6. FIGURES (one window per plot) =====================
cols = lines(6);  names = {'J1','J2','J3','J4','J5','J6'};

% --- Figure 1: 3D animation
fig = newfig('JAKA ZU5 - 3D animation', [0.01 0.08 0.45 0.84]);
ax3 = axes('Parent',fig);  hold(ax3,'on'); grid(ax3,'on'); axis(ax3,'equal'); view(ax3,[135 25]);
xlabel(ax3,'X (mm)'); ylabel(ax3,'Y (mm)'); zlabel(ax3,'Z (mm)');
xlim(ax3,[-500 900]); ylim(ax3,[-600 600]); zlim(ax3,[-100 1000]);
th = linspace(0,2*pi,200);
cd1 = C + 1.5*R_mm*(e1*cos(th) + e2*sin(th));  cc = C + R_mm*(e1*cos(th) + e2*sin(th));
fill3(ax3, cd1(1,:), cd1(2,:), cd1(3,:), [0.7 0.85 1], 'FaceAlpha',0.25,'EdgeColor','none');
plot3(ax3, cc(1,:), cc(2,:), cc(3,:), 'k--','LineWidth',1);
plot3(ax3, C(1),C(2),C(3),'k+','MarkerSize',10);
plot3(ax3, 0,0,0,'ks','MarkerFaceColor','k');
hRob   = plot3(ax3, Pall(1,:,1),Pall(2,:,1),Pall(3,:,1),'-o','Color',[0.1 0.3 0.7],'LineWidth',4,'MarkerFaceColor','w','MarkerSize',6);
hTrail = plot3(ax3, tcpPos(1,1),tcpPos(2,1),tcpPos(3,1),'r-','LineWidth',2);
hGrip  = plot3(ax3, nan,nan,nan,'-','Color',[0.1 0.1 0.1],'LineWidth',3);
hAx = gobjects(3,1); axc = {'r','g','b'};
for i = 1:3, hAx(i) = plot3(ax3,nan,nan,nan,axc{i},'LineWidth',2); end

% --- Figure 2: TCP position
[~,a1] = newplot_fig('TCP position XYZ', 1);
plot(a1,t,tcpPos(1,:),'r',t,tcpPos(2,:),'g',t,tcpPos(3,:),'b','LineWidth',1.3);
ylabel(a1,'mm'); xlabel(a1,'t (s)'); title(a1,'TCP position X (r) Y (g) Z (b)'); xlim(a1,[0 T]);
legend(a1,{'X','Y','Z'},'Location','best'); h1 = add_cursor(a1);

% --- Figure 3: orientation
[~,a2] = newplot_fig('TCP orientation', 2);
plot(a2,t,rpy(1,:),'r',t,rpy(2,:),'g',t,rpy(3,:),'b','LineWidth',1.3);
ylabel(a2,'deg'); xlabel(a2,'t (s)'); title(a2,'Orientation roll (r) pitch (g) yaw (b)'); xlim(a2,[0 T]);
legend(a2,{'roll','pitch','yaw'},'Location','best');
if strcmpi(orientMode,'fixed'), setflat(a2, rpy(:), 2); end
h2 = add_cursor(a2);

% --- Figure 4: gripper speed
[~,a3] = newplot_fig('Gripper speed', 3);
plot(a3,t,spd,'k','LineWidth',1.5); plot(a3,t,v(1,:),'r:',t,v(2,:),'g:',t,v(3,:),'b:','LineWidth',1.2);
ylabel(a3,'mm/s'); xlabel(a3,'t (s)'); title(a3,'Gripper speed |v| (black), vx vy vz'); xlim(a3,[0 T]);
legend(a3,{'|v|','vx','vy','vz'},'Location','best'); h3 = add_cursor(a3);

% --- Figure 5: joint angles   (J1 thick, J6 dashed on top)
[~,a4] = newplot_fig('Joint angles', 4);
plot_joints(a4, t, qdeg, cols, names);
ylabel(a4,'deg'); xlabel(a4,'t (s)'); title(a4,'Joint angles (J1 thick, J6 dashed)'); xlim(a4,[0 T]); h4 = add_cursor(a4);

% --- Figure 6: joint speeds
[~,a5] = newplot_fig('Joint speeds', 5);
plot_joints(a5, t, qd, cols, names);
ylabel(a5,'deg/s'); xlabel(a5,'t (s)'); title(a5,'Joint speeds (J1 thick, J6 dashed on top)'); xlim(a5,[0 T]); h5 = add_cursor(a5);

% --- Figure 7: joint rotation from start
[~,a6] = newplot_fig('Joint rotation from start', 6);
plot_joints(a6, t, qrel, cols, names);
ylabel(a6,'deg'); xlabel(a6,'t (s)'); title(a6,'Joint rotation from start (J1 thick, J6 dashed on top)'); xlim(a6,[0 T]); h6 = add_cursor(a6);

% --- Figure 8: singularity - shoulder, elbow, wrist (+ overall sigma_min), one subplot each
fS = newfig('Singularity: shoulder / elbow / wrist', [0.20 0.05 0.40 0.88]);
aS1 = subplot(4,1,1,'Parent',fS); hold(aS1,'on'); grid(aS1,'on');
plot(aS1,t,rsh,'b','LineWidth',1.5); yline(aS1,rshThr,'r--','limit');
ylabel(aS1,'mm'); title(aS1,'SHOULDER: wrist-centre distance from J1 axis (singular when -> 0)'); xlim(aS1,[0 T]);

aS2 = subplot(4,1,2,'Parent',fS); hold(aS2,'on'); grid(aS2,'on');
plot(aS2,t,angE,'Color',[0.85 0.33 0.1],'LineWidth',1.5); yline(aS2,angThr,'r--','limit');
ylabel(aS2,'deg'); title(aS2,'ELBOW: angle between upper arm and forearm (singular when -> 0 or 180)'); xlim(aS2,[0 T]);

aS3 = subplot(4,1,3,'Parent',fS); hold(aS3,'on'); grid(aS3,'on');
plot(aS3,t,angW,'Color',[0.47 0.67 0.19],'LineWidth',1.5); yline(aS3,angThr,'r--','limit');
ylabel(aS3,'deg'); title(aS3,'WRIST: angle between J4 and J6 axes (singular when -> 0, i.e. J5 = 0)'); xlim(aS3,[0 T]);

aS4 = subplot(4,1,4,'Parent',fS); hold(aS4,'on'); grid(aS4,'on');
plot(aS4,t,smin,'k','LineWidth',1.5); yline(aS4,sminThr,'r--','limit');
ylabel(aS4,'\sigma_{min}(J)'); xlabel(aS4,'t (s)'); title(aS4,'Overall Jacobian minimum singular value'); xlim(aS4,[0 T]);

h7 = [add_cursor(aS1) add_cursor(aS2) add_cursor(aS3) add_cursor(aS4)];

% --- Figure 9: how much each joint rotates (bar chart, no time cursor)
[~,a8] = newplot_fig('Joint range and sweep', 8);
rangeJ = max(qdeg,[],2) - min(qdeg,[],2);
bar(a8, categorical(names,names), [rangeJ, sweep(:,end)]);
legend(a8,{'range (max-min)','total sweep'},'Location','best','FontSize',8);
ylabel(a8,'deg'); title(a8,'How much each joint rotates');

%% ======================= 7. ANIMATION (looping + video of first pass) =========
step = max(1, round(animSpeed/(30*dt)));
idx  = 1:step:N;  if idx(end) ~= N, idx(end+1) = N; end

% ---- video: recorded on the FIRST pass only, while the animation plays live ----
rec = saveVideo;
if rec
    try
        vw = VideoWriter(videoFile, 'MPEG-4');
    catch
        videoFile = [regexprep(videoFile,'\.\w+$',''), '.avi'];   % MPEG-4 not available -> AVI fallback
        vw = VideoWriter(videoFile, 'Motion JPEG AVI');
    end
    vw.FrameRate = max(1, round(animSpeed/(dt*step)));            % video plays at real speed
    open(vw);
    fprintf('\nRecording animation (first pass) ...\n');
end
while isvalid(fig)
    tic0 = tic;
    for k = idx
        if ~isvalid(fig), break; end                      % stop if 3D window was closed
        P  = Pall(:,:,k);  Tk = fk(DH,q(:,k));  Rk = Tk(1:3,1:3);  pk = tcpPos(:,k);
        set(hRob,'XData',P(1,:),'YData',P(2,:),'ZData',P(3,:));
        set(hTrail,'XData',tcpPos(1,1:k),'YData',tcpPos(2,1:k),'ZData',tcpPos(3,1:k));   % trail restarts every loop
        g = pk + Rk*[-20 -20 20 20; 0 0 0 0; 0 -40 -40 0];       % U-shaped gripper (tool Z out)
        set(hGrip,'XData',g(1,:),'YData',g(2,:),'ZData',g(3,:));
        for i = 1:3
            e = pk + 60*Rk(:,i);
            set(hAx(i),'XData',[pk(1) e(1)],'YData',[pk(2) e(2)],'ZData',[pk(3) e(3)]);
        end
        for hc = [h1 h2 h3 h4 h5 h6 h7]
            if isvalid(hc), set(hc,'XData',[t(k) t(k)]); end  % cursors in all plot windows follow (and restart with the loop)
        end
        flags = '';
        if sShoulder(k), flags = [flags ' SHOULDER']; end
        if sElbow(k),    flags = [flags ' ELBOW'];    end
        if sWrist(k),    flags = [flags ' WRIST'];    end
        if sSigma(k),    flags = [flags ' JACOBIAN']; end
        title(ax3, sprintf('t = %.2f s | |v| = %.1f mm/s | %s = %.2f mm | \\sigma_{min} = %.3f | %s', ...
            t(k), spd(k), axn, pk(cax), smin(k), ternary(isSing(k),['NEAR SINGULARITY:' flags],'OK')), ...
            'Color', ternary(isSing(k),[0.8 0 0],[0 0 0]));
        if rec, drawnow; else, drawnow limitrate; end     % full redraw while recording
        if rec, writeVideo(vw, getframe(fig)); end        % save this frame (first pass only)
        pause(max(0, t(k)/animSpeed - toc(tic0)));        % always real-time, so the animation keeps moving
    end
    if rec
        close(vw);  rec = false;                          % first pass finished -> video saved automatically
        fprintf('Video saved: %s\n', fullfile(pwd, videoFile));
    end
    if ~loopAnim, break; end
    if isvalid(fig), pause(0.5); end                      % short pause, then replay from t = 0
end
if rec                                                    % window closed before the first pass finished
    close(vw);
    fprintf('Video saved (partial): %s\n', fullfile(pwd, videoFile));
end

%% ======================= LOCAL FUNCTIONS ======================================
function f = newfig(name, pos)       % white figure with given name and normalized position
    f = figure('Color','w','Name',name,'NumberTitle','off','Units','normalized','Position',pos);
end
function [f, ax] = newplot_fig(name, n)   % n-th plot window, tiled on the right half of the screen (2 cols x 4 rows)
    col = mod(n-1,2);  row = floor((n-1)/2);
    pos = [0.47 + col*0.26,  0.74 - row*0.24,  0.25,  0.21];
    f  = newfig(name, pos);
    ax = axes('Parent',f);  hold(ax,'on');  grid(ax,'on');
end
function plot_joints(ax, t, Y, cols, names)   % J1 thick underneath, J6 dashed on top so identical curves both stay visible
    lw = [4 1.3 1.3 1.3 1.3 1.6];
    ls = {'-','-','-','-','-','--'};
    for i = 1:6
        plot(ax, t, Y(i,:), ls{i}, 'Color', cols(i,:), 'LineWidth', lw(i));
    end
    legend(ax, names, 'NumColumns',6, 'Location','north', 'FontSize',7);
end
function a = wrap180(a), a = mod(a + 180, 360) - 180; end %#ok<DEFNU>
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
function D = tgrad(F, t)              % d/dt of each row of F (non-uniform t allowed)
D = zeros(size(F));
for i = 1:size(F,1)
    D(i,:) = gradient(F(i,:), t);
end
end
function setflat(ax, y, minHalf)                    % readable y-axis for (nearly) constant signals
    c = (max(y) + min(y))/2;  h = max(minHalf, 0.6*(max(y) - min(y)));  ylim(ax, [c-h c+h]);
end
function h = add_cursor(ax)
    hold(ax,'on');  yl = ylim(ax);  ylim(ax, yl);  h = plot(ax, [0 0], yl, 'k:', 'LineWidth',1);
    set(get(get(h,'Annotation'),'LegendInformation'),'IconDisplayStyle','off');   % keep cursor out of legends
end
function out = ternary(c, a, b), if c, out = a; else, out = b; end, end

function R = rotn(n, a)              % rotation by angle a about unit axis n (Rodrigues)
    n = n(:)/norm(n);  K = [0 -n(3) n(2); n(3) 0 -n(1); -n(2) n(1) 0];
    R = eye(3) + sin(a)*K + (1-cos(a))*K^2;
end

function [T, P, Z, Pd] = fk(DH, q)   % modified DH: T_i = Rx(alpha) Tx(a) Rz(theta) Tz(d)
% P(:,j), Z(:,j) = point on / direction of joint-j axis (j = 1..6); P(:,7), Z(:,7) = tool end (TCP)
% Pd = all frame origins (base + one per DH row) for drawing
n = size(DH,1);  T = eye(4);  P = zeros(3,7);  Z = zeros(3,7);  Pd = zeros(3,n+1);
for i = 1:n
    al = DH(i,1); a = DH(i,2); off = DH(i,3); d = DH(i,4); j = DH(i,5);
    th = off;  if j > 0, th = th + q(j); end
    ct = cos(th); st = sin(th); ca = cos(al); sa = sin(al);
    T = T*[ct -st 0 a;  st*ca ct*ca -sa -sa*d;  st*sa ct*sa ca ca*d;  0 0 0 1];
    Pd(:,i+1) = T(1:3,4);
    if j > 0, P(:,j) = T(1:3,4);  Z(:,j) = T(1:3,3); end
end
P(:,7) = T(1:3,4);  Z(:,7) = T(1:3,3);
end

function J = jac(P, Z)               % geometric Jacobian (mm, rad), base frame
pe = P(:,7);  J = zeros(6,6);
for i = 1:6
    J(1:3,i) = cross(Z(:,i), pe - P(:,i));
    J(4:6,i) = Z(:,i);
end
end

function w = rotvec(R)
c = min(1, max(-1, (trace(R)-1)/2));  th = acos(c);
if th < 1e-9, w = [0;0;0];
else, w = th/(2*sin(th))*[R(3,2)-R(2,3); R(1,3)-R(3,1); R(2,1)-R(1,2)]; end
end

function [q, ok, perr, rerr] = ik_dls(DH, Td, q0)   % damped least squares, full 6-DOF pose
q = q0(:);  wr = 100;  lam = 2;  ok = false;  perr = inf;  rerr = inf;
for it = 1:300
    [T, P, Z] = fk(DH, q);
    ep = Td(1:3,4) - T(1:3,4);
    er = rotvec(Td(1:3,1:3)*T(1:3,1:3)');
    perr = norm(ep);  rerr = norm(er);
    if perr < 1e-4 && rerr < 1e-7, ok = true; return; end
    J = jac(P,Z);  J(4:6,:) = wr*J(4:6,:);
    dq = J' * ((J*J' + lam^2*eye(6)) \ [ep; wr*er]);
    n = norm(dq);  if n > 0.3, dq = dq*0.3/n; end
    q = q + dq;
end
ok = perr < 1e-3 && rerr < 1e-6;
end

function [qbest, found] = ik_multistart(DH, Td, qlim, nSeeds)
rng(0);  lo = max(qlim(:,1),-180);  hi = qlim(:,2);  hi(hi>=360) = 180;
best = -inf;  qbest = zeros(6,1);  found = false;
for sd = 1:nSeeds
    q0 = deg2rad(lo + rand(6,1).*(hi-lo));
    [qs, ok] = ik_dls(DH, Td, q0);
    if ~ok, continue; end
    qd = rad2deg(qs);
    if any(qd < qlim(:,1) | qd > qlim(:,2)), continue; end
    [~, P, Z] = fk(DH, qs);
    sc = singmetrics(P, Z);
    if sc > best, best = sc; qbest = qs; found = true; end
end
end

function [smin, wman, cnd, angW, angE, rsh] = singmetrics(P, Z)
J = jac(P, Z);  J(1:3,:) = J(1:3,:)/1000;          % m, rad
sv = svd(J);  smin = sv(end);  wman = prod(sv);  cnd = sv(1)/max(sv(end),eps);
angW = asind(min(1, norm(cross(Z(:,4), Z(:,6)))));  % joint-4 axis vs joint-6 axis (wrist, J5 = 0)
u = P(:,3) - P(:,2);  f = P(:,4) - P(:,3);          % upper arm, forearm (offsets along the joint axes removed)
u = u - (u'*Z(:,2))*Z(:,2);  f = f - (f'*Z(:,3))*Z(:,3);
angE = asind(min(1, norm(cross(u,f))/(norm(u)*norm(f))));   % elbow (J3 = 0 or 180)
rsh  = hypot(P(1,5), P(2,5));                       % wrist centre (axes 5,6 intersect) distance from joint-1 axis
end