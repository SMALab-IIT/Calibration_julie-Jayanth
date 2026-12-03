% Give the JOINT ANGLES -> get the TCP (tool tip) POSITION + ORIENTATION.
%
% 12-row X-first (modified) DH table copied from the URDF
% (src/jaka_description/urdf/arm.xacro). Joint zeros match the JAKA controller.
%
% Orientation is reported as roll-pitch-yaw (degrees) with
%   R = Rz(yaw) * Ry(pitch) * Rx(roll)
% and also as a full rotation matrix.
% The flange pose is also printed; the TCP is the flange pose shifted by the tcp offset.
clc; close all;
%% ---------------- Robot Parameters (X-first convention) ----------------
% rows = [alpha_{i-1}, a_{i-1} (mm), theta_offset, d_i (mm), joint#]  (0 = fixed)
% A = Rx(alpha) * Tx(a) * Rz(theta) * Tz(d)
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
      -1.5708,   0,        0,      0,       6 ];   % row 12 Joint 6 (rotation only)
%% ---------------- Joint Limits ----------------
limits_deg = [ ...
    -360   360;
     -85   265;
    -175   175;
     -85   265;
    -360   360;
    -150   150 ];     % deg, J6 +-150 = URDF joint_6
%% ---------------- Tool Center Point ----------------
tcp = [-10.687 1.676 153.578];   % URDF tool_tip in the flange frame [x y z] mm (gripper CLOSED)
%% ================================================================
%                      >>> USER INPUT <<<
% ================================================================
q_deg = [0 0 0 0 0 0];     % [J1 J2 J3 J4 J5 J6] in degrees
showTCP = true;            % true  -> title/marker show the TCP (flange + tcp offset)
                           % false -> title/marker show the flange (last frame)
axisLen = 60;              % length of every frame axis in the plot (mm)
showAxisNames = true;      % true -> write x_i, y_i, z_i at the tip of every frame axis
% ================================================================
%% ---------------- Check joint limits ----------------
q_deg = q_deg(:);
for j = 1:6
    if q_deg(j) < limits_deg(j,1) || q_deg(j) > limits_deg(j,2)
        fprintf('WARNING: J%d = %.2f deg is outside limits [%d, %d].\n', ...
                j, q_deg(j), limits_deg(j,1), limits_deg(j,2));
    end
end
%% ---------------- Forward kinematics ----------------
q = deg2rad(q_deg);
[pts, Tfl, Tf] = fkine_points(DH, q);      % Tf{1..13} = frames F0..F12, Tfl = flange pose
Ttcp = Tfl * [eye(3), tcp(:); 0 0 0 1];    % TCP pose (same orientation as flange)
pf   = Tfl(1:3,4);                          % flange position
p    = Ttcp(1:3,4);                         % TCP position
R    = Ttcp(1:3,1:3);
rpy  = rad2deg(R2rpy(R));
T    = Ttcp;
%% ---------------- Display ----------------
fprintf('\n============================================\n');
fprintf('FORWARD KINEMATICS (TCP), %d-row DH\n', size(DH,1));
fprintf('============================================\n');
fprintf('Joint angles (deg):\n');
fprintf('  J1=%8.3f  J2=%8.3f  J3=%8.3f  J4=%8.3f  J5=%8.3f  J6=%8.3f\n', q_deg);
fprintf('\nFlange position (mm):\n');
fprintf('  X = %.3f\n  Y = %.3f\n  Z = %.3f\n', pf);
fprintf('\nTCP position (mm):\n');
fprintf('  X = %.3f\n  Y = %.3f\n  Z = %.3f\n', p);
fprintf('\nTCP orientation (deg, RPY):\n');
fprintf('  Rx (roll)  = %.3f\n  Ry (pitch) = %.3f\n  Rz (yaw)   = %.3f\n', rpy);
fprintf('\nRotation matrix:\n');
disp(R);
fprintf('Homogeneous transform T (TCP):\n');
disp(T);
assignin('base', 'T_end',    T);      % TCP pose in the workspace
assignin('base', 'T_flange', Tfl);    % flange pose in the workspace
%% ---------------- Plot (black background, frames F0..F12) ----------------
fig = figure('Name','JAKA ZU5 - Forward Kinematics','Color','k');
ax = axes('Parent',fig); hold(ax,'on'); grid(ax,'on'); box(ax,'on');
set(ax, 'Color','k', 'XColor','w', 'YColor','w', 'ZColor','w', ...
        'GridColor','w', 'GridAlpha',0.35, 'FontSize',10);

% Robot skeleton (through all frame origins)
plot3(ax, pts(1,:), pts(2,:), pts(3,:), '-', 'Color',[0.75 0.75 0.75], 'LineWidth',2.5);
% Flange -> TCP link
if showTCP
    plot3(ax, [pf(1) p(1)], [pf(2) p(2)], [pf(3) p(3)], '-', 'Color',[0.75 0.75 0.75], 'LineWidth',2.5);
end

nF = numel(Tf);                                  % 13 frames: O, A..L = frames 0..12
frameNames = 'OABCDEFGHIJKL';                    % same letters as the hand-drawn frame assignment
axCol = {'r','g','b'};
axNames = 'xyz';
for k = 1:nF
    Tk = Tf{k};
    o  = Tk(1:3,4);
    Rk = Tk(1:3,1:3);
    quiver3(ax, o(1),o(2),o(3), axisLen*Rk(1,1),axisLen*Rk(2,1),axisLen*Rk(3,1), 0, 'Color','r','LineWidth',2,'MaxHeadSize',0.6);
    quiver3(ax, o(1),o(2),o(3), axisLen*Rk(1,2),axisLen*Rk(2,2),axisLen*Rk(3,2), 0, 'Color','g','LineWidth',2,'MaxHeadSize',0.6);
    quiver3(ax, o(1),o(2),o(3), axisLen*Rk(1,3),axisLen*Rk(2,3),axisLen*Rk(3,3), 0, 'Color','b','LineWidth',2,'MaxHeadSize',0.6);
    % frame label: letter (index) [position]
    if k <= numel(frameNames), nm = frameNames(k); else, nm = sprintf('F%d', k-1); end
    if k == 1
        lbl = sprintf('%s (0, base) [%.0f, %.0f, %.0f]', nm, o);
    elseif k == nF
        lbl = sprintf('%s (%d, flange) [%.0f, %.0f, %.0f]', nm, k-1, o);
    else
        lbl = sprintf('%s (%d) [%.0f, %.0f, %.0f]', nm, k-1, o);
    end
    text(ax, o(1), o(2), o(3)+axisLen*0.35, lbl, 'Color','w', 'FontSize',8, ...
         'FontWeight','bold', 'Interpreter','none');
    % axis names x_i, y_i, z_i at the axis tips
    if showAxisNames
        for c = 1:3
            tip = o + 1.12*axisLen*Rk(:,c);
            text(ax, tip(1), tip(2), tip(3), sprintf('%s_{%d}', axNames(c), k-1), ...
                 'Color',axCol{c}, 'FontSize',7, 'Interpreter','tex');
        end
    end
end

% End-effector marker (yellow)
if showTCP
    pe = p; Re = R;
    quiver3(ax, pe(1),pe(2),pe(3), axisLen*Re(1,1),axisLen*Re(2,1),axisLen*Re(3,1), 0, 'Color','r','LineWidth',2,'MaxHeadSize',0.6);
    quiver3(ax, pe(1),pe(2),pe(3), axisLen*Re(1,2),axisLen*Re(2,2),axisLen*Re(3,2), 0, 'Color','g','LineWidth',2,'MaxHeadSize',0.6);
    quiver3(ax, pe(1),pe(2),pe(3), axisLen*Re(1,3),axisLen*Re(2,3),axisLen*Re(3,3), 0, 'Color','b','LineWidth',2,'MaxHeadSize',0.6);
    text(ax, pe(1), pe(2), pe(3)-axisLen*0.5, sprintf('TCP [%.0f, %.0f, %.0f]', pe), ...
         'Color','y', 'FontSize',8, 'FontWeight','bold');
else
    pe = pf;
end
plot3(ax, pe(1),pe(2),pe(3), 'o', 'MarkerSize',8, 'MarkerFaceColor','y', 'MarkerEdgeColor','k');

% Legend (dummy handles so colors are right)
hX = plot3(ax, nan,nan,nan, '-', 'Color','r', 'LineWidth',2);
hY = plot3(ax, nan,nan,nan, '-', 'Color','g', 'LineWidth',2);
hZ = plot3(ax, nan,nan,nan, '-', 'Color','b', 'LineWidth',2);
lg = legend(ax, [hX hY hZ], {'X axis','Y axis','Z axis'}, 'Location','northeast');
set(lg, 'TextColor','w', 'Color','k', 'EdgeColor',[0.8 0.8 0.8]);

xlabel(ax,'X (mm)','Color','w'); ylabel(ax,'Y (mm)','Color','w'); zlabel(ax,'Z (mm)','Color','w');
title(ax, sprintf('End-effector: [%.1f, %.1f, %.1f] mm', pe), 'Color','w');
axis(ax,'equal'); view(ax, 45, 30);
%% ================================================================
%                  ROTATION MATRIX -> RPY (radians)
% ================================================================
function rpy = R2rpy(R)
% Inverse of R = Rz(yaw)*Ry(pitch)*Rx(roll)
sy = sqrt(R(1,1)^2 + R(2,1)^2);
if sy > 1e-9
    roll  = atan2(R(3,2), R(3,3));
    pitch = atan2(-R(3,1), sy);
    yaw   = atan2(R(2,1), R(1,1));
else                                   % gimbal lock (pitch = +-90 deg)
    roll  = atan2(-R(2,3), R(2,2));
    pitch = atan2(-R(3,1), sy);
    yaw   = 0;
end
rpy = [roll pitch yaw];
end
%% ================================================================
%                     FORWARD KINEMATICS FUNCTION
% ================================================================
function [pts, T, Tf] = fkine_points(DH, q)
% pts : 3 x (nDH+1) frame origins (F0..F12)
% T   : final (flange) transform
% Tf  : cell array of all frame transforms F0..F12
nDH = size(DH,1);
pts = zeros(3,nDH+1);
Tf  = cell(1,nDH+1);
T   = eye(4);
Tf{1} = T;
for i = 1:nDH
    alpha = DH(i,1);
    a     = DH(i,2);
    theta = DH(i,3);
    d     = DH(i,4);
    jIdx  = DH(i,5);
    if jIdx > 0
        theta = theta + q(jIdx);
    end
    ca = cos(alpha); sa = sin(alpha);
    ct = cos(theta); st = sin(theta);
    A = [ ...
        ct,       -st,       0,       a;
        ca*st,     ca*ct,   -sa,     -sa*d;
        sa*st,     sa*ct,    ca,      ca*d;
        0,          0,        0,       1 ];
    T = T * A;
    pts(:,i+1) = T(1:3,4);
    Tf{i+1} = T;
end
end
