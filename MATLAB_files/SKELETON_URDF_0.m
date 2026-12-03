% JAKA ZU5 forward kinematics, X-first (modified) DH, step by step.
% 12-row table copied from the URDF (src/jaka_description/urdf/arm.xacro).
%
% Each DH row:   A = Rx(alpha) * Tx(a) * Rz(theta) * Tz(d)
%                theta = theta_offset + q(jointIdx)      (jointIdx = 0 -> fixed row)
% Chain:         T_flange = A1*A2*...*A12
%                T_tool   = T_flange * T_tool_offset     (no rotation)
%
% Orientation is reported as roll-pitch-yaw (deg) with R = Rz(yaw)*Ry(pitch)*Rx(roll).
clc; clear; close all;

%% ================================================================
%                      >>> USER INPUT <<<
% ================================================================
q_deg = [0 0 0 0 0 0];   % [J1 J2 J3 J4 J5 J6] in degrees

% Optional: real controller pose to compare with (leave [] to skip)
% Must come from the SAME controller reading as q_deg.
real_pos = [-263.034 443.503 799.764];      % [x y z] mm
real_rpy = [-166.283 83.279 -69.381];       % [roll pitch yaw] deg
% ================================================================

%% ---------------- Robot Parameters (X-first convention) ----------------
% rows = [alpha_{i-1}, a_{i-1} (mm), theta_offset, d_i (mm), joint#]  (0 = fixed)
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
nRows = size(DH,1);

tcp = [-10.687; 1.676; 153.578];  % URDF tool_tip in the flange frame (gripper CLOSED), mm

%% ---------------- URDF joint limits (deg) ----------------
limits_deg = [ -359.8  359.8;
                -84.8  264.7;
               -174.8  174.8;
                -84.8  264.7;
               -359.8  359.8;
               -150    150 ];

q_deg = q_deg(:);
for j = 1:6
    if q_deg(j) < limits_deg(j,1) || q_deg(j) > limits_deg(j,2)
        fprintf('WARNING: J%d = %.2f deg is outside the URDF limits [%.1f, %.1f].\n', ...
                j, q_deg(j), limits_deg(j,1), limits_deg(j,2));
    end
end
q = deg2rad(q_deg);

%% ---------------- Forward kinematics, step by step ----------------
Ti    = zeros(4,4,nRows);         % individual DH matrices
cum   = zeros(4,4,nRows);         % cumulative A1*...*Ai
theta = zeros(nRows,1);           % total rotation used in each row (rad)
T = eye(4);
for i = 1:nRows
    alpha_i = DH(i,1);  a_i = DH(i,2);  off_i = DH(i,3);  d_i = DH(i,4);  jx = DH(i,5);
    if jx > 0
        theta(i) = off_i + q(jx);
    else
        theta(i) = off_i;
    end
    Ti(:,:,i) = Rx4(alpha_i) * Tx4(a_i) * Rz4(theta(i)) * Tz4(d_i);
    T = T * Ti(:,:,i);
    cum(:,:,i) = T;
end
Tflange = T;
Ttool   = Tflange * [eye(3), tcp; 0 0 0 1];

pf  = Tflange(1:3,4);
p   = Ttool(1:3,4);
R   = Ttool(1:3,1:3);
rpy = rad2deg(R2rpy(R));

%% ---------------- Display ----------------
fprintf('\n============================================\n');
fprintf('JAKA ZU5 FORWARD KINEMATICS (X-first DH, %d rows)\n', nRows);
fprintf('============================================\n');
fprintf('Joint angles (deg):\n');
fprintf('  J1=%8.3f  J2=%8.3f  J3=%8.3f  J4=%8.3f  J5=%8.3f  J6=%8.3f\n', q_deg);

for i = 1:nRows
    if DH(i,5) > 0
        lbl = sprintf('J%d', DH(i,5));
    else
        lbl = 'fixed';
    end
    fprintf('\n--- A%d [%s]  (alpha=%.4f rad, a=%.5f, theta=%.3f deg, d=%.3f) ---\n', ...
            i, lbl, DH(i,1), DH(i,2), rad2deg(theta(i)), DH(i,4));
    fprintf('  %10.6f %10.6f %10.6f %12.4f\n', Ti(:,:,i)');
    fprintf('  cumulative A1..A%d position: [%.4f  %.4f  %.4f] mm\n', i, cum(1:3,4,i));
end

fprintf('\nFlange position (mm):\n  X = %.4f\n  Y = %.4f\n  Z = %.4f\n', pf);
fprintf('\nTCP (end effector) position (mm):\n  X = %.4f\n  Y = %.4f\n  Z = %.4f\n', p);
fprintf('\nTCP orientation (deg, RPY):\n  Rx (roll)  = %.4f\n  Ry (pitch) = %.4f\n  Rz (yaw)   = %.4f\n', rpy);
fprintf('\nFinal transform T_base->tool:\n');
fprintf('  %10.6f %10.6f %10.6f %12.4f\n', Ttool');

%% ---------------- Compare with the real controller pose (optional) ----------------
if ~isempty(real_pos)
    e = real_pos(:) - p;          % real minus FK
    fprintf('\nReal - FK position error (mm): dx=%.3f dy=%.3f dz=%.3f  | norm = %.3f mm\n', e, norm(e));
end
if ~isempty(real_rpy)
    Rr = rpy2R(deg2rad(real_rpy));
    ang = rad2deg(acos(max(-1, min(1, (trace(R'*Rr) - 1)/2))));
    fprintf('Rotation error (geodesic): %.4f deg\n', ang);
end

assignin('base', 'T_tool',   Ttool);
assignin('base', 'T_flange', Tflange);

%% ---------------- Plot ----------------
pts = [0 0 0];
for i = 1:nRows
    pts = [pts; cum(1:3,4,i)'];  %#ok<AGROW>
end
pts = [pts; p'];
figure('Name','JAKA ZU5 - FK (X-first DH)');
ax = axes; hold(ax,'on'); grid(ax,'on'); box(ax,'on');
plot3(ax, pts(:,1), pts(:,2), pts(:,3), 'r-o', 'LineWidth', 2.5, 'MarkerFaceColor', 'r');
plot3(ax, 0, 0, 0, 's', 'MarkerSize', 10, 'MarkerFaceColor', [0 0.5 0]);
L = 120;
quiver3(ax, p(1),p(2),p(3), L*R(1,1),L*R(2,1),L*R(3,1), 0, 'Color','r','LineWidth',2,'MaxHeadSize',0.5);
quiver3(ax, p(1),p(2),p(3), L*R(1,2),L*R(2,2),L*R(3,2), 0, 'Color','g','LineWidth',2,'MaxHeadSize',0.5);
quiver3(ax, p(1),p(2),p(3), L*R(1,3),L*R(2,3),L*R(3,3), 0, 'Color','b','LineWidth',2,'MaxHeadSize',0.5);
plot3(ax, p(1),p(2),p(3), 'o', 'MarkerSize', 8, 'MarkerFaceColor', 'y', 'MarkerEdgeColor', 'k');
xlabel('X (mm)'); ylabel('Y (mm)'); zlabel('Z (mm)');
title(sprintf('TCP: [%.2f, %.2f, %.2f] mm', p));
axis equal; view(45,30);

%% ================================================================
%                         LOCAL FUNCTIONS
% ================================================================
function T = Rx4(a)
c = cos(a); s = sin(a);
T = [1 0 0 0; 0 c -s 0; 0 s c 0; 0 0 0 1];
end

function T = Rz4(a)
c = cos(a); s = sin(a);
T = [c -s 0 0; s c 0 0; 0 0 1 0; 0 0 0 1];
end

function T = Tx4(x)
T = eye(4); T(1,4) = x;
end

function T = Tz4(z)
T = eye(4); T(3,4) = z;
end

function rpy = R2rpy(R)
% Inverse of R = Rz(yaw)*Ry(pitch)*Rx(roll)
sy = sqrt(R(1,1)^2 + R(2,1)^2);
if sy > 1e-9
    roll  = atan2(R(3,2), R(3,3));
    pitch = atan2(-R(3,1), sy);
    yaw   = atan2(R(2,1), R(1,1));
else                                % gimbal lock (pitch = +-90 deg)
    roll  = atan2(-R(2,3), R(2,2));
    pitch = atan2(-R(3,1), sy);
    yaw   = 0;
end
rpy = [roll pitch yaw];
end

function R = rpy2R(r)
% R = Rz(yaw)*Ry(pitch)*Rx(roll), r = [roll pitch yaw] in rad
cr = cos(r(1)); sr = sin(r(1));
cp = cos(r(2)); sp = sin(r(2));
cy = cos(r(3)); sy = sin(r(3));
R = [cy -sy 0; sy cy 0; 0 0 1] * [cp 0 sp; 0 1 0; -sp 0 cp] * [1 0 0; 0 cr -sr; 0 sr cr];
end
