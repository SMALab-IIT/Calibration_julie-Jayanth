function jaka_zu5_fk_validate
% Enter REAL robot joint angles + REAL end-effector pose (from controller).
% The script runs forward kinematics on the joint angles and compares the
% computed pose with the real pose (position error + orientation error).
%
% Orientation convention: R = Rz(yaw) * Ry(pitch) * Rx(roll)
% (same as JAKA controller Rx, Ry, Rz in degrees)

clc; close all;

%% ---------------- Robot Parameters (X-first convention) ----------------
% alpha | a | theta_offset | d | jointIdx (0 = fixed)
% A = Rx(alpha) * Tx(a) * Rz(theta) * Tz(d)
% alpha uses 1.5708 rad as written in the URDF; the fixed turns are exactly +-90 deg (pi/2).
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

% Tool tip (TCP) in the flange frame [mm]  (gripper CLOSED, from URDF tool_tip)
tcp = [-10.687; 1.676; 153.578];

%% ---------------- Joint Limits ----------------
limits_deg = [ ...
    -360   360;
     -85   265;
    -175   175;
     -85   265;
    -360   360;
    -150   150 ];   % J6 +-150 = URDF joint_6

%% ================================================================
%                      >>> USER INPUT (REAL ROBOT) <<<
% ================================================================
q_real_deg   = [-241.525 32.674 73.671 66.636 68.484 90.985];      % [J1..J6] real joint angles (deg)
p_real       = [-263.034 443.494 799.769];                          % real TCP position  [X Y Z]  (mm)
rpy_real_deg = [-166.283 83.280 -69.380];                           % real orientation [Rx Ry Rz] (deg)
% ================================================================

%% ---------------- Check joint limits ----------------
q_deg = q_real_deg(:);
for j = 1:6
    if q_deg(j) < limits_deg(j,1) || q_deg(j) > limits_deg(j,2)
        fprintf('WARNING: J%d = %.2f deg is outside limits [%d, %d].\n', ...
                j, q_deg(j), limits_deg(j,1), limits_deg(j,2));
    end
end

%% ---------------- Forward kinematics (computed) ----------------
q = deg2rad(q_deg);
[pts, T] = fkine_points(DH, q, tcp);

p_fk   = T(1:3,4);              % TCP position
R_fk   = T(1:3,1:3);            % TCP orientation (same as flange)
rpy_fk = rad2deg(R2rpy(R_fk));

%% ---------------- Real pose ----------------
p_real = p_real(:);
rpy_real = rpy_real_deg(:)';
R_real = rpy2R(deg2rad(rpy_real));

%% ---------------- POSITION ERROR ----------------
% e_p = p_real - p_fk ; |e_p| = sqrt(ex^2 + ey^2 + ez^2)
e_p    = p_real - p_fk;
e_pn   = norm(e_p);

%% ---------------- ORIENTATION ERROR (Real - FK) ----------------
% (a) per-angle RPY error, wrapped to [-180, 180]
e_rpy = wrap180(rpy_real - rpy_fk);

% (b) rotation-matrix (geodesic) error, independent of RPY singularities
%     R_err = R_fk' * R_real      (rotation that takes FK -> real, in FK tool frame)
%     angle = atan2(|vee(R_err - R_err')|/2 , (trace(R_err)-1)/2)
%     axis  = vee(R_err - R_err') / (2 sin(angle))
R_err  = R_fk' * R_real;
v      = [R_err(3,2)-R_err(2,3); R_err(1,3)-R_err(3,1); R_err(2,1)-R_err(1,2)] / 2;
ang    = atan2(norm(v), (trace(R_err)-1)/2);     % rad, in [0, pi]
if norm(v) > 1e-12
    axis_err_tool = v / norm(v);                 % axis in FK tool frame
else
    axis_err_tool = [0;0;0];
end
axis_err_base = R_fk * axis_err_tool;            % same axis in base frame
ang_deg = rad2deg(ang);

%% ---------------- Display ----------------
fprintf('\n============================================================\n');
fprintf('FK VALIDATION vs REAL ROBOT   (error = Real - FK)\n');
fprintf('============================================================\n');
fprintf('Joint angles (deg): ');
fprintf('%9.3f', q_deg); fprintf('\n');
fprintf('TCP in flange frame (mm): [%.3f %.3f %.3f]\n', tcp);

fprintf('\n--- POSITION (mm) ---\n');
fprintf('            Real        FK(computed)     Error (Real-FK)\n');
labels = {'X','Y','Z'};
for i = 1:3
    fprintf('  %s  %12.3f  %12.3f  %12.3f\n', labels{i}, p_real(i), p_fk(i), e_p(i));
end
fprintf('  Position error norm |e_p| = %.3f mm\n', e_pn);

fprintf('\n--- ORIENTATION (deg, RPY) ---\n');
fprintf('            Real        FK(computed)     Error (Real-FK)\n');
rl = {'Rx','Ry','Rz'};
for i = 1:3
    fprintf('  %s  %12.3f  %12.3f  %12.3f\n', rl{i}, rpy_real(i), rpy_fk(i), e_rpy(i));
end
fprintf('  Rotation error angle (geodesic) = %.4f deg\n', ang_deg);
fprintf('  Rotation error axis (FK tool frame) = [%.3f %.3f %.3f]\n', axis_err_tool);
fprintf('  Rotation error axis (base frame)    = [%.3f %.3f %.3f]\n', axis_err_base);

fprintf('\nFK rotation matrix:\n');   disp(R_fk);
fprintf('Real rotation matrix (from RPY):\n'); disp(R_real);
fprintf('Homogeneous transform T (FK, TCP):\n'); disp(T);

assignin('base','T_fk',T);
assignin('base','e_p',e_p);
assignin('base','e_rpy',e_rpy);

%% ---------------- Plot ----------------
figure('Name','JAKA ZU5 - FK vs Real');
ax = axes; hold(ax,'on'); grid(ax,'on'); box(ax,'on');
plot3(ax, pts(1,:), pts(2,:), pts(3,:), 'r-o','LineWidth',2.5,'MarkerFaceColor','r');
plot3(ax, 0,0,0,'s','MarkerSize',10,'MarkerFaceColor',[0 0.5 0]);

L = 120;
drawFrame(ax, p_fk,   R_fk,   L, '-');     % computed TCP (solid)
drawFrame(ax, p_real, R_real, L, '--');    % real TCP (dashed)
plot3(ax, p_fk(1),   p_fk(2),   p_fk(3),   'o','MarkerSize',8,'MarkerFaceColor','y','MarkerEdgeColor','k');
plot3(ax, p_real(1), p_real(2), p_real(3), 'o','MarkerSize',8,'MarkerFaceColor','c','MarkerEdgeColor','k');



xlabel('X (mm)'); ylabel('Y (mm)'); zlabel('Z (mm)');
title(sprintf('Pos err = %.2f mm | Rot err = %.3f deg  (solid=FK, dashed=Real)', e_pn, ang_deg));
axis equal; view(45,30);
end


%% ================================================================
function drawFrame(ax, p, R, L, ls)
cols = {'r','g','b'};
for k = 1:3
    plot3(ax, [p(1) p(1)+L*R(1,k)], [p(2) p(2)+L*R(2,k)], [p(3) p(3)+L*R(3,k)], ...
          'Color',cols{k},'LineStyle',ls,'LineWidth',2);
end
end

function a = wrap180(a)
a = mod(a + 180, 360) - 180;
end

%% ================================================================
%                  RPY (radians) -> ROTATION MATRIX
% ================================================================
function R = rpy2R(rpy)
r = rpy(1); p = rpy(2); y = rpy(3);
Rx = [1 0 0; 0 cos(r) -sin(r); 0 sin(r) cos(r)];
Ry = [cos(p) 0 sin(p); 0 1 0; -sin(p) 0 cos(p)];
Rz = [cos(y) -sin(y) 0; sin(y) cos(y) 0; 0 0 1];
R = Rz*Ry*Rx;
end

%% ================================================================
%                  ROTATION MATRIX -> RPY (radians)
% ================================================================
function rpy = R2rpy(R)
sy = sqrt(R(1,1)^2 + R(2,1)^2);
if sy > 1e-9
    roll  = atan2(R(3,2), R(3,3));
    pitch = atan2(-R(3,1), sy);
    yaw   = atan2(R(2,1), R(1,1));
else                                   % gimbal lock
    roll  = atan2(-R(2,3), R(2,2));
    pitch = atan2(-R(3,1), sy);
    yaw   = 0;
end
rpy = [roll pitch yaw];
end

%% ================================================================
%                     FORWARD KINEMATICS FUNCTION
%   T   : base -> TCP   (flange * Trans(tcp), no extra rotation)
%   pts : origins of every DH frame, last column = TCP
% ================================================================
function [pts, T] = fkine_points(DH, q, tcp)
nDH = size(DH,1);
pts = zeros(3,nDH+2);
T   = eye(4);
for i = 1:nDH
    alpha = DH(i,1); a = DH(i,2); theta = DH(i,3); d = DH(i,4); jIdx = DH(i,5);
    if jIdx > 0
        theta = theta + q(jIdx);
    end
    ca = cos(alpha); sa = sin(alpha);
    ct = cos(theta); st = sin(theta);
    A = [ ct,    -st,     0,    a;
          ca*st,  ca*ct, -sa,  -sa*d;
          sa*st,  sa*ct,  ca,   ca*d;
          0,      0,      0,    1 ];
    T = T * A;
    pts(:,i+1) = T(1:3,4);
end
T_tcp = eye(4);  T_tcp(1:3,4) = tcp(:);      % pure translation in flange frame
T = T * T_tcp;
pts(:,nDH+2) = T(1:3,4);
end