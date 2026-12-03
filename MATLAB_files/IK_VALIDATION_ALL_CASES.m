function IK_VALIDATION_ALL_CASES
% JAKA ZU5 - inverse kinematics check for the 7 real robot poses, in ONE run.
%
% For every case (one after the other) two steps are done:
%
%   STEP 1: REAL robot pose (position + RPY from the controller)
%           -> inverse kinematics -> best (closest) joint angles
%           -> difference  (real joints - IK joints)
%
%   STEP 2: REAL robot joint angles -> forward kinematics -> pose
%           -> inverse kinematics of that pose -> best (closest) joint angles
%           -> match with the real joint angles  (real joints - IK joints)
%
% Orientation input: roll-pitch-yaw in degrees, fixed-axis XYZ convention
%   R = Rz(yaw) * Ry(pitch) * Rx(roll)      (rx, ry, rz as on the controller)

clc; close all;

%% ---------------- Robot Parameters (X-first convention) ----------------
% alpha | a | theta_offset | d | jointIdx (0 = fixed)
% A = Rx(alpha) * Tx(a) * Rz(theta) * Tz(d)
DH = [ 0,        0,        0,      120.15,  1;     % row 1  Joint 1
       1.5708,   0,        0,      0,       2;     % row 2  Joint 2
       0,        430,      0,      0,       3;     % row 3  Joint 3
       0,        0,        pi/2,   0,       0;     % row 4  Fixed
       0,        -0.01185, -pi/2,  0,       0;     % row 5  Fixed
       0,        368.5,    0,      -114,    4;     % row 6  Joint 4
       0,        0,        pi/2,   0,       0;     % row 7  Fixed
       0,        -113.5,   -pi/2,  0,       0;     % row 8  Fixed
       1.5708,   0,        0,      0,       5;     % row 9  Joint 5
       0,        0,        pi/2,   0,       0;     % row 10 Fixed
       0,        107,      -pi/2,  0,       0;     % row 11 Fixed
      -1.5708,   0,        0,      0,       6 ];   % row 12 Joint 6

% Tool tip (TCP) in the flange frame [mm] (gripper closed)
tcp = [-10.687; 1.676; 153.578];

%% ---------------- Joint Limits ----------------
limits_deg = [ ...
    -360   360;
     -85   265;
    -175   175;
     -85   265;
    -360   360;
    -150   150 ];
jointLimits = deg2rad(limits_deg);

%% ================================================================
%                >>> REAL ROBOT DATA (7 CASES) <<<
% ================================================================
% Real joint angles [J1..J6] (deg), one row per case
Q = [ ...
      0.529     0.446    87.873  181.486  100.165  -40.466;
   -154.933    48.264    94.944   40.985  100.227    0.003;
   -177.167    54.792    99.783   46.438   93.469   49.667;
   -241.525    32.674    73.671   66.636   68.484   90.985;
   -316.789    12.475    58.464   53.887   78.775   71.094;
     -0.001    -0.258   147.441  115.466  100.270   -0.001;
     -4.966    26.723    69.531   81.804  100.261    0.006 ];

% Real TCP position [X Y Z] (mm), one row per case
P = [ ...
    335.058   170.175   747.693;
   -142.497  -255.358   792.202;
   -107.538  -143.545   835.751;
   -263.034   443.494   799.769;
    528.084   589.716   420.776;
     42.015   171.127   584.783;
    615.376   118.261   783.234 ];

% Real orientation [Rx Ry Rz] (deg), one row per case
RPY = [ ...
      6.489    -7.844  -130.365;
    -85.874    -0.741   125.267;
    -60.033    44.232   118.458;
   -166.283    83.280   -69.380;
   -157.336    29.242  -115.429;
     -7.464   -10.185   -88.673;
    -91.911     0.352   -84.711 ];

nStarts = 100;     % random restarts per IK run (start #1 = real joint angles)
% ================================================================

nCases = size(Q,1);

% summary storage
n1 = zeros(nCases,1);  n2 = zeros(nCases,1);          % number of IK solutions
s1_max = nan(nCases,1); s1_norm = nan(nCases,1);      % step 1 joint differences
s2_max = nan(nCases,1); s2_norm = nan(nCases,1);      % step 2 joint differences
dQ1 = nan(nCases,6);    dQ2 = nan(nCases,6);          % per-joint differences (deg)
IK1 = nan(nCases,6);    IK2 = nan(nCases,6);          % best IK joints (deg)

for c = 1:nCases

    q_real_deg = Q(c,:).';
    q_real     = deg2rad(q_real_deg);
    p_real     = P(c,:).';
    rpy_real   = RPY(c,:);

    fprintf('\n\n####################################################################\n');
    fprintf('#                          CASE %d of %d\n', c, nCases);
    fprintf('####################################################################\n');
    fprintf('Real joints (deg): %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f\n', q_real_deg);
    fprintf('Real position (mm): X=%9.3f Y=%9.3f Z=%9.3f\n', p_real);
    fprintf('Real RPY (deg):     Rx=%8.3f Ry=%8.3f Rz=%8.3f\n', rpy_real);

    %% ============ STEP 1 : REAL POSE -> IK -> compare with REAL JOINTS ============
    fprintf('\n--------------------------------------------------------------------\n');
    fprintf('STEP 1: IK from the REAL robot pose  (compare with real joints)\n');
    fprintf('--------------------------------------------------------------------\n');

    T1 = [rpy2R(deg2rad(rpy_real)), p_real; 0 0 0 1];

    rng(1);
    sols1 = ik_all_solutions(DH, tcp, T1, jointLimits, nStarts, q_real);
    n1(c) = size(sols1,2);

    if isempty(sols1)
        fprintf('No IK solution found within joint limits.\n');
    else
        [q1_deg, dq1_deg] = best_solution(sols1, q_real, jointLimits);
        IK1(c,:) = q1_deg.';  dQ1(c,:) = dq1_deg.';
        s1_max(c) = max(abs(dq1_deg));  s1_norm(c) = norm(dq1_deg);

        [~, Tchk] = fkine_points(DH, deg2rad(q1_deg), tcp);
        [ep, eo]  = pose_error_norms(Tchk, T1);

        fprintf('%d IK solution(s) found; closest to the real joints is used.\n', n1(c));
        print_joint_table(q_real_deg, q1_deg, dq1_deg);
        fprintf('IK check: pos err = %.2e mm | ori err = %.2e rad\n', ep, eo);
    end

    %% ============ STEP 2 : REAL JOINTS -> FK -> pose -> IK -> match ============
    fprintf('\n--------------------------------------------------------------------\n');
    fprintf('STEP 2: FK from the REAL joint angles -> pose -> IK -> match\n');
    fprintf('--------------------------------------------------------------------\n');

    [~, T2] = fkine_points(DH, q_real, tcp);
    p_fk   = T2(1:3,4);
    rpy_fk = rad2deg(R2rpy(T2(1:3,1:3)));

    fprintf('FK pose from real joints:\n');
    fprintf('  Position (mm): X=%9.3f Y=%9.3f Z=%9.3f\n', p_fk);
    fprintf('  RPY (deg):     Rx=%8.3f Ry=%8.3f Rz=%8.3f\n', rpy_fk);

    rng(1);
    sols2 = ik_all_solutions(DH, tcp, T2, jointLimits, nStarts, q_real);
    n2(c) = size(sols2,2);

    if isempty(sols2)
        fprintf('No IK solution found within joint limits.\n');
    else
        [q2_deg, dq2_deg] = best_solution(sols2, q_real, jointLimits);
        IK2(c,:) = q2_deg.';  dQ2(c,:) = dq2_deg.';
        s2_max(c) = max(abs(dq2_deg));  s2_norm(c) = norm(dq2_deg);

        [~, Tchk] = fkine_points(DH, deg2rad(q2_deg), tcp);
        [ep, eo]  = pose_error_norms(Tchk, T2);

        fprintf('%d IK solution(s) found; closest to the real joints is used.\n', n2(c));
        print_joint_table(q_real_deg, q2_deg, dq2_deg);
        fprintf('IK check: pos err = %.2e mm | ori err = %.2e rad\n', ep, eo);
    end
end

%% ---------------- SUMMARY OF ALL CASES ----------------
fprintf('\n\n====================================================================\n');
fprintf('SUMMARY  (joint difference = Real - IK, in deg)\n');
fprintf('====================================================================\n');
fprintf('STEP 1: IK from the real robot pose\n');
fprintf('%-5s %9s %9s %9s %9s %9s %9s | %8s %8s | %4s\n', ...
        'Case','dJ1','dJ2','dJ3','dJ4','dJ5','dJ6','max','norm','nSol');
for c = 1:nCases
    fprintf('%-5d %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f | %8.3f %8.3f | %4d\n', ...
            c, dQ1(c,:), s1_max(c), s1_norm(c), n1(c));
end

fprintf('\nSTEP 2: IK from the FK pose of the real joints\n');
fprintf('%-5s %9s %9s %9s %9s %9s %9s | %8s %8s | %4s\n', ...
        'Case','dJ1','dJ2','dJ3','dJ4','dJ5','dJ6','max','norm','nSol');
for c = 1:nCases
    fprintf('%-5d %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f | %8.3f %8.3f | %4d\n', ...
            c, dQ2(c,:), s2_max(c), s2_norm(c), n2(c));
end

% keep everything in the workspace
results.Q_real = Q;   results.IK_step1 = IK1;  results.IK_step2 = IK2;
results.dQ_step1 = dQ1;  results.dQ_step2 = dQ2;
results.nSol_step1 = n1; results.nSol_step2 = n2;
assignin('base', 'ik_results', results);

end


%% ================================================================
%        BEST SOLUTION = CLOSEST TO THE REAL JOINTS (wrapped angles)
%   Returns the IK joints (deg) shifted by 2*pi to the equivalent angle
%   nearest to the real joint (inside the limits), and the difference
%   Real - IK (deg) wrapped to [-180, 180].
% ================================================================
function [q_best_deg, dq_deg] = best_solution(sols, q_real, jointLimits)

d = atan2(sin(sols - q_real), cos(sols - q_real));   % wrapped difference
[~, order] = sort(vecnorm(d, 2, 1));
qb = sols(:, order(1));

for j = 1:6
    best = qb(j);  bestDist = inf;
    for kshift = -2:2
        qc = qb(j) + 2*pi*kshift;
        if qc >= jointLimits(j,1) - 1e-9 && qc <= jointLimits(j,2) + 1e-9
            dist = abs(qc - q_real(j));
            if dist < bestDist
                bestDist = dist;  best = qc;
            end
        end
    end
    qb(j) = best;
end

q_best_deg = rad2deg(qb);
q_real_deg = rad2deg(q_real);
dq_deg = atan2d(sind(q_real_deg - q_best_deg), cosd(q_real_deg - q_best_deg));

end


function print_joint_table(q_real_deg, q_ik_deg, dq_deg)
fprintf('%-6s %12s %12s %12s\n', 'Joint', 'Real (deg)', 'IK (deg)', 'Error (deg)');
for j = 1:6
    fprintf('J%-5d %12.3f %12.3f %12.3f\n', j, q_real_deg(j), q_ik_deg(j), dq_deg(j));
end
fprintf('Max |error| = %.3f deg | norm = %.3f deg\n', max(abs(dq_deg)), norm(dq_deg));
end


%% ================================================================
%                  RPY (deg->rad) <-> ROTATION MATRIX
% ================================================================
function R = rpy2R(rpy)
% rpy = [roll pitch yaw] in radians, R = Rz(yaw)*Ry(pitch)*Rx(roll)
r = rpy(1); p = rpy(2); y = rpy(3);
Rx = [1 0 0; 0 cos(r) -sin(r); 0 sin(r) cos(r)];
Ry = [cos(p) 0 sin(p); 0 1 0; -sin(p) 0 cos(p)];
Rz = [cos(y) -sin(y) 0; sin(y) cos(y) 0; 0 0 1];
R  = Rz * Ry * Rx;
end


function rpy = R2rpy(R)
% Inverse of rpy2R, returns [roll pitch yaw] in radians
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
%   T   : base -> TCP   (flange * Trans(tcp), no extra rotation)
%   pts : origins of every DH frame, last column = TCP
% ================================================================
function [pts, T] = fkine_points(DH, q, tcp)

nDH = size(DH,1);
pts = zeros(3,nDH+2);
T   = eye(4);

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

end

T_tcp = eye(4);  T_tcp(1:3,4) = tcp(:);      % pure translation in flange frame
T = T * T_tcp;
pts(:,nDH+2) = T(1:3,4);

end


%% ================================================================
%                   IK: MULTI-START SOLUTION SET
%   Start #1 = q_seed (real robot joints), the rest are random.
% ================================================================
function sols = ik_all_solutions(DH, tcp, Tt, jointLimits, nStarts, q_seed)

sols = zeros(6,0);

for k = 1:nStarts
    if k == 1 && nargin >= 6 && ~isempty(q_seed)
        q0 = min(max(q_seed, jointLimits(:,1)), jointLimits(:,2));   % real joints as first guess
    else
        q0 = jointLimits(:,1) + rand(6,1) .* (jointLimits(:,2) - jointLimits(:,1));
    end

    [q, ok] = ik_dls(DH, tcp, Tt, q0, jointLimits);
    if ~ok, continue; end

    % Skip duplicates (angle difference wrapped to [-pi, pi])
    isNew = true;
    for s = 1:size(sols,2)
        d = atan2(sin(q - sols(:,s)), cos(q - sols(:,s)));
        if norm(d) < 1e-3
            isNew = false;
            break;
        end
    end
    if isNew
        sols(:,end+1) = q; %#ok<AGROW>
    end
end

end


%% ================================================================
%              IK: DAMPED LEAST SQUARES (SINGLE START)
% ================================================================
function [q, ok] = ik_dls(DH, tcp, Tt, q0, jointLimits)

maxIter = 400;
tolP    = 1e-3;     % mm
tolR    = 1e-5;     % rad
lambda  = 5;        % damping
wOri    = 100;      % weight on orientation (mm per rad)
maxStep = 0.5;      % rad per iteration
h       = 1e-6;

q  = q0;
ok = false;

for it = 1:maxIter

    [~, T0] = fkine_points(DH, q, tcp);
    e = pose_error(T0, Tt);

    if norm(e(1:3)) < tolP && norm(e(4:6)) < tolR
        ok = true;
        break;
    end

    % Numerical Jacobian (6x6) of the TCP pose
    J = zeros(6,6);
    for j = 1:6
        qh = q;
        qh(j) = qh(j) + h;
        [~, Th] = fkine_points(DH, qh, tcp);
        J(:,j) = pose_error(T0, Th) / h;
    end

    % Weighted DLS step
    W  = diag([1 1 1 wOri wOri wOri]);
    Jw = W * J;
    ew = W * e;
    dq = Jw' * ((Jw*Jw' + lambda^2*eye(6)) \ ew);

    n = norm(dq);
    if n > maxStep
        dq = dq * (maxStep / n);
    end

    q = q + dq;
    q = max(q, jointLimits(:,1));
    q = min(q, jointLimits(:,2));
end

if ok
    % Map each joint to an equivalent angle (2*pi shifts) inside its limits,
    % preferring the candidate closest to zero
    for j = 1:6
        qj   = q(j);
        best = NaN;
        for kshift = -2:2
            qc = qj + 2*pi*kshift;
            if qc >= jointLimits(j,1) - 1e-9 && qc <= jointLimits(j,2) + 1e-9
                if isnan(best) || abs(qc) < abs(best)
                    best = qc;
                end
            end
        end
        if isnan(best)
            ok = false;
        else
            q(j) = best;
        end
    end
end

end


%% ================================================================
%                    POSE ERROR (6x1) FROM T1 TO T2
% ================================================================
function e = pose_error(T1, T2)

dp = T2(1:3,4) - T1(1:3,4);

R1 = T1(1:3,1:3);
R2 = T2(1:3,1:3);

% Small-angle orientation error (axis * angle approximation)
do = 0.5 * ( cross(R1(:,1),R2(:,1)) + ...
             cross(R1(:,2),R2(:,2)) + ...
             cross(R1(:,3),R2(:,3)) );

e = [dp; do];

end


function [ep, eo] = pose_error_norms(T1, T2)

e  = pose_error(T1, T2);
ep = norm(e(1:3));
eo = norm(e(4:6));

end