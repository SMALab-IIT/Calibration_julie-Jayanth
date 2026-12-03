#!/usr/bin/env python3
"""compare_matlab_python.py — run process_trajectory_dataset.m on an experiment's dataset_raw/ and compare it with
trajectory_dataset.py's Common_Timeline_20ms.csv, column by column. Writes <exp>/dataset/matlab_compare.csv and updates
QC check 31 (Python = MATLAB interpolation) in QC_Checks.csv.

  python3 compare_matlab_python.py EXPERIMENT_DIR [...]
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6          # same rules, same model: only floating-point differences are allowed


def load(path):
    with open(path) as f:
        r = list(csv.reader(f))
    h = r[0]
    cols = {k: [] for k in h}
    for row in r[1:]:
        for k, v in zip(h, row):
            cols[k].append(v)
    return cols


def to_num(v):
    out = []
    for x in v:
        try:
            out.append(float(x))
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def compare(exp_dir):
    info = json.load(open(os.path.join(exp_dir, 'experiment.json')))
    raw = os.path.abspath(os.path.join(exp_dir, info['raw_dir']))
    out = os.path.abspath(os.path.join(exp_dir, 'dataset', 'matlab_timeline_20ms.csv'))
    cmd = "addpath('%s'); process_trajectory_dataset('%s', '%s');" % (HERE, raw, out)
    p = subprocess.run(['matlab', '-batch', cmd], capture_output=True, text=True, timeout=600)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit('MATLAB failed')
    m, py = load(out), load(os.path.join(exp_dir, 'dataset', 'Common_Timeline_20ms.csv'))
    rows, worst = [], 0.0
    n_m, n_p = len(next(iter(m.values()))), len(next(iter(py.values())))
    for k in m:
        if k not in py:
            continue
        a, b = to_num(m[k]), to_num(py[k])
        if len(a) != len(b):
            rows.append([k, 'row count differs %d vs %d' % (len(a), len(b)), '', '']); worst = np.inf
            continue
        nan_same = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        both = ~np.isnan(a) & ~np.isnan(b)
        d = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        worst = max(worst, d if nan_same else np.inf)
        rows.append([k, '%.3e' % d, 'yes' if nan_same else 'NO', int(both.sum())])
    with open(os.path.join(exp_dir, 'dataset', 'matlab_compare.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['column', 'max_abs_difference', 'same_blank_rows', 'rows_compared'])
        w.writerows(rows)
    ok = n_m == n_p and worst <= TOL
    detail = 'MATLAB vs Python: %d vs %d rows, largest difference %.2e over %d columns (tolerance %g); blanks identical: %s' % (
        n_m, n_p, worst, len(rows), TOL, all(r[2] == 'yes' for r in rows))
    qc = os.path.join(exp_dir, 'dataset', 'QC_Checks.csv')
    q = list(csv.reader(open(qc)))
    for r in q[1:]:
        if r[0] == '31':
            r[2], r[3] = ('PASS' if ok else 'FAIL'), detail
    with open(qc, 'w', newline='') as f:
        csv.writer(f).writerows(q)
    print('[%s] %s: %s' % ('PASS' if ok else 'FAIL', os.path.relpath(exp_dir, HERE), detail))
    return ok


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ok = all([compare(d) for d in sys.argv[1:]])
    sys.exit(0 if ok else 1)
