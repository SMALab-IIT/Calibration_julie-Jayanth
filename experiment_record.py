#!/usr/bin/env python3
"""experiment_record.py — milestones, events and the end-of-experiment processing for ik_distance_check.py and
ik_circle_complete_check.py.

  Milestone  = ONE reached pose + joints after a stage has settled (Axis_Start, Axis_End, Circle_Centre,
               Circle_Radius_Start, Circle_End), with its capture time (master clock = time.monotonic(), plus wall time),
               the feedback source and whether it is measured. Positioning moves record nothing else.
  Events     = named instants on the same master clock (t_positioning_start, t_axis_motion_start, ...).
  finish()   = experiment.json + milestones.csv + events.csv -> trajectory_dataset.build -> <kind>_<key>_synchronized.xlsx
               -> master workbook. A processing problem never changes the motion result; it is printed.
"""
import csv
import datetime
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class Experiment:
    def __init__(self, out_dir, name, kind, key, real, info):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.name, self.kind, self.key, self.real = name, kind, key, real
        self.info = dict(name=name, kind=kind, real=bool(real), **info)
        if kind == 'axis':
            self.info['axis'] = key
        else:
            self.info['plane'] = key
        self.milestones, self.events = [], []

    def event(self, name, t=None):
        t = time.monotonic() if t is None else t
        self.events.append((name, t, datetime.datetime.now().isoformat(timespec='milliseconds')))
        return t

    def milestone(self, name, pose, joints, real):
        t = time.monotonic()
        src = ('controller app, typed by the operator after the arm stopped' if real else
               'mock arm: /joint_states + URDF FK (simulation)')
        rec = dict(milestone=name, experiment=self.name, capture_monotonic_s='%.6f' % t,
                   capture_wall_time=datetime.datetime.now().isoformat(timespec='milliseconds'),
                   feedback_source=src, measured_or_calculated='measured' if real else 'measured (simulation)',
                   data_quality='settled reading' if real else 'simulation reading')
        for c, v in zip(('x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg'), pose):
            rec[c] = '%.6f' % v
        for j, v in enumerate(joints):
            rec['J%d_deg' % (j + 1)] = '%.6f' % v
        self.milestones.append(rec)
        print('[milestone] %s: pose %s | joints %s (%s)' % (name, ' '.join('%.3f' % v for v in pose),
                                                             ' '.join('%.3f' % v for v in joints), src))
        return rec

    def finish(self, raw_dir, motion_prefix, extra=None):
        """Write the experiment files, attach the motion's events, build the dataset and the workbooks."""
        import trajectory_dataset as tdx
        if extra:
            self.info.update(extra)
        self.info['raw_dir'] = os.path.relpath(raw_dir, self.dir) if raw_dir else 'dataset_raw'
        evp = os.path.join(raw_dir, 'events.json') if raw_dir else None
        if evp and os.path.exists(evp):
            ev = json.load(open(evp))
            t0, rel = ev.get('t0_monotonic'), ev['events_rel_t0_s']
            if t0 is not None:
                for k, key in (('motion_start', 'motion_start_cmd'), ('motion_end', 'motion_end_cmd'), ('settle_end', 'settle_end')):
                    if key in rel:
                        self.events.append(('t_%s_%s' % (motion_prefix, k), t0 + rel[key], ''))
                starts = [t for n, t, _ in self.events if n.endswith('positioning_start')]
                if starts:
                    self.info['t_experiment_zero_rel_t0'] = min(starts) - t0
        tdx.write_milestones(os.path.join(self.dir, 'milestones.csv'), self.milestones)
        self.events.sort(key=lambda e: e[1])
        t_zero = self.events[0][1] if self.events else 0.0
        with open(os.path.join(self.dir, 'events.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['event', 't_monotonic_s', 't_from_experiment_start_s', 'wall_time'])
            for n, t, wall in self.events:
                w.writerow([n, '%.6f' % t, '%.6f' % (t - t_zero), wall])
        with open(os.path.join(self.dir, 'experiment.json'), 'w') as f:
            json.dump(self.info, f, indent=1, default=float)
        try:
            import excel_report as xr
            built = tdx.build(self.dir)
            if built['tl'] is not None:
                print('workbook: %s' % xr.experiment_workbook(self.dir))
            root = os.path.join(HERE, 'validation_results')
            link = os.path.join(root, 'runs.txt')
            os.makedirs(root, exist_ok=True)
            with open(link, 'a') as f:
                f.write('%s\t%s\n' % (datetime.datetime.now().isoformat(timespec='seconds'), os.path.relpath(self.dir, HERE)))
            print('master  : %s' % xr.master_workbook(root, extra_dirs=registered_dirs()))
            return built
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('[WARN] dataset / workbook not built (%s: %s). The motion result is unchanged; rebuild with\n'
                  '       python3 trajectory_dataset.py %s && python3 excel_report.py %s' % (type(e).__name__, e, self.dir, self.dir))
            return None


def registered_dirs():
    p = os.path.join(HERE, 'validation_results', 'runs.txt')
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        parts = line.rstrip('\n').split('\t')
        if len(parts) == 2 and os.path.isdir(os.path.join(HERE, parts[1])):
            out.append(os.path.join(HERE, parts[1]))
    return out
