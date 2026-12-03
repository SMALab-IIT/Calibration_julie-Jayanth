#!/usr/bin/env python3
"""excel_report.py — experiment dataset (trajectory_dataset.py output) -> Excel workbooks.

  python3 excel_report.py EXPERIMENT_DIR [...]          one workbook per experiment (axis_X_synchronized.xlsx ...)
  python3 excel_report.py --master [ROOT]               JAKA_ZU5_trajectory_validation_master.xlsx from every experiment
                                                        under ROOT (default validation_results/), + templates for the
                                                        experiments not run yet
Sheets of an experiment workbook: Summary, Milestone_Poses, Common_Timeline_20ms, Raw_Planned, Raw_Commanded, Raw_Actual,
Resampling_Info, Error_Analysis, QC_Checks, Charts. Missing values stay blank (never 0). Milestones are never put on the
20 ms grid.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import sys

from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trajectory_dataset as tdx

ROOT = os.path.join(HERE, 'validation_results')
EXPERIMENTS = [('axis', 'X'), ('axis', 'Y'), ('axis', 'Z'), ('circle', 'XY'), ('circle', 'XZ'), ('circle', 'YZ')]
HEAD_FILL = PatternFill('solid', fgColor='1F3B57')
HEAD_FONT = Font(bold=True, color='FFFFFF')
SECTION_FONT = Font(bold=True, size=12, color='1F3B57')
RESULT_FILL = {'PASS': 'C6EFCE', 'WARN': 'FFEB9C', 'FAIL': 'FFC7CE', 'INCOMPLETE': 'FFC7CE', 'N/A': 'EDEDED', 'NOT RUN': 'EDEDED'}


def workbook_name(kind, key):
    return '%s_%s_synchronized.xlsx' % (kind, key)


def read_csv_rows(path):
    if not os.path.exists(path):
        return [], []
    with open(path) as f:
        rows = list(csv.reader(f))
    return (rows[0], rows[1:]) if rows else ([], [])


def cell(v):
    """CSV text -> number where it is one; '' stays empty (None), never 0."""
    if v is None or v == '':
        return None
    try:
        f = float(v)
        return int(f) if f.is_integer() and 'e' not in v.lower() and '.' not in v else f
    except (TypeError, ValueError):
        return v


def table_sheet(wb, title, head, rows, number_format='0.000', widths=None):
    ws = wb.create_sheet(title)
    ws.append(head)
    for c in ws[1]:
        c.fill, c.font, c.alignment = HEAD_FILL, HEAD_FONT, Alignment(wrap_text=True, vertical='center')
    for r in rows:
        ws.append([cell(v) if isinstance(v, str) else v for v in r])
    ws.freeze_panes = 'B2'
    if rows:
        ws.auto_filter.ref = 'A1:%s%d' % (get_column_letter(len(head)), len(rows) + 1)
    for j, h in enumerate(head, 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(h, max(11, min(28, len(h) + 2)))
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if isinstance(c.value, float):
                c.number_format = number_format
    return ws


def kv_sheet(ws, sections):
    """sections: [(title, [(label, value, unit)]) ...]"""
    ws.column_dimensions['A'].width, ws.column_dimensions['B'].width, ws.column_dimensions['C'].width = 46, 60, 10
    r = 1
    for title, items in sections:
        ws.cell(r, 1, title).font = SECTION_FONT
        r += 1
        for label, value, unit in items:
            ws.cell(r, 1, label)
            c = ws.cell(r, 2, value if not isinstance(value, float) or value == value else None)
            if isinstance(value, float):
                c.number_format = '0.000'
            if isinstance(value, str) and value in RESULT_FILL:
                c.fill = PatternFill('solid', fgColor=RESULT_FILL[value]); c.font = Font(bold=True)
            ws.cell(r, 3, unit)
            r += 1
        r += 1


def fmt6(v):
    return ' '.join('%.3f' % x for x in v) if v is not None else ''


def summary_sections(exp, res, src, lag, ms):
    kind = exp['kind']
    msd = {m['milestone']: m for m in ms}
    pose = lambda n: fmt6([float(msd[n][c]) for c in ('x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg')]) if n in msd else 'not captured'
    jnt = lambda n: fmt6([float(msd[n]['J%d_deg' % j]) for j in range(1, 7)]) if n in msd else 'not captured'
    s = [('Experiment', [('experiment', exp['name'], ''), ('type', '%s %s' % (kind, exp.get('axis', exp.get('plane', ''))), ''),
                         ('robot', 'JAKA ZU5', ''), ('real arm or simulation', 'REAL ARM' if exp.get('real') else 'RViz mock arm', ''),
                         ('historical', 'yes: %s' % exp.get('source_run', '') if exp.get('historical') else 'no', ''),
                         ('created', datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), '')]),
         ('Model (unchanged)', [('DH', '12-row X-first DH, A = Rx(alpha) Tx(a) Rz(theta) Tz(d) (fk_compare.DH = Jaka_zu5_fk_validate6.m)', ''),
                                ('TCP', '%s' % ' '.join('%.3f' % v for v in tdx.fc.TCP_MM), 'mm')]),
         ('Movement parameters', [('profile', 'trapezoid', ''), ('max Cartesian speed', exp.get('vmax'), 'mm/s'),
                                  ('max Cartesian acceleration', exp.get('amax'), 'mm/s^2'),
                                  ('commanded point interval', 24.0, 'ms'), ('analysis grid', 20.0, 'ms')] +
          ([('displacement', exp['dist_mm'], 'mm')] if kind == 'axis' else
           [('radius', exp['radius_mm'], 'mm'), ('direction', exp.get('dir', 'ccw').upper(), ''), ('revolutions', 1, '')]))]
    if exp.get('settings_found'):
        s[-1][1].append(('settings found in the files', exp['settings_found'], ''))
    names = ['Axis_Start', 'Axis_End'] if kind == 'axis' else ['Circle_Centre', 'Circle_Radius_Start', 'Circle_End']
    s.append(('MILESTONES (single reached values, not time series)',
              [item for n in names for item in ((n + ' pose x y z rx ry rz', pose(n), 'mm, deg'), (n + ' joints J1..J6', jnt(n), 'deg'))]))
    if kind == 'axis' and 'axis' in res:
        a = res['axis']
        s.append(('Axis result (from the milestones)', [
            ('commanded displacement', fmt6(list(a['planned_displacement_mm'])[:3]).rsplit(' ', 0)[0], 'mm'),
            ('actual displacement dx dy dz', ' '.join('%.3f' % v for v in a['actual_displacement_mm']), 'mm'),
            ('displacement error (along %s)' % exp['axis'], a['displacement_error_mm'], 'mm'),
            ('cross-axis drift', ', '.join('%s %+.3f' % kv for kv in a['cross_axis_drift_mm'].items()), 'mm'),
            ('end offset |end - (start + %g)|' % exp['dist_mm'], a['end_offset_mm'], 'mm'),
            ('orientation change start -> end', a['orientation_change_deg'], 'deg'),
            ('start offset (reached start - typed start)', a.get('start_offset_mm'), 'mm'),
            ('end split 1: arm STOPPED SHORT of the commanded end (MY FK reached - MY FK commanded)',
             ' '.join('%+.3f' % v for v in a.get('stopped_short_mm', [])), 'mm'),
            ('end split 2: controller vs MY model at the reached end (app - MY FK reached)',
             ' '.join('%+.3f' % v for v in a.get('model_vs_controller_at_end_mm', [])), 'mm'),
            ('largest |reached - commanded| end joint', a.get('end_joint_shortfall_max_deg'), 'deg'),
            ('accuracy result (pass %.1f mm / %.1f deg)' % (tdx.PASS_MM, tdx.PASS_DEG), a['result'], '')]))
    if kind == 'circle' and 'circle' in res and 'radius_error_mm' in res['circle']:
        c = res['circle']
        s.append(('ONE MOVE line centre -> radius point -> full circle: end-pose evaluation (Circle_End - Circle_Centre)', [
            ('delta', ' '.join('%+.3f' % v for v in c['delta_mm']), 'mm'), ('radius error |delta| - R', c['radius_error_mm'], 'mm'),
            ('out-of-plane error delta . n', c['out_of_plane_mm'], 'mm'), ('direction error angle(delta, u)', c['direction_error_deg'], 'deg'),
            ('orientation error (geodesic)', c['orientation_error_deg'], 'deg'),
            ('end - (centre + R u)', c['end_vs_target_mm'], 'mm'), ('REACHED (0.5 mm / 0.1 deg)', c['reached'], ''),
            ('MY model, joints really reached: radius error', c['model_reached_radius_error_mm'], 'mm'),
            ('real - model(reached), |delta|', c['real_minus_model_reached_mm'], 'mm'),
            ('fitted radius of the executed circle part', c.get('fit_radius_mm'), 'mm'), ('executed turn', c.get('executed_turn_deg'), 'deg'),
            ('result', c['result'], ''), ('why', c.get('why', ''), '')]))
    elif kind == 'circle' and 'circle' in res:
        c = res['circle']
        s.append(('Circle result (reached centre + reached radius start)', [
            ('radius start - centre (3D)', c['radius_3d_mm'], 'mm'), ('radius start error vs R', c['radius_start_error_mm'], 'mm'),
            ('radius start out of plane', c['start_out_of_plane_mm'], 'mm'),
            ('fitted radius of the executed path (MY FK of actual joints)', c.get('fit_radius_mm'), 'mm'),
            ('fitted radius error', c.get('fit_radius_error_mm'), 'mm'), ('fitted plane tilt', c.get('fit_plane_tilt_deg'), 'deg'),
            ('flatness', c.get('flatness_mm'), 'mm'), ('executed turn', c.get('executed_turn_deg'), 'deg'),
            ('closure |Circle_End - Circle_Radius_Start|', c['closure_mm'], 'mm'), ('orientation closure', c['closure_rot_deg'], 'deg'),
            ('radius used for the circle', exp.get('radius_mm'), 'mm'), ('radius source', exp.get('radius_source', 'nominal'), ''),
            ('largest |reached - commanded| end joint', c.get('end_joint_shortfall_max_deg'), 'deg'),
            ('accuracy result', c['result'], ''), ('why', c.get('why', ''), '')]))
    t = res.get('tracking', {})
    g = lambda k, f: t.get(k, {}).get(f)
    s.append(('CONTINUOUS TRAJECTORY statistics (motion rows of the 20 ms timeline)', [
        ('position tracking error, max / rms (lag kept in)', '%s / %s' % (num(g('position_error_mm', 'max_abs')), num(g('position_error_mm', 'rms'))), 'mm'),
        ('path-based error, max / rms', '%s / %s' % (num(g('path_error_mm', 'max_abs')), num(g('path_error_mm', 'rms'))), 'mm'),
        ('orientation tracking error, max', g('orientation_error_deg', 'max_abs'), 'deg'),
        ('largest joint tracking error', max([g('J%d_error_deg' % j, 'max_abs') or 0 for j in range(1, 7)]), 'deg'),
        ('best-fit lag (reported only)', None if lag['lag_s'] is None else lag['lag_s'] * 1000, 'ms'),
        ('position error after removing the lag, max', g('position_error_lag_compensated_mm', 'max_abs'), 'mm')] +
        ([('radial error, max / rms', '%s / %s' % (num(g('radial_error_mm', 'max_abs')), num(g('radial_error_mm', 'rms'))), 'mm')] if kind == 'circle' else [])))
    q = res.get('quality', {})
    s.append(('Data quality', [('feedback source used', src.get('used'), ''), ('why', src.get('reason'), ''),
                               ('x_real..rz_real', src.get('real_pose'), ''),
                               ('rows (motion)', '%s (%s)' % (q.get('rows'), q.get('rows_motion')), ''),
                               ('valid / interpolated / missing / invalid', '%s / %s / %s / %s' % (q.get('valid'), q.get('interpolated'),
                                                                                                   q.get('missing'), q.get('invalid')), ''),
                               ('missing rows during the motion', q.get('missing_in_motion'), ''),
                               ('max feedback gap', q.get('max_gap_ms'), 'ms')]))
    s.append(('OVERALL', [('result', res.get('overall', 'INCOMPLETE'), '')]))
    return s


def num(v):
    return '' if v is None else '%.3f' % v


def add_line_chart(ws, data_ws, title, xcol, ycols, names, anchor, n, ytitle, xtitle='t_common [s]', scatter_only=False):
    ch = ScatterChart()
    ch.title, ch.style, ch.height, ch.width = title, 13, 7.5, 16
    ch.x_axis.title, ch.y_axis.title = xtitle, ytitle
    xref = Reference(data_ws, min_col=xcol, min_row=2, max_row=n + 1)
    for yc, nm in zip(ycols, names):
        s = Series(Reference(data_ws, min_col=yc, min_row=1, max_row=n + 1), xref, title_from_data=True)
        s.marker.symbol = 'none' if not scatter_only else 'circle'
        if scatter_only:
            s.graphicalProperties.line.noFill = True
            s.marker.size = 3
        s.smooth = False
        ch.series.append(s)
    ch.x_axis.delete = False; ch.y_axis.delete = False
    ch.x_axis.number_format, ch.y_axis.number_format = '0.0', 'General'
    ws.add_chart(ch, anchor)


def charts_sheet(wb, tl_ws, head, n, kind, plane=None):
    ws = wb.create_sheet('Charts')
    ws['A1'] = 'Charts use only the experimental motion (+ settling) of the 20 ms timeline; positioning moves are not in it. Blank = no feedback.'
    col = {h: i + 1 for i, h in enumerate(head)}
    t = col['t_common_s']
    specs = [('X planned vs actual (MY FK)', ['x_plan_mm', 'x_actual_fk_mm', 'x_real_mm'], 'mm'),
             ('Y planned vs actual (MY FK)', ['y_plan_mm', 'y_actual_fk_mm', 'y_real_mm'], 'mm'),
             ('Z planned vs actual (MY FK)', ['z_plan_mm', 'z_actual_fk_mm', 'z_real_mm'], 'mm'),
             ('Orientation planned vs actual', ['rx_plan_deg', 'rx_actual_fk_deg', 'ry_plan_deg', 'ry_actual_fk_deg', 'rz_plan_deg', 'rz_actual_fk_deg'], 'deg')]
    specs += [('J%d commanded vs actual' % j, ['J%d_cmd_deg' % j, 'J%d_actual_deg' % j], 'deg') for j in range(1, 7)]
    specs += [('Joint tracking errors (actual - commanded)', ['J%d_error_deg' % j for j in range(1, 7)], 'deg'),
              ('Cartesian tracking errors (MY FK actual - planned)', ['x_tracking_error_mm', 'y_tracking_error_mm', 'z_tracking_error_mm', 'position_error_mm'], 'mm'),
              ('Time-based vs path-based error', ['position_error_mm', 'path_error_mm'], 'mm'),
              ('Orientation tracking error', ['orientation_error_deg'], 'deg'),
              ('Feedback availability', ['actual_data_valid', 'feedback_gap_ms'], '1 = valid / gap ms')]
    if kind == 'circle':
        specs.append(('Radial error vs time (reached centre, R)', ['radial_error_mm'], 'mm'))
    for i, (title, ys, yt) in enumerate(specs):
        ys = [y for y in ys if y in col]
        add_line_chart(ws, tl_ws, title, t, [col[y] for y in ys], ys, 'A%d' % (3 + 16 * (i // 2)) if i % 2 == 0 else 'K%d' % (3 + 16 * (i // 2)), n, yt)
    if kind == 'circle':
        a, b = {'XY': ('x', 'y'), 'XZ': ('x', 'z'), 'YZ': ('y', 'z')}[plane]
        row = 3 + 16 * ((len(specs) + 1) // 2)
        ch = ScatterChart(); ch.title = 'Circle in plane %s: planned vs actual (MY FK)' % plane; ch.height, ch.width = 12, 12
        ch.x_axis.title, ch.y_axis.title = '%s [mm]' % a, '%s [mm]' % b
        for nm in ('plan', 'actual_fk'):
            s = Series(Reference(tl_ws, min_col=col['%s_%s_mm' % (b, nm)], min_row=1, max_row=n + 1),
                       Reference(tl_ws, min_col=col['%s_%s_mm' % (a, nm)], min_row=2, max_row=n + 1), title_from_data=True)
            s.marker.symbol = 'none'; ch.series.append(s)
        ch.x_axis.delete = False; ch.y_axis.delete = False
        ws.add_chart(ch, 'A%d' % row)
    return ws


def closure_chart(wb, ms, plane):
    """Circle closure: the three milestones in the plane (Milestone_Poses rows) as points."""
    ws = wb['Charts']
    msd = {m['milestone']: m for m in ms}
    if not all(k in msd for k in ('Circle_Centre', 'Circle_Radius_Start', 'Circle_End')):
        return
    a, b = {'XY': ('x', 'y'), 'XZ': ('x', 'z'), 'YZ': ('y', 'z')}[plane]
    base = ws.max_row + 40
    ws.cell(base, 12, 'closure points'); ws.cell(base, 13, '%s [mm]' % a); ws.cell(base, 14, '%s [mm]' % b)
    for i, n in enumerate(('Circle_Radius_Start', 'Circle_End')):
        ws.cell(base + 1 + i, 12, n); ws.cell(base + 1 + i, 13, float(msd[n]['%s_mm' % a])); ws.cell(base + 1 + i, 14, float(msd[n]['%s_mm' % b]))
    ch = ScatterChart(); ch.title = 'Circle closure: radius start vs end (milestones)'; ch.height, ch.width = 8, 12
    s = Series(Reference(ws, min_col=14, min_row=base, max_row=base + 2), Reference(ws, min_col=13, min_row=base + 1, max_row=base + 2),
               title_from_data=True)
    s.marker.symbol = 'circle'; s.marker.size = 8; s.graphicalProperties.line.noFill = True
    ch.series.append(s); ch.x_axis.title, ch.y_axis.title = '%s [mm]' % a, '%s [mm]' % b
    ch.x_axis.delete = False; ch.y_axis.delete = False
    ws.add_chart(ch, 'K%d' % (base - 36))


def experiment_workbook(exp_dir, out_path=None):
    d = os.path.join(exp_dir, 'dataset')
    summ = json.load(open(os.path.join(d, 'summary.json')))
    exp, res = summ['experiment'], summ['results']
    src, lag = summ.get('source', {}), summ.get('lag', {'lag_s': None})
    key = exp.get('axis', exp.get('plane'))
    out_path = out_path or os.path.join(exp_dir, workbook_name(exp['kind'], key))
    mh, mr = read_csv_rows(os.path.join(d, 'Milestone_Poses.csv'))
    ms = [dict(zip(mh, r)) for r in mr]
    wb = Workbook()
    ws = wb.active; ws.title = 'Summary'
    kv_sheet(ws, summary_sections(exp, res, src, lag, ms))
    table_sheet(wb, 'Milestone_Poses', mh, mr)
    th, tr = read_csv_rows(os.path.join(d, 'Common_Timeline_20ms.csv'))
    tl_ws = table_sheet(wb, 'Common_Timeline_20ms', th or tdx.COMMON_COLS, tr, '0.0000')
    for name, fn in (('Raw_Planned', 'Raw_Planned.csv'), ('Raw_Commanded', 'Raw_Commanded.csv'), ('Raw_Actual', 'Raw_Actual.csv')):
        h, r = read_csv_rows(os.path.join(d, fn))
        table_sheet(wb, name, h, r, '0.000000')
    h, r = read_csv_rows(os.path.join(d, 'Resampling_Info.csv'))
    table_sheet(wb, 'Resampling_Info', h, r, '0.000', widths={'item': 48, 'value': 90})
    h, r = read_csv_rows(os.path.join(d, 'Error_Analysis.csv'))
    table_sheet(wb, 'Error_Analysis', h, r, '0.0000', widths={'quantity': 60})
    h, r = read_csv_rows(os.path.join(d, 'QC_Checks.csv'))
    qws = table_sheet(wb, 'QC_Checks', h, r, widths={'check': 50, 'detail': 110})
    for row in qws.iter_rows(min_row=2):
        v = row[2].value
        if v in RESULT_FILL:
            row[2].fill = PatternFill('solid', fgColor=RESULT_FILL[v])
    if tr:
        charts_sheet(wb, tl_ws, th, len(tr), exp['kind'], exp.get('plane'))
        if exp['kind'] == 'circle':
            closure_chart(wb, ms, exp['plane'])
    else:
        wb.create_sheet('Charts')['A1'] = 'No continuous data.'
    wb.save(out_path)
    return out_path


# =============================================================== master workbook
def latest_experiments(root, extra_dirs=()):
    """experiment folders under root plus the run folders the check scripts registered (validation_results/runs.txt),
    newest per experiment type and group (real / historical / simulation)."""
    found = {}
    cands = glob.glob(os.path.join(root, '**', 'experiment.json'), recursive=True)
    cands += [os.path.join(d, 'experiment.json') for d in extra_dirs if os.path.exists(os.path.join(d, 'experiment.json'))]
    for ej in sorted(set(cands)):
        exp_dir = os.path.dirname(ej)
        if not os.path.exists(os.path.join(exp_dir, 'dataset', 'summary.json')):
            continue
        e = json.load(open(ej))
        k = (e['kind'], e.get('axis', e.get('plane')))
        group = 'historical' if e.get('historical') else ('real' if e.get('real') else 'simulation')
        found.setdefault((k, group), []).append((os.path.getmtime(ej), exp_dir))
    return {kg: sorted(v)[-1][1] for kg, v in found.items()}


HISTORICAL_BASELINE = [
    ('Original app starting pose', '-263.036 443.493 799.769 -166.283 83.280 -69.380', 'mm, deg'),
    ('Original app starting joints', '-241.525 32.674 73.671 66.636 68.484 90.985', 'deg'),
    ('Actual reached starting pose', '-263.049 443.522 799.782 -166.283 83.280 -69.380', 'mm, deg'),
    ('Actual reached starting joints', '-241.525 32.674 73.665 66.642 68.484 90.985', 'deg'),
    ('Actual ending pose', '-163.354 444.148 800.065 -166.283 83.280 -69.380', 'mm, deg'),
    ('Actual ending joints', '-265.079 36.433 79.798 57.238 91.879 88.185', 'deg'),
    ('Reported actual displacement X / Y / Z', '+99.695 / +0.626 / +0.283', 'mm'),
    ('Reported X displacement error', '-0.305', 'mm'),
    ('/joint_states samples', '754', ''), ('trace rows (old 125 Hz grid from the goal)', '929', ''),
    ('rows without feedback (old grid)', '175', ''), ('feedback gaps', '~1079.9 ms and ~320 ms (both before the line started)', ''),
    ('controller stream', '3 samples over ~4.07 s', ''), ('controller vs /joint_states (old report)', '~0.956 deg', ''),
    ('best-fit lag (old report)', '~404 ms', '')]


def master_workbook(root=ROOT, out_path=None, extra_dirs=None):
    import experiment_record as er
    out_path = out_path or os.path.join(root, 'JAKA_ZU5_trajectory_validation_master.xlsx')
    exps = latest_experiments(root, er.registered_dirs() if extra_dirs is None else extra_dirs)
    wb = Workbook()
    ov = wb.active; ov.title = 'Overview'
    head = ['experiment', 'data', 'status', 'folder', 'source', 'motion rows', 'missing in motion', 'max gap ms', 'key error', 'unit',
            'closure / end offset mm', 'lag ms', 'overall']
    ov.append(head)
    for c in ov[1]:
        c.fill, c.font = HEAD_FILL, HEAD_FONT
    sheets = []
    for kind, key in EXPERIMENTS:
        name = '%s_%s' % (kind, key)
        rows = [(g, exps[((kind, key), g)]) for g in ('real', 'historical', 'simulation') if ((kind, key), g) in exps]
        if not rows:
            ov.append([name, '-', 'NOT RUN', '', '', '', '', '', '', '', '', '', 'NOT RUN'])
            continue
        for g, d in rows:
            s = json.load(open(os.path.join(d, 'dataset', 'summary.json')))
            r, q = s['results'], s['results'].get('quality', {})
            if kind == 'axis' and 'axis' in r:
                ke, unit, co = r['axis']['displacement_error_mm'], 'mm (displacement error)', r['axis']['end_offset_mm']
            elif 'circle' in r and 'radius_error_mm' in r['circle']:          # one move line + circle: end-pose evaluation
                ke, unit, co = r['circle']['radius_error_mm'], 'mm (|end - centre| - R)', r['circle']['end_vs_target_mm']
            elif 'circle' in r:
                ke, unit, co = r['circle'].get('fit_radius_error_mm', r['circle'].get('radius_start_error_mm')), 'mm (radius error)', r['circle'].get('closure_mm')
            else:
                ke, unit, co = None, '', None
            lag = s.get('lag', {}).get('lag_s')
            ov.append([name, g, 'RUN', os.path.relpath(d, HERE), s.get('source', {}).get('used'), q.get('rows_motion'), q.get('missing_in_motion'),
                       q.get('max_gap_ms'), ke, unit, co, None if lag is None else lag * 1000, r.get('overall')])
            sheets.append((name, g, d, s))
    for row in ov.iter_rows(min_row=2):
        v = row[12].value
        if v in RESULT_FILL:
            row[12].fill = PatternFill('solid', fgColor=RESULT_FILL[v])
        for c in row:
            if isinstance(c.value, float):
                c.number_format = '0.000'
    for j, h in enumerate(head, 1):
        ov.column_dimensions[get_column_letter(j)].width = {'folder': 52, 'unit': 24}.get(h, 16)
    ov.freeze_panes = 'A2'
    ov.auto_filter.ref = 'A1:%s%d' % (get_column_letter(len(head)), ov.max_row)

    hb = wb.create_sheet('Historical_Baseline')
    kv_sheet(hb, [('Historical X-axis baseline (16 Nov 2026, real arm) — values as recorded, kept unchanged', HISTORICAL_BASELINE),
                  ('Settings found in that run\'s files', [('profile', 'trapezoid 50 mm/s, 100 mm/s^2 (run report), NOT 40/80', ''),
                                                          ('pre-motion', 'ramp 1.008 s + hold 0.504 s, points every 24 ms', ''),
                                                          ('flow', 'case 2: line from the reached start; app read before and after', '')])])
    for name, g, d, s in sheets:
        tag = ('%s_%s' % (name.replace('circle', 'C').replace('axis', 'A'), g[:4]))[:24]
        ws = wb.create_sheet(tag + '_Sum')
        mh, mr = read_csv_rows(os.path.join(d, 'dataset', 'Milestone_Poses.csv'))
        kv_sheet(ws, summary_sections(s['experiment'], s['results'], s.get('source', {}), s.get('lag', {'lag_s': None}),
                                      [dict(zip(mh, r)) for r in mr]))
        table_sheet(wb, tag + '_Mile', mh, mr)
        h, r = read_csv_rows(os.path.join(d, 'dataset', 'Error_Analysis.csv'))
        table_sheet(wb, tag + '_Err', h, r, '0.0000', widths={'quantity': 60})
        h, r = read_csv_rows(os.path.join(d, 'dataset', 'Common_Timeline_20ms.csv'))
        table_sheet(wb, tag + '_20ms', h, r, '0.0000')
        h, r = read_csv_rows(os.path.join(d, 'dataset', 'QC_Checks.csv'))
        table_sheet(wb, tag + '_QC', h, r, widths={'check': 50, 'detail': 110})
    wb.save(out_path)
    return out_path


def templates(root=ROOT):
    """Empty workbooks (same schema) for the experiments that have no REAL (or historical) run yet."""
    import experiment_record as er
    exps = latest_experiments(root, er.registered_dirs())
    out = []
    tdir = os.path.join(root, 'templates')
    os.makedirs(tdir, exist_ok=True)
    for kind, key in EXPERIMENTS:
        if any(((kind, key), g) in exps for g in ('real', 'historical')):
            continue
        wb = Workbook(); ws = wb.active; ws.title = 'Summary'
        kv_sheet(ws, [('TEMPLATE — experiment %s %s not run on the real arm yet' % (kind, key),
                       [('status', 'NOT RUN', ''), ('how to fill it', 'run the command in validation_results/README and rebuild', '')])])
        table_sheet(wb, 'Milestone_Poses', tdx.MILESTONE_COLS, [])
        table_sheet(wb, 'Common_Timeline_20ms', tdx.COMMON_COLS, [])
        table_sheet(wb, 'Raw_Planned', ['t_cmd_s', 'x_plan_mm', 'y_plan_mm', 'z_plan_mm', 'rx_plan_deg', 'ry_plan_deg', 'rz_plan_deg'], [])
        table_sheet(wb, 'Raw_Commanded', ['k', 't_cmd_s'] + ['J%d_cmd_deg' % j for j in range(1, 7)] + ['phase_code'], [])
        table_sheet(wb, 'Raw_Actual', ['source', 't_s', 'recv_monotonic_s', 'ros_stamp_s'] + ['J%d_actual_deg' % j for j in range(1, 7)], [])
        table_sheet(wb, 'Resampling_Info', ['item', 'value'], [])
        table_sheet(wb, 'Error_Analysis', ['quantity', 'unit', 'n', 'max', 'min', 'mean', 'rms', 'std', 'max_abs'], [])
        table_sheet(wb, 'QC_Checks', ['no', 'check', 'result', 'detail'], [])
        wb.create_sheet('Charts')['A1'] = 'Charts appear when the experiment has data.'
        p = os.path.join(tdir, 'TEMPLATE_' + workbook_name(kind, key))
        wb.save(p)
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exp_dirs', nargs='*')
    ap.add_argument('--master', nargs='?', const=ROOT, metavar='ROOT')
    a = ap.parse_args()
    for d in a.exp_dirs:
        print('workbook: %s' % experiment_workbook(d))
    if a.master:
        print('master  : %s' % master_workbook(a.master))
        for p in templates(a.master):
            print('template: %s' % p)


if __name__ == '__main__':
    main()
