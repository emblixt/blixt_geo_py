import os
import shutil
import tempfile
import unittest

# Imported before any plots are made. Set BLIXT_SHOW_PLOTS=1 to view the plots, see plot_settings.py
import blixt_geo_py.unit_tests.plot_settings  # noqa: F401

import numpy as np
from bokeh.models import DataTable, Tabs
from bokeh.io import reset_output
from bokeh.plotting import show, output_file
from openpyxl import load_workbook

from blixt_geo_py import Q_
from blixt_geo_py.core.core import CutoffRule, Cutoffs, LogTable
from blixt_geo_py.core.fluids_and_minerals import (load_fluid_specs, load_substitution_cases, read_sheet_table,
                                                   FLUID_MIXTURES_REQUIRED, MINERAL_MIXTURES_REQUIRED)
from blixt_geo_py.core.project import Project
from blixt_geo_py.analysis.fluid_substitution_dialog import FluidSubstitutionDialog, ROW_COLORS, combo_key

project_dir = str(os.path.dirname(__file__).replace('blixt_geo_py\\blixt_geo_py\\unit_tests', ''))
project_table = os.path.join(project_dir, 'blixt_geo_py\\excels\\project_table.xlsx')

pvt_table = dict(
    pressure=Q_([10., 15., 20., 25., 30., 35., 40., 45., 50.], 'MPa'),
    rho=Q_([0.12, 0.18, 0.25, 0.31, 0.38, 0.45, 0.52, 0.58, 0.64], 'g/cc'),
    k=Q_([0.020, 0.035, 0.055, 0.080, 0.110, 0.145, 0.185, 0.230, 0.28], 'GPa')
)
log_table = LogTable({'P velocity': 'vp_dry', 'S velocity': 'vs_dry', 'Density': 'rho_dry',
                      'Porosity': 'phie', 'Volume': 'vcl'})


def all_cells(file_name: str, sheets: list[str] | None = None) -> dict:
    """
    Returns {(sheet, row, column): value} of all non-empty cells in the workbook
    """
    wb = load_workbook(file_name)
    _out = {}
    for ws in wb.worksheets:
        if sheets is not None and ws.title not in sheets:
            continue
        for _row in ws.iter_rows():
            for _c in _row:
                if _c.value is not None:
                    _out[(ws.title, _c.row, _c.column)] = _c.value
    return _out


def field_of(sheet, header: str) -> str:
    return {_h: _f for _f, _h in sheet.headers.items()}[header]


def column_of(sheet, header: str) -> list:
    return list(sheet.cds.data[field_of(sheet, header)])


def summary(cases) -> list:
    return [(c.well.upper(), c.interval, c.tag, c.cutoffs,
             [(x.mother_name, x.type.lower(), x.volume.mode, x.volume.value) for x in c.initial],
             [(x.mother_name, x.type.lower(), x.volume.mode, x.volume.value) for x in c.final]) for c in cases]


def sorted_summary(cases) -> list:
    return sorted(summary(cases), key=str)


def n_changed(well, log_name: str) -> int:
    """
    Returns the number of samples where the fluid substituted log differs from vp_dry
    """
    _vp = well.get_log_curve('vp_dry').data.magnitude
    _fs = well.get_log_curve(log_name).data.magnitude
    return int(np.sum(np.isfinite(_vp) & np.isfinite(_fs) & ~np.isclose(_vp, _fs)))


class FluidSubstitutionDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp = Project(name='FluidSubDialog', project_table=project_table,
                     working_dir=os.path.join(project_dir, 'blixt_geo_py'))
        wp.load_all_wells()
        cls.wells = {_w.name.upper(): _w for _w in wp.wells}
        cls.wis = wp.load_all_wis()
        cutoffs = Cutoffs(cutoffs=[CutoffRule('Volume', '<', Q_(0.5, '')),
                                   CutoffRule('Porosity', '>', Q_(0.1, ''))], name='sst')
        cls.cutoffs = cutoffs.use_log_table(log_table)
        shale = Cutoffs(cutoffs=[CutoffRule('Volume', '>=', Q_(0.5, ''))], name='shale')
        cls.shale = shale.use_log_table(log_table)

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.project_table = os.path.join(self.tmp_dir, 'project_table.xlsx')
        shutil.copy2(project_table, self.project_table)
        self.dialog = FluidSubstitutionDialog(self.project_table, self.wells, log_table, self.wis,
                                              cutoffs=[self.cutoffs, self.shale], pvt_table=pvt_table,
                                              results_folder=self.tmp_dir)
        self.dialog.draw()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def set_column(self, sheet, header: str, values: list):
        sheet.cds.data[field_of(sheet, header)] = values

    def test_tables(self):
        fluids = self.dialog.fluids
        self.assertEqual(fluids.names, list(load_fluid_specs(project_table)))
        self.assertEqual(fluids.select.value, 'Default')
        self.assertEqual(fluids.cds.data[field_of(fluids, 'Calculation method')], ['Batzle and Wang'])
        self.assertEqual(fluids.cds.data[field_of(fluids, 'Salinity [ppm]')], [70000.])
        self.assertIn('Shale', self.dialog.minerals.names)

        # Only the Use = Yes rows, Well and Interval first, no Use column, and the Cutoffs after Volume fraction
        mix = read_sheet_table(project_table, 'Fluid mixtures', FLUID_MIXTURES_REQUIRED)
        _mix = self.dialog.fluid_mixtures
        headers = list(_mix.headers.values())
        self.assertEqual(headers[:2], ['Well name', 'Interval name'])
        self.assertNotIn('Use', headers)
        self.assertEqual(headers.index('Cutoffs'), headers.index('Volume fraction') + 1)
        self.assertEqual(len(_mix), int((mix['Use'] == 'Yes').sum()))
        self.assertEqual(len(_mix.hidden), int(mix['Use'].notna().sum()) - len(_mix))
        # The well names are spelled as in the wells, and numbers are shown as text
        self.assertEqual(set(column_of(_mix, 'Well name')), {'WELL_F'})
        self.assertIn('0.2', column_of(_mix, 'Volume fraction'))
        self.assertEqual(list(self.dialog.mineral_mixtures.headers.values())[:2], ['Well name', 'Interval name'])

        # Sorted by well and interval, and the background alternates between consecutive combos
        combos = [combo_key(*_c) for _c in _mix.combos()]
        self.assertEqual(combos, sorted(combos))
        bg = list(_mix.cds.data['bg'])
        self.assertEqual(bg[0], ROW_COLORS[0])
        for _i in range(1, len(combos)):
            self.assertEqual(bg[_i] == bg[_i - 1], combos[_i] == combos[_i - 1])
        # All fluid mixtures have a mineral mixture
        self.assertEqual(set(_mix.cds.data['bad']), {''})
        self.assertEqual(self.dialog.missing_minerals(), [])

    def test_cases_as_loaders(self):
        # Without edits, the cases of the dialog are the same as the cases read from the project table
        fluid_cases, mineral_cases = self.dialog.cases()
        self.assertEqual(sorted_summary(fluid_cases), sorted_summary(load_substitution_cases(project_table)))
        self.assertEqual(sorted_summary(mineral_cases),
                         sorted_summary(load_substitution_cases(project_table, from_fluid_mixture=False)))

    def test_mineral_follows_fluid(self):
        minerals = self.dialog.mineral_mixtures
        self.assertEqual(self.dialog.mineral_options(),
                         {'Well name': ['WELL_F'], 'Interval name': ['Sand D', 'Sand E', 'Sand F']})
        self.assertEqual(minerals.editors['Interval name'].options, ['Sand D', 'Sand E', 'Sand F'])

        # Move the Sand D fluid mixtures to Shale C, which has no mineral mixture
        _mix = self.dialog.fluid_mixtures
        intervals = column_of(_mix, 'Interval name')
        self.set_column(_mix, 'Interval name', ['Shale C' if _i == 'Sand D' else _i for _i in intervals])
        bad = [_b == '1' for _b in _mix.cds.data['bad']]
        self.assertEqual(bad, [_i == 'Sand D' for _i in intervals])
        self.assertEqual(self.dialog.missing_minerals(), [('WELL_F', 'Shale C')])
        self.assertIn('Shale C', minerals.editors['Interval name'].options)
        self.assertNotIn('Sand D', minerals.editors['Interval name'].options)
        self.assertIsNone(self.dialog.run())
        self.assertIn('WELL_F Shale C', self.dialog._message.text)

        # An interval that is not in the well is marked too
        self.set_column(_mix, 'Interval name', ['Abenaki' if _i == 'Sand D' else _i for _i in intervals])
        self.assertEqual([_b == '1' for _b in _mix.cds.data['bad_interval']], [_i == 'Sand D' for _i in intervals])

        # A mineral mixture for the new interval removes the mark
        minerals.cds.selected.indices = [0]
        minerals.add_row()
        self.set_column(minerals, 'Interval name', ['Abenaki'] + column_of(minerals, 'Interval name')[1:])
        self.assertEqual(set(_mix.cds.data['bad']), {''})

    def test_hidden_mineral_rows(self):
        # Delete the Sand E fluid mixtures and save. The next time, the Sand E mineral mixtures are hidden, but kept
        _mix = self.dialog.fluid_mixtures
        self.assertIn('Sand E', column_of(self.dialog.mineral_mixtures, 'Interval name'))
        _mix.cds.selected.indices = [_i for _i, _int in enumerate(column_of(_mix, 'Interval name')) if _int == 'Sand E']
        _mix.delete_rows()
        self.dialog.save()
        dialog = FluidSubstitutionDialog(self.project_table, self.wells, log_table, self.wis,
                                         cutoffs=[self.cutoffs])
        self.assertNotIn('Sand E', column_of(dialog.mineral_mixtures, 'Interval name'))
        self.assertIn('Sand E', [_r['Interval name'] for _r in dialog.mineral_mixtures.hidden])
        minerals = read_sheet_table(self.project_table, 'Mineral mixtures', MINERAL_MIXTURES_REQUIRED)
        self.assertIn('Sand E', minerals['Interval name'].tolist())

    def test_select_keeps_edit(self):
        fluids = self.dialog.fluids
        _field = field_of(fluids, 'Salinity [ppm]')
        fluids.cds.patch({_field: [(0, 50000.)]})
        fluids.select.value = 'Brine'
        self.assertEqual(fluids.current, 'Brine')
        self.assertEqual(fluids.cds.data[field_of(fluids, 'Density [g/cm3]')], [1.023])
        fluids.select.value = 'Default'
        self.assertEqual(fluids.cds.data[_field], [50000.])
        self.assertEqual(fluids.changes(), [('Default', 'Salinity [ppm]', 50000.)])

    def test_run(self):
        results = self.dialog.run()
        self.assertIn('WELL_F', results)
        self.assertEqual(set(results['WELL_F']),
                         {'{}_{}'.format(_l, _t) for _l in ('vp_dry', 'vs_dry', 'rho_dry') for _t in ('MyTag', 'Cond')})
        self.assertEqual(self.dialog.column_content('WELL_F')[0], ['vp_dry', 'vp_dry_MyTag', 'vp_dry_Cond'])
        self.assertIsInstance(self.dialog.plots.children[0], Tabs)
        self.assertEqual([_t.title for _t in self.dialog.plots.children[0].tabs], ['WELL_F'])

        # A second run replaces the fluid substituted logs, and uses the edited values
        vp_1 = self.wells['WELL_F'].get_log_curve('vp_dry_MyTag').data.copy()
        _mix = self.dialog.fluid_mixtures
        _field = field_of(_mix, 'Volume fraction')
        # Sand D: 0.9 oil and brine as the complement, changed to 0.2 oil
        _i = _mix.cds.data[_field].index('0.9')
        _mix.cds.patch({_field: [(_i, '0.2')]})
        self.assertIsNotNone(self.dialog.run())
        vp_2 = self.wells['WELL_F'].get_log_curve('vp_dry_MyTag').data
        self.assertFalse((vp_1 == vp_2).all())

    def test_run_without_tag(self):
        _mix = self.dialog.fluid_mixtures
        self.set_column(_mix, 'Tag', ['' if _t == 'MyTag' else _t for _t in column_of(_mix, 'Tag')])
        results = self.dialog.run()
        self.assertIn('vp_dry_fs', results['WELL_F'])
        self.assertIn('rho_dry_Cond', results['WELL_F'])

    def test_cutoffs(self):
        # Without cutoffs the whole interval is fluid substituted, with the sand cutoffs only the sands
        _mix = self.dialog.fluid_mixtures
        self.dialog.run()
        n_whole = n_changed(self.wells['WELL_F'], 'vp_dry_MyTag')
        self.set_column(_mix, 'Cutoffs', ['sst'] * len(_mix))
        self.dialog.run()
        n_sst = n_changed(self.wells['WELL_F'], 'vp_dry_MyTag')
        self.assertGreater(n_sst, 0)
        self.assertLess(n_sst, n_whole)
        self.assertIn('sst', [_c.cutoffs for _c in self.dialog.cases()[0]])

        # An unknown cutoffs is an error
        self.set_column(_mix, 'Cutoffs', ['XXX'] * len(_mix))
        self.assertIsNone(self.dialog.run())
        self.assertIn('The cutoffs XXX', self.dialog._message.text)
        self.set_column(_mix, 'Cutoffs', ['sst'] * len(_mix))

        # The same interval and tag with one mixture in the sand and another in the shale, both write to vp_dry_MyTag
        _data = {_f: list(_v) for _f, _v in _mix.cds.data.items()}
        _copies = [_i for _i, (_int, _tag) in enumerate(zip(column_of(_mix, 'Interval name'), column_of(_mix, 'Tag')))
                   if _int == 'Sand F' and _tag == 'MyTag']
        for _f in _data:
            _data[_f] += [_data[_f][_i] if _f != field_of(_mix, 'Cutoffs') else 'shale' for _i in _copies]
        _mix.cds.data = _data
        cases = [_c for _c in self.dialog.cases()[0] if _c.interval == 'Sand F' and _c.tag == 'MyTag']
        self.assertEqual(sorted(_c.cutoffs for _c in cases), ['shale', 'sst'])
        self.dialog.run()
        self.assertGreater(n_changed(self.wells['WELL_F'], 'vp_dry_MyTag'), n_sst)

    def test_run_error(self):
        _mix = self.dialog.fluid_mixtures
        _mix.add_row()
        _mix.cds.patch({field_of(_mix, 'Fluid name'): [(len(_mix) - 1, 'XXX')]})
        self.assertIsNone(self.dialog.run())
        self.assertIn('red', self.dialog._message.text)
        self.assertIn('XXX', self.dialog._message.text)

    def test_add_and_delete_rows(self):
        _mix = self.dialog.mineral_mixtures
        _n = len(_mix)
        _mix.cds.selected.indices = [0]
        _mix.add_row()
        self.assertEqual(len(_mix), _n + 1)
        self.assertEqual(_mix.shown_rows()[0], _mix.shown_rows()[1])
        self.assertTrue(_mix.changed())
        _mix.delete_rows()
        self.assertEqual(_mix.shown_rows(), _mix.snapshot)
        self.assertFalse(_mix.changed())

    def test_save(self):
        before = all_cells(self.project_table)
        mix_before = read_sheet_table(self.project_table, 'Fluid mixtures', FLUID_MIXTURES_REQUIRED)

        # Edit one fluid cell
        fluids = self.dialog.fluids
        fluids.cds.patch({field_of(fluids, 'Salinity [ppm]'): [(0, 50000.)]})

        # Add a new case, Cond2 in the sand, with the Initial and Final rows of the Cond case
        _mix = self.dialog.fluid_mixtures
        for _order in ('Initial', 'Final'):
            _i = [_j for _j, (_t, _o) in enumerate(zip(column_of(_mix, 'Tag'), column_of(_mix, 'Substitution order')))
                  if _t == 'Cond' and _o == _order][0]
            _mix.cds.selected.indices = [_i]
            _mix.add_row()
            _mix.cds.patch({field_of(_mix, 'Tag'): [(_i + 1, 'Cond2')], field_of(_mix, 'Cutoffs'): [(_i + 1, 'sst')]})

        changes = self.dialog.save()
        self.assertEqual(changes['Fluids'], [('Default', 'Salinity [ppm]', 50000.)])
        self.assertTrue(changes['Fluid mixtures'])
        self.assertFalse(changes['Minerals'])
        self.assertFalse(changes['Mineral mixtures'])
        self.assertTrue(os.path.isfile(self.dialog.backup_file))
        self.assertEqual(self.dialog.save(), {})

        after = all_cells(self.project_table)
        # Only the edited cell and the fluid mixtures differ
        diff = {_k for _k in set(before) | set(after) if before.get(_k) != after.get(_k)}
        self.assertEqual({_k[0] for _k in diff}, {'Fluids', 'Fluid mixtures'})
        self.assertEqual([after[_k] for _k in diff if _k[0] == 'Fluids'], [50000])

        # The Use = No rows are kept, and the Cutoffs column is added
        mix = read_sheet_table(self.project_table, 'Fluid mixtures', FLUID_MIXTURES_REQUIRED)
        self.assertIn('Cutoffs', mix.columns)
        self.assertEqual(int((mix['Use'] == 'No').sum()), int((mix_before['Use'] == 'No').sum()))
        self.assertEqual(int((mix['Use'] == 'Yes').sum()), len(_mix))

        # Read back, the cases are the same as in the dialog, and include the new case
        fluid_cases = load_substitution_cases(self.project_table)
        self.assertEqual(sorted_summary(fluid_cases), sorted_summary(self.dialog.cases()[0]))
        self.assertIn(('Cond2', 'sst'), [(_c.tag, _c.cutoffs) for _c in fluid_cases])
        self.assertEqual(load_fluid_specs(self.project_table)['Default'].params['Salinity [ppm]'], 50000)

        # A new dialog shows the same rows
        dialog = FluidSubstitutionDialog(self.project_table, self.wells, log_table, self.wis, cutoffs=[self.cutoffs])
        self.assertEqual(dialog.fluid_mixtures.shown_rows(), _mix.shown_rows())
        self.assertEqual(len(dialog.mineral_mixtures),
                         int((read_sheet_table(self.project_table, 'Mineral mixtures', MINERAL_MIXTURES_REQUIRED)
                              ['Use'] == 'Yes').sum()))

    def test_export(self):
        self.assertEqual(self.dialog.export(), [])
        self.dialog.run()
        folder = os.path.join(self.tmp_dir, 'las')
        files = self.dialog.export(folder=folder, postfix='TEST')
        self.assertEqual(files, [os.path.join(folder, 'WELL_F_TEST.las')])
        self.assertTrue(os.path.isfile(files[0]))
        # A new export overwrites the file
        os.remove(files[0])
        self.dialog.export(folder=folder, postfix='TEST')
        self.assertTrue(os.path.isfile(files[0]))
        with open(files[0]) as f:
            self.assertIn('VP_DRY_MYTAG', f.read())

    def test_well_plot(self):
        self.dialog.run()
        layout = self.dialog.well_plot('WELL_F')
        grid, tables = layout.children
        # A settings table and a table of the working intervals below the plot
        self.assertEqual(len(tables.children), 2)
        self.assertTrue(all(isinstance(_t, DataTable) for _t in tables.children))
        self.assertIn('vp_dry_MyTag', tables.children[0].source.data['name'])
        self.assertIn('Sand F', tables.children[1].source.data['name'])
        # The fluid substituted lines are named by their log, so the settings table can find them
        renderers = [_r.name for _p in grid.children[1].children for _r in getattr(_p[0], 'renderers', [])]
        self.assertIn('vp_dry_MyTag', renderers)

    def test_widget(self):
        dialog = FluidSubstitutionDialog(self.project_table, self.wells, log_table, self.wis,
                                         cutoffs=[self.cutoffs], pvt_table=pvt_table)
        widget = dialog.widget()
        self.assertEqual(len(widget.elements), 1)
        dialog.run()
        output_file(os.path.join(self.tmp_dir, 'fluid_substitution_dialog.html'))
        try:
            show(widget)
        finally:
            # The temporary folder is deleted, so later tests must not write their html to it
            reset_output()


if __name__ == '__main__':
    unittest.main()
