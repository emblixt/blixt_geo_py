import os
import unittest

# Imported before any plots are made. Set BLIXT_SHOW_PLOTS=1 to view the plots, see plot_settings.py
import blixt_geo_py.unit_tests.plot_settings  # noqa: F401
from copy import deepcopy

import numpy as np
from bokeh.models import ColumnDataSource, Div, GridPlot
from bokeh.plotting import figure, show, row, column

from blixt_geo_py import Q_
from blixt_geo_py.core.seismic import SeismicTraces, test_data_length
from blixt_geo_py.plotting.log_plotter import (LogPlotter, LogColumn, Line, WellPlotter, create_column_figure,
                                               add_strat_table, get_grid_plot, find_figures)

test_file_dir = str(os.path.dirname(__file__).replace(
    'blixt_geo_py\\unit_tests',
    'test_data'))
project_table = os.path.join(test_file_dir.replace('test_data', 'excels'), 'project_table.xlsx')


def make_test_data():
    # Builds some line objects using a common CDS
    from blixt_geo_py.unit_tests.test_cross_plotter import make_data_sources
    ds1, ds2, wis, cutoffs = make_data_sources()
    cds = ds1.cds
    line1 = Line(x='var_one', y='md', cds=cds, style=ds1.templates['var_one'])
    line2 = Line(x='var_two', y='md', cds=cds, style=ds1.templates['var_two'])
    line3 = Line(x='var_three', y='md', cds=cds, style=ds1.templates['var_three'])
    return cds, line1, line2, line3, wis, cutoffs

def make_well_data():
    from blixt_geo_py.core.well import Well
    from blixt_geo_py.core.core import LogTable, CutoffRule, Cutoffs
    las_file3 = os.path.join(test_file_dir, "Well F.las")
    log_table = LogTable({
        'P velocity': ['Vp_dry', 'Vp_Sg08'],
        'Porosity': ['PHIE'],
        'Volume': ['VSH']
    })
    rule1 = CutoffRule('vp_dry', '>', Q_(3000, 'm/s'))
    rule2 = CutoffRule('phie', '<', Q_(0.1, ''))
    rule3 = CutoffRule('vsh', '>', Q_(0.4, ''))
    well = Well()
    well.read_las(las_file3, log_table=log_table, template_file=project_table)
    return well, Cutoffs([rule1, rule2, rule3])

def make_well_d_data():
    # Well D has density, neutron and resistivity (deep, medium & shallow) logs
    from blixt_geo_py.core.well import Well
    from blixt_geo_py.core.core import LogTable
    las_file = os.path.join(test_file_dir, "Well D.las")
    log_table = LogTable({
        'Density': 'den',
        'Neutron density': 'neu',
        'Resistivity': ['rdep', 'rmed', 'rsha']
    })
    well = Well()
    well.read_las(las_file, log_table=log_table, template_file=project_table)
    return well


class TestCases(unittest.TestCase):
    def test_log_plotter1(self):
        lp = LogPlotter()
        print(lp.width)
        lp.width = 600
        print(lp.width)
        self.assertTrue(lp.width == 600)

    def test_line(self):
        cds, line1, line2, line3, wis, cutoffs = make_test_data()
        p1 = figure(title="Line example", x_axis_label="var_one", y_axis_label="md")
        p1.line(x=line1.x, y=line1.y, source=line1.cds, **line1.line_args)
        self.assertIsInstance(line1, Line)

        cds2 = ColumnDataSource(dict(deepcopy(cds.data)))
        cds2.data[line1.x][line1.cds.data[line1.x] > 10.1] = np.nan
        cds2.data[line1.y][line1.cds.data[line1.x] > 10.1] = np.nan
        p2 = figure(title="Masked line example", x_axis_label="x", y_axis_label="y")
        p2.line(x=line1.x, y=line1.y, source=cds2, **line1.line_args)

        show(row(p1, p2))

    def test_column_with_lines(self):
        _, line1, line2, line3, _, _ = make_test_data()
        c1 = LogColumn('c1', lines=[line1, line2, line3])

        p = create_column_figure(c1, None, None, 300, 600, True, True, True, None)
        show(p)
        # print(inspect.getmembers(p.children[0].y_range))
        self.assertTrue(True)

    def test_two_column_plot(self):
        _, line1, line2, line3, _, _ = make_test_data()
        lp = LogPlotter(width=800, height=1000)
        c2 = LogColumn('c2', lines=[line1, line2])
        c1 = LogColumn('c1', lines=[line1, line2, line3], rel_width=2)
        lp.columns = [c2, c1]
        show(lp.draw())
        self.assertTrue(True)

    def test_cutoffs(self, unit_test=True):
        common_cds, line1, line2, line3, _, cutoffs = make_test_data()
        lp = LogPlotter(width=800, height=1000)
        c2 = LogColumn('c2', lines=[line2])
        c1 = LogColumn('c1', lines=[line2, line3], rel_width=2)
        lp.columns = [c2, c1]
        grid = lp.draw()
        table = lp.add_cutoffs_table(common_cds=common_cds, cutoffs=cutoffs)
        if unit_test:
            show(row(grid, table))
        else:
            return grid, table

    def test_add_settings(self):
        _, line1, line2, line3, _, _ = make_test_data()
        lp = LogPlotter(width=800, height=1000)
        c2 = LogColumn('c2', lines=[line1, line2])
        c1 = LogColumn('c1', lines=[line1, line2, line3], rel_width=2)
        lp.columns = [c2, c1]
        grid = lp.draw()
        settings = lp.add_settings(grid)
        show(row(grid, settings))

    def test_two_column_plot_with_seismic(self):
        _, line1, line2, line3, _, _ = make_test_data()
        # Synthetic AVO traces spanning the same md range as the test lines
        seismic1 = SeismicTraces(y=np.linspace(1000., 2000., test_data_length))
        lp = LogPlotter(width=800, height=1000)
        c2 = LogColumn('c2', lines=[line1, line2])
        c1 = LogColumn('c1', seismic_traces=seismic1, rel_width=2)
        lp.columns = [c2, c1]
        show(lp.draw())
        self.assertTrue(True)

    def test_link_table(self):
        _, line1, line2, line3, wis, _ = make_test_data()
        lp = LogPlotter(width=800, height=1000)
        c3 = LogColumn('c3', rel_width=0.5)
        c2 = LogColumn('c2', lines=[line1, line2])
        c1 = LogColumn('c1', lines=[line2, line3, line1], rel_width=2)
        lp.columns = [c2, c3, c1]
        p = lp.draw()

        print(p.children)

        data_table = add_strat_table(
            p,
            {'name': ['Viking GP', 'Draupne FM', 'Another FM'],
             'top': [1000., 1400., 1630.], 'base': [2600., 1630., 1900.], 'color': ['red', 'blue', 'green'],
             'level': [0, 1, 1]},
            width=800,
            column_index=1
        )
        show(column(p, data_table))
        self.assertTrue(True)

    def test_well_plotter(self):
        well, cutoffs = make_well_data()
        column_content = [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']]
        well_plot = WellPlotter(well, column_content)
        show(well_plot.draw())

    def test_well_plotter_with_cutoffs(self, unit_test=True):
        well, cutoffs = make_well_data()
        column_content = [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']]
        well_plot = WellPlotter(well, column_content)
        grid = well_plot.draw()
        table = well_plot.add_cutoffs_table(cutoffs)
        if unit_test:
            show(row(grid, table))
            return None
        else:
            return grid, table

    def test_classification_table(self):
        # The classes of the classification table mask the data of all logs, in the browser, and the full curves
        # are shown dimmed below
        from bokeh.models import CustomJS, DataTable, GlyphRenderer
        from bokeh.models.glyphs import Line as LineGlyph
        from blixt_geo_py.core.core import CutoffRule, Cutoffs
        from blixt_geo_py.plotting.log_plotter import add_classification_table, get_grid_plot
        well, cutoffs = make_well_data()
        well_plot = WellPlotter(well, [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']])
        layout = well_plot.draw(title=well.name)
        original = {_k: np.array(_v, dtype=float) for _k, _v in well_plot.cds.data.items()
                    if np.issubdtype(np.asarray(_v).dtype, np.number)}
        # Add a rule in km/s, to test the conversion to the units of the log (m/s)
        rules = Cutoffs(cutoffs.cutoffs + [CutoffRule('vp_dry', '<', Q_(5., 'km/s'), name='Fast')])
        table = well_plot.add_cutoffs_table(rules)

        # A rules table and a classes table: the Cutoffs object is one class with all its rules
        sources = [_t.source for _t in table.select({'type': DataTable})]
        rules_cds = [_s for _s in sources if 'operator' in _s.data][0]
        classes_cds = [_s for _s in sources if 'rules' in _s.data][0]
        self.assertEqual(len(rules.cutoffs), len(rules_cds.data['name']))
        self.assertListEqual([rules_cds.data['name']], classes_cds.data['rules'])
        # No class is used to start with, so the data is not changed
        self.assertFalse(any(classes_cds.data['use']))
        for _k, _v in original.items():
            np.testing.assert_array_equal(_v, np.array(well_plot.cds.data[_k], dtype=float), _k)

        # Each line gets a dimmed copy of the full curve, below it, hidden until a rule is used
        figures = [_c[0] for _c in get_grid_plot(layout).children]
        lines = [_r for _f in figures for _r in _f.renderers
                 if isinstance(_r, GlyphRenderer) and isinstance(_r.glyph, LineGlyph)]
        data_lines = [_r for _r in lines if _r.data_source is well_plot.cds]
        dimmed = [_r for _r in lines if _r.data_source is not well_plot.cds]
        self.assertEqual(4, len(data_lines))
        self.assertEqual(len(data_lines), len(dimmed))
        self.assertTrue(all(_r.level == 'underlay' and not _r.visible for _r in dimmed))
        self.assertListEqual(sorted(_r.glyph.x for _r in data_lines), sorted(_r.glyph.x for _r in dimmed))
        # A line on an extra x range (the second log of a column) keeps its x range
        self.assertListEqual(sorted(_r.x_range_name for _r in data_lines), sorted(_r.x_range_name for _r in dimmed))

        # The mask is applied in the browser, whenever a rule or a class is changed, added or deleted
        for _cds in [rules_cds, classes_cds]:
            callbacks = [_c for _event in ['patching', 'change:data']
                         for _c in _cds.js_property_callbacks.get(_event, [])
                         if isinstance(_c, CustomJS) and 'dimmed' in _c.args]
            self.assertEqual(2, len(callbacks))
        apply_rules = callbacks[0]
        self.assertIs(classes_cds, apply_rules.args['classes'])
        self.assertIs(well_plot.cds, apply_rules.args['data'])
        self.assertListEqual(['md'], apply_rules.args['y_columns'])
        # The limits are converted to the units of the logs: km/s to m/s
        # (the table writes the units of the rules like pint does, e.g. 'km / s')
        conversions = {(_c[0], _c[1]): (_c[2], _c[3]) for _c in apply_rules.args['conversions']}
        self.assertIn('km / s', rules_cds.data['units'])
        self.assertAlmostEqual(1000., conversions[('vp_dry', 'km / s')][1])
        self.assertAlmostEqual(0., conversions[('vp_dry', 'km / s')][0])
        self.assertAlmostEqual(1., conversions[('vp_dry', 'm / s')][1])
        # Dimensionless limits are used as they are for fractions
        self.assertEqual((0., 1.), conversions[('phie', '')])
        # A unit of another dimension can't be converted, so a rule using it is ignored
        self.assertNotIn(('phie', 'm / s'), conversions)

        # The lines to mask are found in the plot when they share one data source. Several Cutoffs objects give one
        # class each
        from blixt_geo_py.core.core import ClassificationTable
        shale = Cutoffs([CutoffRule('vsh', '>', Q_(0.6, ''))], name='Shale')
        both = add_classification_table(well_plot.draw(), [cutoffs, shale])
        classes = [_t.source for _t in both.select({'type': DataTable}) if 'rules' in _t.source.data][0]
        self.assertListEqual(['Class 1', 'Shale'], classes.data['name'])
        # A ClassificationTable can be given, e.g. to share it with a CrossPlotter
        ct = ClassificationTable(cutoffs)
        shared = add_classification_table(well_plot.draw(), ct)
        self.assertIn(ct.cds, [_t.source for _t in shared.select({'type': DataTable})])
        with self.assertRaises(RuntimeError):
            WellPlotter(well, [['vsh']]).add_cutoffs_table(cutoffs)  # before draw()

    def test_well_plotter_with_settings(self):
        well, cutoffs = make_well_data()
        column_content = [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']]
        well_plot = WellPlotter(well, column_content)
        grid = well_plot.draw(title=well.name)
        settings_table = well_plot.add_settings(grid)
        show(row(grid, settings_table))

    def test_well_plotter_columns(self):
        well, cutoffs = make_well_data()
        # One column of log names for each column in the plot
        well_plot = WellPlotter(well, [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']], buffer=50.)
        self.assertIsInstance(well_plot, WellPlotter)
        self.assertEqual(3, len(well_plot.columns))

    def test_well_plotter_resistivity_log_scale(self):
        well = make_well_d_data()
        # Density & neutron in the first column, the resistivity logs in the second column on a logarithmic scale
        column_content = [['den', 'neu'], ['rdep', 'rmed', 'rsha']]
        well_plot = WellPlotter(well, column_content, scales=['linear', 'log'])
        self.assertEqual(2, len(well_plot.columns))
        self.assertEqual(['linear', 'log'], [_c.scale for _c in well_plot.columns])
        grid = well_plot.draw(title=well.name)
        show(grid)

    def test_well_plotter_title(self):
        well = make_well_d_data()
        well_plot = WellPlotter(well, [['den', 'neu'], ['rdep', 'rmed', 'rsha']], scales=['linear', 'log'])
        # Without a title, draw() returns the gridplot
        self.assertIsInstance(well_plot.draw(), GridPlot)
        # With a title, it is one Div centered over all columns, and the columns themselves have no title
        layout = well_plot.draw(title=well.name)
        title_div, grid = layout.children
        self.assertIsInstance(title_div, Div)
        self.assertIn(well.name, title_div.text)
        self.assertIn('text-align:center', title_div.text)
        self.assertIs(grid, get_grid_plot(layout))
        figures = find_figures(grid)
        self.assertEqual(2, len(figures))
        self.assertEqual(sum([_f.width for _f in figures]), title_div.width)
        for _f in figures:
            self.assertTrue(_f.title is None or _f.title.text in [None, ''])
        show(layout)

    def test_well_plotter_ext_toolbar(self):
        well, cutoffs = make_well_data()
        column_content = [['vsh'], ['phie'], ['vp_dry', 'vp_sg08']]
        well_plot = WellPlotter(well, column_content, rel_widths=[1., 1., 1.])
        show(well_plot.draw_ext_toolbar())

    def test_tables_shared_with_cross_plotter(self):
        # The same pattern as the CrossPlotter: draw(), then add_cutoffs_table() and add_interval_table(), which
        # can be given the tables of a CrossPlotter to share them
        from bokeh.models import DataTable
        from blixt_geo_py.core.core import Intervals
        from blixt_geo_py.plotting.cross_plotter import CrossPlotter
        well, cutoffs = make_well_data()
        wis = Intervals()
        wis.read_blixt_tops(project_table)

        ds = well.data_source()
        xp = CrossPlotter({ds.name: ds}, x='vp_dry', y='phie')
        xp.draw(xp.cds)
        xp.add_cutoffs_table(cutoffs)
        xp.add_interval_table(wis)

        well_plot = WellPlotter(well, [['vsh'], [], ['phie']], rel_widths=[1., 0.3, 1.])
        with self.assertRaises(RuntimeError):
            well_plot.add_interval_table(wis)  # before draw()
        well_plot.draw(title=well.name)
        cutoffs_layout = well_plot.add_cutoffs_table(xp.cutoffs_table)
        self.assertIn(xp.cutoffs_table.cds, [_t.source for _t in cutoffs_layout.select({'type': DataTable})])
        # The well name is the one of the WellPlotter
        intervals_table = well_plot.add_interval_table(xp.interval_table, column_index=1)
        self.assertEqual(wis.get_intervals_dict(well.name)['name'], list(intervals_table.source.data['name']))
        # Linked with the intervals of the CrossPlotter, which start unused
        self.assertFalse(any(intervals_table.source.data['visible']))
        # An Intervals, or a dict, gives intervals of its own
        own = well_plot.add_interval_table(wis)
        self.assertTrue(all(own.source.data['visible']))

        # LogPlotter takes the data source as an optional argument
        common_cds, line1, line2, _, _, cutoffs = make_test_data()
        lp = LogPlotter(columns=[LogColumn('c1', lines=[line1, line2])])
        lp.draw()
        layout = lp.add_cutoffs_table(cutoffs)
        rules_cds = [_t.source for _t in layout.select({'type': DataTable}) if 'operator' in _t.source.data][0]
        self.assertEqual(len(cutoffs.cutoffs), len(rules_cds.data['name']))

    def test_well_plotter_with_strat_table(self):
        from blixt_geo_py.core.core import Intervals
        well, cutoffs = make_well_data()
        wis = Intervals()
        wis.read_blixt_tops(project_table)

        # Create a four-column plot
        column_content = [['vsh'], [], ['phie'], ['vp_dry', 'vp_sg08']]
        well_plot = WellPlotter(well, column_content, rel_widths=[1., 0.3, 1., 1.])
        # The title is centered over all columns, and add_strat_table() finds the gridplot below it
        layout = well_plot.draw(title=well.name)
        data_table = add_strat_table(layout,
                                     stratigraphy=wis.get_intervals_dict(well.name), width=800, column_index=1)
        show(column(layout, data_table))

    def test_strat_table_from_working_intervals(self):
        # add_strat_table() takes a dict, an Intervals or a WorkingIntervalsTable, and with the latter the Show
        # checkboxes are linked with the working intervals table, e.g. the one of a CrossPlotter
        from bokeh.models import CustomJS
        from blixt_geo_py.core.core import Intervals, WorkingIntervalsTable
        well, _ = make_well_data()
        wis = Intervals()
        wis.read_blixt_tops(project_table)

        def plot():
            return WellPlotter(well, [['vsh'], [], ['phie']], rel_widths=[1., 0.3, 1.]).draw(title=well.name)

        as_dict = wis.get_intervals_dict(well.name)
        keys = list(as_dict)
        self.assertGreater(len(as_dict['name']), 1)
        from_dict = add_strat_table(plot(), as_dict, column_index=1)
        # The dictionary of the caller is not changed
        self.assertListEqual(keys, list(as_dict))
        # The table columns are shared with WorkingIntervalsTable
        self.assertListEqual(['Show', 'Stratigraphy', 'Level', 'Top [m MD]', 'Base [m MD]', 'Color', 'Line style',
                              'Line width', 'Font size'], [_c.title for _c in from_dict.columns])
        color_column = [_c for _c in from_dict.columns if _c.field == 'color'][0]
        self.assertEqual(WorkingIntervalsTable.color_formatter().template, color_column.formatter.template)

        # The same table from the Intervals and the well name
        from_intervals = add_strat_table(plot(), wis, well_name=well.name, column_index=1)
        for _key in ['name', 'top', 'base', 'visible', 'color', 'level']:
            self.assertListEqual(list(from_dict.source.data[_key]), list(from_intervals.source.data[_key]), _key)
        with self.assertRaises(ValueError):
            add_strat_table(plot(), wis)
        with self.assertRaises(TypeError):
            add_strat_table(plot(), ['not', 'a', 'stratigraphy'])

        # Linked with a WorkingIntervalsTable: the intervals start with its Show state ...
        table = WorkingIntervalsTable(wis, set_all_active=False)
        first = as_dict['name'][0]
        table.cds.data['use'] = [_n == first for _n in table.cds.data['name']]
        linked = add_strat_table(plot(), table, well_name=well.name, column_index=1)
        self.assertListEqual([_n == first for _n in linked.source.data['name']],
                             [bool(_v) for _v in linked.source.data['visible']])
        _well_intervals = table.well_intervals(well.name)
        self.assertDictEqual({_n: _n == first for _n in as_dict['name']},
                             dict(zip(_well_intervals['name'], _well_intervals['visible'])))

        # ... and are linked both ways in the browser, through the 'patching' events of the two data sources
        def links(_cds, _arg):
            return [_c for _c in _cds.js_property_callbacks.get('patching', [])
                    if isinstance(_c, CustomJS) and _arg in _c.args]
        to_strat = links(table.cds, 'strat')
        to_intervals = links(linked.source, 'wis')
        self.assertEqual(1, len(to_strat))
        self.assertEqual(1, len(to_intervals))
        self.assertIs(linked.source, to_strat[0].args['strat'])
        self.assertIs(table.cds, to_intervals[0].args['wis'])
        self.assertIn('patch(', to_strat[0].code)
        self.assertIn('patch(', to_intervals[0].code)
        # A second well plot linked to the same table gets its own link
        add_strat_table(plot(), table, well_name=well.name, column_index=1)
        self.assertEqual(2, len(links(table.cds, 'strat')))
        # Without a link, the table has none
        self.assertEqual(0, len(links(from_intervals.source, 'wis')))
