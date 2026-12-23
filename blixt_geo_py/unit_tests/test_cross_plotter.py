import os
import unittest

# Imported before any plots are made. Set BLIXT_SHOW_PLOTS=1 to view the plots, see plot_settings.py
import blixt_geo_py.unit_tests.plot_settings  # noqa: F401

import numpy as np

from blixt_geo_py.plotting.cross_plotter import CrossPlotter, DataSource

project_dir = str(os.path.dirname(__file__).replace('blixt_geo_py\\blixt_geo_py\\unit_tests', ''))


def make_data_sources(size_1: int = 500, size_2: int = 800):
    from blixt_geo_py.core.core import Template, StratUnit, Interval, Intervals, CutoffRule, Cutoffs
    from blixt_geo_py import Q_
    md1 = Q_(np.linspace(1000., 2000., size_1), 'm')
    md2 = Q_(np.linspace(800., 2500., size_2), 'm')
    l1_1 = Q_(np.random.normal(10., 1., size_1), 'm')
    l1_2 = Q_(np.random.normal(10., 1., size_2), 'm')
    l2_1 = Q_(np.random.normal(100., 1., size_1) + np.linspace(-8, 8, size_1), 'm/s')
    l2_2 = Q_(np.random.normal(100., 1., size_2) + np.linspace(-10, 10, size_2), 'm/s')
    l3 = Q_(np.random.normal(50., 1., size_1), 'kg')
    l4 = Q_(np.random.normal(70., 1., size_2), 'feet')

    template_md = Template(name='md', units='m', marker='circle', fill_color='red')
    template_one = Template(name='var_one', units='m', min=5., max=15., marker='circle', fill_color='red')
    template_two = Template(name='var_two', units='m/s', min=90., max=110., marker='square', fill_color='blue')
    template_three = Template(name='var_three', units='kg', min=10., max=80., marker='triangle', fill_color='yellow')
    template_four = Template(name='var_four', units='feet', min=30., max=90., marker='hex', fill_color='green')

    data_one = dict(md=md1, var_one=l1_1, var_two=l2_1, var_three=l3)
    data_two = dict(md=md2, var_one=l1_2, var_two=l2_2, var_four=l4)
    templates_one = {_x.name: _x for _x in [template_md, template_one, template_two, template_three]}
    templates_two = {_x.name: _x for _x in [template_md, template_one, template_two, template_four]}

    ds1 = DataSource(name='one', data=data_one, templates=templates_one)
    ds2 = DataSource(name='two', data=data_two, templates=templates_two)

    wis = Intervals(
        name='test', intervals=[
            Interval( well='one', top=Q_(1350, 'm'), base=Q_(1450, 'm'), interval_info=StratUnit('wi_1', 1)),
            Interval( well='one', top=Q_(1550, 'm'), base=Q_(1750, 'm'), interval_info=StratUnit('wi_2', 1)),
            Interval( well='two', top=Q_(1500, 'm'), base=Q_(1900, 'm'), interval_info=StratUnit('wi_1', 1)),
            Interval( well='two', top=Q_(1100, 'm'), base=Q_(1450, 'm'), interval_info=StratUnit('wi_2', 1)),
            Interval(well='two', top=Q_(850, 'm'), base=Q_(1550, 'm'), interval_info=StratUnit('wi_3', 1))
        ] )

    rule1 = CutoffRule('var_one', '>', Q_(10, 'm'))
    rule2 = CutoffRule('var_two', '<', Q_(101, 'm/s'))
    cutoffs = Cutoffs(cutoffs=[rule1, rule2])

    return ds1, ds2, wis, cutoffs


class TestCases(unittest.TestCase):
    def test_data_cds(self):

        small = True
        if small:
            ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        else:
            ds1, ds2, wis, cutoffs = make_data_sources()

        xp = CrossPlotter({_s.name:_s for _s in [ds1, ds2]})
        # print(xp.all_variables)
        # print(xp.common_variables)
        # print(xp.templates)
        print(len(xp), xp.all_variables, xp.common_variables, xp.common_units)
        d = xp.cds
        _dict = dict(d.data)
        for _key, _item in _dict.items():
            print(_key, _item[:5], _item[-5:], len(_item))
        print('XXX')
        # _d = add_x_y_to_cds(_dict, x='var_one', y='var_two')
        # for _key, _item in _d.items():
        #     print(_key, _item[:5], _item[-5:], len(_item))
        # xp.show_plot('C:\\Users\marte\Downloads\plot.html')
        xp.show_plot(d, os.path.join(project_dir, 'blixt_geo_py\\results_folder\\plot.html'))

    def test_from_las(self):
        from blixt_geo_py.core.well import Well
        las_fileA = os.path.join(project_dir, "blixt_geo_py\\test_data\\Well A.las")
        w = Well()
        w.read_las(las_fileA, True)
        xp = CrossPlotter(
            {w.name: w.data_source()}
        )
        cds = xp.cds
        xp.show_plot(cds, os.path.join(project_dir, 'blixt_geo_py\\results_folder\\plot.html'))

    def test_from_well(self):
        from blixt_geo_py.core.project import Project
        from blixt_geo_py.core.core import LogTable, Intervals

        project_table = os.path.join(project_dir, 'blixt_geo_py\\excels\\project_table.xlsx')

        project = Project(
            name='testing',
            working_dir= os.path.join(project_dir, 'blixt_geo_py'),
            project_table=project_table
        )
        log_table = LogTable({'Density': 'rho_dry', 'P velocity': 'vp_dry', 'S velocity': 'vs_dry',
                              'Porosity': 'PHIE', 'Volume': 'VCL'})

        wis = Intervals()
        wis.read_blixt_tops(project.project_table)

        project.load_all_wells(log_table=log_table)
        assert project.wells is not None
        # print([(w.name, list(w.style.keys()), w.style.full_name) for w in project.wells])
        xp = CrossPlotter(
            {w.name: w.data_source() for w in project.wells}
        )
        cds = xp.cds
        xp.show_plot(cds, os.path.join(project_dir, 'blixt_geo_py\\results_folder\\plot.html'))

    def test_data_classification(self):
        ds1, ds2, wis, cutoffs = make_data_sources()

        xp = CrossPlotter({_s.name:_s for _s in [ds1, ds2]})
        d_cds = xp.cds

        xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask = xp.draw(d_cds)
        cutoffs_layout = xp.add_cutoffs_table(cutoffs)

        return xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask, cutoffs_layout

    def test_working_intervals(self):
        ds1, ds2, wis, cutoffs = make_data_sources()
        xp = CrossPlotter({_s.name:_s for _s in [ds1, ds2]})
        d_cds = xp.cds

        xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask = xp.draw(d_cds)
        intervals_layout = xp.add_interval_table(wis)

        return xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask, intervals_layout

    def test_both(self):
        small = True
        if small:
            ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        else:
            ds1, ds2, wis, cutoffs = make_data_sources()

        xp = CrossPlotter({_s.name:_s for _s in [ds1, ds2]})
        d_cds = xp.cds

        xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask = xp.draw(d_cds, verbose=True)
        cutoffs_layout = xp.add_cutoffs_table(cutoffs, verbose=True)
        intervals_layout = xp.add_interval_table(wis, verbose=True)

        return xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask, cutoffs_layout, intervals_layout


    def test_data_source_order(self):
        from blixt_geo_py.plotting.cross_plotter import DataSourceStyle

        ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        data_sources = {_s.name: _s for _s in [ds1, ds2]}
        xp = CrossPlotter(data_sources)
        cds = xp.cds
        xplot, *_ = xp.draw(cds)
        xp.add_data_source_style(cds)

        # One renderer per data source, all sharing the same cds, drawn in the order of the data sources
        self.assertEqual([_r.name for _r in xplot.renderers], ['one', 'two'])
        self.assertTrue(all(_r.data_source is cds for _r in xplot.renderers))
        self.assertEqual([_i.label.value for _i in xplot.legend.items], ['one', 'two'])
        self.assertEqual([_i.renderers for _i in xplot.legend.items], [[_r] for _r in xplot.renderers])

        # The order can be edited in the style table, and it starts out matching the draw order
        style = DataSourceStyle(data_sources)
        self.assertIn('order', [_c.field for _c in style.table_columns()])
        self.assertEqual(list(style.cds.data['order']), [0, 1])

    @staticmethod
    def _apply_masks(apply_mask):
        """Runs the Python callback of the 'Apply masks' button, as a click does"""
        for _callback in apply_mask._event_callbacks['button_click']:
            _callback()

    def test_working_intervals_mask_with_named_sources(self):
        # The data source names are '<well> <LogTable name>', as from Well.data_source() with a named LogTable, and
        # the working intervals know the wells by their well name
        ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        ds1.name, ds1.well_name = 'one virg', 'one'
        ds2.name, ds2.well_name = 'two virg', 'two'
        xp = CrossPlotter({_s.name: _s for _s in [ds1, ds2]})
        cds = xp.cds
        _, _, _, _, _, apply_mask, *_ = xp.draw(cds)
        # Added after draw(): the 'Apply masks' button still uses it
        xp.add_interval_table(wis)

        # wi_1 only: 1350 - 1450 m in 'one', 1500 - 1900 m in 'two'
        wis_cds = xp.interval_table.cds
        wis_cds.data['use'] = [_n == 'wi_1' for _n in wis_cds.data['name']]
        self._apply_masks(apply_mask)

        md1 = ds1.data['md'].to('m').magnitude
        md2 = ds2.data['md'].to('m').magnitude
        expected = np.concatenate([(md1 >= 1350) & (md1 < 1450), (md2 >= 1500) & (md2 < 1900)])
        self.assertTrue(expected.any() and not expected.all())
        np.testing.assert_array_equal(np.asarray(cds.data['mask'], dtype=bool), expected)
        self.assertEqual(xp.point_well_names(), ['one'] * 10 + ['two'] * 12)

    def test_tables_are_added_after_draw(self):
        from blixt_geo_py.core.core import ClassificationTable, WorkingIntervalsTable
        ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        xp = CrossPlotter({_s.name: _s for _s in [ds1, ds2]})
        self.assertIsNone(xp.cutoffs_table)
        self.assertIsNone(xp.interval_table)
        cds = xp.cds
        result = xp.draw(cds)
        self.assertEqual(7, len(result))
        apply_mask = result[5]

        # Without tables, 'Apply masks' shows all data
        self._apply_masks(apply_mask)
        self.assertTrue(all(cds.data['mask']))

        xp.add_cutoffs_table(cutoffs)
        xp.add_interval_table(wis)
        self.assertIsInstance(xp.cutoffs_table, ClassificationTable)
        self.assertIsInstance(xp.interval_table, WorkingIntervalsTable)
        # No interval is used to start with
        self.assertFalse(any(xp.interval_table.cds.data['use']))
        with self.assertRaises(TypeError):
            xp.add_interval_table(wis.get_intervals_dict('one'))
        # The old arguments are gone
        with self.assertRaises(TypeError):
            CrossPlotter({_s.name: _s for _s in [ds1, ds2]}, cutoffs=cutoffs)

    def test_tables_are_shared(self):
        # The same tables given to two CrossPlotters
        ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        xp1 = CrossPlotter({_s.name: _s for _s in [ds1, ds2]})
        xp1.add_cutoffs_table(cutoffs)
        xp1.add_interval_table(wis)
        xp2 = CrossPlotter({_s.name: _s for _s in [ds1, ds2]})
        xp2.add_cutoffs_table(xp1.cutoffs_table)
        xp2.add_interval_table(xp1.interval_table)
        self.assertIs(xp1.cutoffs_table, xp2.cutoffs_table)
        self.assertIs(xp1.interval_table, xp2.interval_table)

    def test_working_intervals_mask_without_md(self):
        # Without MD the working intervals can't be applied: the mask is kept, and the button says why
        from blixt_geo_py import Q_
        ds = [DataSource(name=_n, data={'a': Q_(np.arange(5.), 'm/s'), 'b': Q_(np.arange(5.), 'm')})
              for _n in ['one', 'two']]
        _, _, wis, _ = make_data_sources(size_1=5, size_2=5)
        xp = CrossPlotter({_s.name: _s for _s in ds})
        xp.add_interval_table(wis)
        self.assertIsNone(xp.depth_in_m())
        cds = xp.cds
        _, _, _, _, _, apply_mask, *_ = xp.draw(cds)
        wis_cds = xp.interval_table.cds
        wis_cds.data['use'] = [True] * len(wis_cds.data['name'])
        self._apply_masks(apply_mask)
        self.assertTrue(all(cds.data['mask']))
        self.assertIn('no MD', apply_mask.label)

    def test_well_data_source_with_named_log_table(self):
        # A named LogTable gives the data source the name '<well> <LogTable name>', keeps the MD ('md'), and
        # the data source knows its well
        from blixt_geo_py.core.well import Well
        from blixt_geo_py.core.core import LogTable
        w = Well()
        w.read_las(os.path.join(project_dir, "blixt_geo_py\\test_data\\Well A.las"))
        ds = w.data_source(log_table=LogTable(
            name='ptb5', log_table={'P velocity': 'vp_ptb5', 'S velocity': 'vs_ptb5', 'Density': 'rho_ptb5'}))
        self.assertEqual(ds.name, '{} ptb5'.format(w.name))
        self.assertEqual(ds.well_name, w.name)
        self.assertIn('md', ds.keys())
        self.assertNotIn('depth', ds.keys())
        self.assertNotIn('vp_so08', ds.keys())

        xp = CrossPlotter({ds.name: ds}, x='vp_ptb5', y='rho_ptb5')
        md = xp.depth_in_m()
        self.assertEqual(len(md), len(xp.cds.data['mask']))
        np.testing.assert_allclose(md, w.get_md_log().data.to('m').magnitude)

    def test_size_menu_starts_empty(self):
        ds1, ds2, wis, cutoffs = make_data_sources(size_1=10, size_2=12)
        xp = CrossPlotter({_s.name: _s for _s in [ds1, ds2]})
        cds = xp.cds
        _, _, _, size_menu, *_ = xp.draw(cds)

        # With no value in the size menu, the style table sets the size
        self.assertEqual(size_menu.value, '')
        self.assertIn('', size_menu.options)
        self.assertTrue(all(_s == 5. for _s in cds.data['size']))
        self.assertTrue(all(_s == 5. for _s in xp._style_table.cds.data['size']))

    def test_moduli(self):
        from blixt_geo_py.core.well import Well
        from blixt_geo_py.core.core import LogTable
        from blixt_geo_py.rp.rp_wrapper import data_source_moduli
        las_fileA = os.path.join(project_dir, "blixt_geo_py\\test_data\\Well A.las")
        w = Well()
        w.read_las(las_fileA, True)
        lt1 = LogTable(name='ptb5', log_table={'P velocity': 'vp_ptb5', 'S velocity': 'vs_ptb5', 'Density': 'rho_ptb5'})
        wds1 = w.data_source(log_table=lt1, verbose=False)
        data_source_moduli(wds1, lt1, verbose=False)
        lt2 = LogTable(name='so08', log_table={'P velocity': 'vp_so08', 'S velocity': 'vs_so08', 'Density': 'rho_so08'})
        wds2 = w.data_source(log_table=lt2, verbose=True)
        data_source_moduli(wds2, lt2, verbose=False)
        lt3 = LogTable(name='sg08', log_table={'P velocity': 'vp_sg08', 'S velocity': 'vs_sg08', 'Density': 'rho_sg08'})
        wds3 = w.data_source(log_table=lt3, verbose=False)
        data_source_moduli(wds3, lt3, verbose=False)

        xp = CrossPlotter(
            {wds.name: wds for wds in [wds1, wds2, wds3]}
            # {wds.name: wds for wds in [wds1]}
        )
        cds = xp.cds
        xp.show_plot(cds, os.path.join(project_dir, 'blixt_geo_py\\results_folder\\plot.html'))
