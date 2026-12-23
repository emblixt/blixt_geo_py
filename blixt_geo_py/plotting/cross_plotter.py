# ----------------------------------------------------------------------------------------------------------
# Filename: cross_plotter.py
#  Purpose: Cross plot data using the bokeh interactive plotting library
#           Similar to crossplot.py, but tried to modernize it
#
# ---------------------------------------------------------------------------------------------------
import logging

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pint
from bokeh.models import PanTool, BoxZoomTool, WheelZoomTool, ResetTool, SaveTool, CrosshairTool, HoverTool, TextInput
from bokeh.models import (Slider, ColorPicker, Range1d, LinearAxis, LogAxis, Span, Legend, ColumnDataSource, Text,
                          CustomJS, CustomJSTransform, LinearColorMapper, CheckboxEditor, Select)
from bokeh.plotting import column, row
from bokeh.plotting import figure, show
# from prompt_toolkit.shortcuts import button_dialog
# from html5lib.constants import mathmlTextIntegrationPointElements
from scipy.stats import wilcoxon

from blixt_geo_py.core.core import Intervals, WorkingIntervalsTable
from blixt_geo_py.core.core import Cutoffs, ClassificationTable, LogTable
from blixt_geo_py.utils.utils import print_info

logger = logging.getLogger(__name__)

def default_tools() -> list:
    """
    Returns a new set of the default tools for each call. A bokeh model, like a tool, can only belong to one document,
    so reusing the same tools in a second plot raises "Models must be owned by only a single document"
    """
    return [
        PanTool(),
        WheelZoomTool(),
        BoxZoomTool(),
        HoverTool(),
        CrosshairTool(),
        ResetTool(),
        SaveTool()
    ]

cnames = [mcolors.to_hex(tmp['color']) for tmp, j in zip(plt.rcParams['axes.prop_cycle'], range(20))]
markers = ['circle', 'diamond', 'hex', 'inverted_triangle', 'plus', 'square', 'star', 'triangle']


def add_x_y_to_cds(
               cds_dict: dict,
               x: str | None = None,
               y: str | None = None,
               size: float | str | None = None,
               color: str | None = None,
               marker: str | None = None,
               legend_group: str | None = None,
               opacity: float | str | None = None,
               mask: np.ndarray | None = None
               ) -> dict:
    """
    The idea is to let the input decide which variable that should be used on the x-axis, y-axis, size, color,
    marker and legend.
    This function adds the extra keys for 'x', 'y', ... to the original cds dictionary

    E.G.
        if x = 'vp'
        WHEN
        cds_dict = dict(vp=..., vs=..., rho=...)
        THEN
        x_y_cds = dict(vp=..., vs=..., rho=..., x=cds_dict['vp'], y=..., etc...)

    :param cds_dict:
    :param x:
    :param y:
    :param size:
    :param color:
    :param marker:
    :param legend_group:
    :param opacity:
    :param mask:

    :return:
        dict
        transformed_cds
        The dictionary has at least the following keys:
            'x', 'y', 'size', 'color', 'marker' and 'legend_group'
    """
    _vars = list(cds_dict.keys())
    _n = len(cds_dict[_vars[0]])
    _dict = {}

    # for _key in ['x', 'y', 'size', 'color', 'marker', 'legend_group']:
    #     if _key in _vars:
    #         warn_txt = 'The key {} is among the original keys of the input cds and will be overwritten'.format(_key)
    #         print_info(warn_txt, 'warning', logger)


    if x is not None and x in _vars:
        _dict['x'] = cds_dict[x]
    elif x is not None:
        _dict['x'] = x
    else:
        _dict['x'] = cds_dict[_vars[0]]

    if y is not None and y in _vars:
        _dict['y'] = cds_dict[y]
    elif y is not None:
        _dict['y'] = y
    else:
        _dict['y'] = cds_dict[_vars[1]]

    if size is not None and size in _vars:
        _dict['size'] = cds_dict[size]
    elif size is not None:
        _dict['size'] = [size] * _n
    else:
        _dict['size'] = cds_dict['size']

    if color is not None and color in _vars:
        _dict['color'] = cds_dict[color]
    elif color is not None:
        _dict['color'] = [color] * _n
    else:
        _dict['color'] = cds_dict['color']

    if marker is not None and marker in _vars:
        _dict['marker'] = cds_dict[marker]
    elif marker is not None:
        _dict['marker'] = [marker] * _n
    else:
        _dict['marker'] = cds_dict['marker']

    if legend_group is not None and legend_group in _vars:
        _dict['legend_group'] = cds_dict[legend_group]
    elif legend_group is not None:
        _dict['legend_group'] = [legend_group] * _n
    else:
        _dict['legend_group'] = cds_dict['legend_group']

    if opacity is not None and opacity in _vars:
        _dict['opacity'] = cds_dict[opacity]
    elif opacity is not None:
        _dict['opacity'] = [opacity] * _n
    else:
        _dict['opacity'] = cds_dict['opacity']

    if mask is not None:
        _dict['mask'] = mask
    else:
        _dict['mask'] = cds_dict['mask']

    _dict['source_name'] = cds_dict['source_name']

    cds_dict.update(_dict)
    return cds_dict


class DataSource:
    """
    Class containing a dictionary of data, E.G. for one well, which can easily generate a ColumnDataSource
    But can hold some extra attributes and methods that the ColumnDataSource itself cant have
    """
    def __init__(self,
                 name: str | None = None,
                 data: dict | None = None,
                 templates: dict | None = None,
                 mask: np.ndarray | None = None,
                 well_name: str | None = None
                 ):
        """
        Container for data related to one well
        :param name:
            str
            Name of data set (e.g. well name)
        :param well_name:
            str
            Name of the well the data comes from, used to match the working intervals of the well.
            Default is the name. Well.data_source() sets it, as its name can be '<well name> <LogTable name>'
        :param data:
            dict
            Dictionary of data, with variable names as keys.
            NOTE that we can store the data here as pint Quantities, that is, with units. Very practical!
            Remember that a ColumnDataSource requires that all variable has the same length,
            AND
            ColumnDataSource can not handle pint Quantities as data, which is why we take the magnitude when
            creating the CDS
        :param templates:
            dict
            Dictionary of Template objects for each variable, and preferably also one Template for this
            DataSource itself.
        :param mask:
            np.ndarray of boolean values
            Must have same length as the data (values) in the data dictionary
            True means data is kept
            False means the data is masked out
        """
        self._name = name
        self._well_name = well_name
        if templates is None:
            templates = {}
        if data is not None:
            for _key in list(data.keys()):
                if _key not in list(templates.keys()):
                    templates[_key] = None
        self._templates = templates
        if 'mask' in list(data.keys()):
            _mask = data['mask']
        elif mask is None:
            _mask = np.array(np.ones(len(data[list(data.keys())[0]])), dtype=bool)
            data['mask'] = _mask
        else:
            _mask = mask
            data['mask'] = _mask
        self.mask = _mask

        self._data = data

    def __len__(self):
        return len(self.data[self.variables[0]])

    def keys(self):
        return self._data.keys()

    @property
    def variables(self):
        return list(self._data.keys())

    @property
    def units(self):
        units = []
        for _key, _value in self._templates.items():
            if _key not in self.variables:
                continue
            # The 'mask' column has no units
            if _value is not None and _value.units is not None:
                units.append(_value.units)
        return units

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, new_name):
        self._name = new_name

    @property
    def well_name(self):
        return self._name if self._well_name is None else self._well_name

    @well_name.setter
    def well_name(self, new_name):
        self._well_name = new_name

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, new_data):
        if not isinstance(new_data, dict):
            raise IOError('Data must be input as a dictionary, not {}'.format(type(new_data)))
        self._data = new_data

    @property
    def templates(self):
        return self._templates

    @templates.setter
    def templates(self, new_templates):
        for _key in list(self.keys()):
            if _key not in list(new_templates.keys()):
                new_templates[_key] = None
        self._templates = new_templates

    @property
    def cds(self) -> ColumnDataSource:
        _data = {}
        # Take only the magnitude if data is provided as pint Quantities
        for _key in list(self.data.keys()):
            if isinstance(self.data[_key], pint.Quantity):
                _data[_key] = self.data[_key].magnitude
            else:
                _data[_key] = self.data[_key]
        return ColumnDataSource(data=_data, name=self.name)

    @cds.setter
    def cds(self, new_cds):
        if isinstance(new_cds, ColumnDataSource):
            self.data = dict(new_cds.data)
        elif isinstance(new_cds, dict):
            self.data = new_cds
        else:
            raise IOError('New cds must be either ColumnDataSource or Dict, not {}'.format(
                type(new_cds)
            ))

    def min_and_max(self):
        return {_key: [np.nanmin(self.data[_key]), np.nanmax(self.data[_key])] for _key in list(self.keys())}

    def calc_mask(self,
                  cutoffs: Cutoffs,
                  logtable: LogTable):
        pass


    # def transform_source_data(self,
    #                      x: None | str = None,
    #                      y: None | str = None,
    #                      size: None | str = None,
    #                      color: None | str = None,
    #                      marker: None | str = None,
    #                      legend_group: None | str = None,
    #                      ) -> dict:
    #     """
    #     The idea is to let the input decide which parameter that should be used on the x-axis, y-axis, size, color,
    #     marker and legend
    #     E.G.
    #         if x = 'vp'
    #         WHEN
    #         self.data = dict(vp=..., vs=..., rho=...)
    #         THEN
    #         transformed_source_data = dict(x=self.data['vp'], y=..., etc...)

    #     :param x:
    #     :param y:
    #     :param size:
    #     :param color:
    #     :param marker:
    #     :param legend_group:

    #     :return:
    #         dict
    #         transformed_source
    #         The dictionary has at least the following keys:
    #             'x', 'y', 'size', 'color', 'marker' and 'legend_group'
    #     """

    #     _n = len(self.data[list(self.keys())[0]])
    #     _dict = {}

    #     if x is not None and x in list(self.keys()):
    #         _dict['x'] = self.data[x]
    #     elif x is not None:
    #         _dict['x'] = x
    #     else:
    #         pass

    #     if y is not None and y in list(self.keys()):
    #         _dict['y'] = self.data[y]
    #     elif y is not None:
    #         _dict['y'] = y
    #     else:
    #         pass

    #     if size is not None and size in list(self.keys()):
    #         _dict['size'] = self.data[size]
    #     elif size is not None:
    #         _dict['size'] = [size] * _n
    #     else:
    #         pass

    #     if color is not None and color in list(self.keys()):
    #         _dict['color'] = self.data[color]
    #     elif color is not None:
    #         _dict['color'] = [color] * _n
    #     else:
    #         pass

    #     if marker is not None and marker in list(self.keys()):
    #         _dict['marker'] = self.data[marker]
    #     elif marker is not None:
    #         _dict['marker'] = [marker] * _n
    #     else:
    #         pass

    #     if legend_group is not None and legend_group in list(self.keys()):
    #         _dict['legend_group'] = self.data[legend_group]
    #     elif legend_group is not None:
    #         _dict['legend_group'] = [legend_group] * _n
    #     else:
    #         pass

    #     _dict['mask'] = self.mask

    #     return _dict

def _well_style(source_name: str, well_styles: dict) -> tuple | None:
    """
    Returns the (color, marker) of the well a data source belongs to, or None.
    A data source belongs to a well when its name is the well name, or starts with the well name followed by a space

    :param well_styles:
        dict
        {upper case well name: (color, bokeh marker)}
    """
    _name = str(source_name).strip().upper()
    if _name in well_styles:
        return well_styles[_name]
    for _well, _style in well_styles.items():
        if _name.startswith(_well + ' '):
            return _style
    return None


class DataSourceStyle:
    from bokeh.models import DataTable
    def __init__(self,
                 data_sources: dict,
                 width: int | None = None,
                 height: int | None = None):
        """
        Provides a bokeh table that can be used to control the style of how the different DataSources are plotted

        :param data_sources:
            dictionary of DataSource's
            Same as in CrossPlotter
        :param width:
        :param height:
        """
        if width is None:
            width = 600
        self.width = width
        if height is None:
            height = 200
        self.height = height
        self.keys = ['name', 'color', 'marker', 'size', 'opacity', 'order']
        self.names = list(data_sources.keys())

        # fill the original cds with default values
        _dict = {_key: [] for _key in self.keys}
        for _i, _name in enumerate(self.names):
            _dict['name'].append(_name)
            _dict['color'].append(cnames[_i % len(cnames)])
            _dict['marker'].append(markers[_i % len(markers)])
            _dict['size'].append(5.)
            _dict['opacity'].append(1.)
            _dict['order'].append(_i)
        self._cds = ColumnDataSource(_dict)

    @property
    def cds(self) -> ColumnDataSource:
       return self._cds

    def table_columns(self):
        from bokeh.models import (SelectEditor, StringEditor, TableColumn, IntEditor, HTMLTemplateFormatter)
        colored_cell_template = """
                <div style="background:<%= 
                    (function color_from_val(){
                        return(color)
                        }()) %>; 
                    color: white"> 
                <%= value %>
                </div>
            """
        formatter = HTMLTemplateFormatter(template=colored_cell_template)

        table_columns = [
            TableColumn(field='name', title='Name', editor=SelectEditor(options=self.names)),
            TableColumn(field='color', title='Color', editor=StringEditor(), formatter=formatter),
            TableColumn(field='marker', title='Marker', editor=SelectEditor(options=markers)),
            TableColumn(field='size', title='Size', editor=SelectEditor(options=['1', '5', '10', '15', '20', '30', 'Size'])),
            TableColumn(field='opacity', title='Opacity', editor=SelectEditor(options=['0.2', '0.4', '0.6', '0.8', '1.0'])),
            # The data source with the highest order is drawn on top
            TableColumn(field='order', title='Order', editor=IntEditor(step=1))
        ]
        return table_columns

    def draw(self,
             cds: ColumnDataSource):
        """
        Returns a table

        :param cds:
            ColumnDataSource
            Source for style used for plotting data
        :return:
        """
        from bokeh.models import DataTable, Div
        from bokeh.plotting import column

        title = Div(text =
                    """
                    <div style="font-size:12px; font-weight:600; margin-bottom:0px; text-align:center">
                        Data source styles
                    </div>
               """)

        dt = DataTable(
            source=cds,
            columns=self.table_columns(),
            editable=True,
            width=self.width,
            height=self.height,
            index_position=-1,
            index_header='index'
        )

        return column(title, dt, sizing_mode='stretch_width')


class CrossPlotter:
    """
    Class for holding the cross plot

        # Intended usage
    > data_sources = ...  # See DataSource for explanation
    > xp = CrossPlotter(data_sources)
    > cds = xp.cds()
        # Now you can add any additional functionality to control the cds
    > xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask = xp.draw(cds)
        # Now you can show and draw the xplot and the different menus
        # The working intervals and the cutoffs are added as tables, which the 'Apply masks' button uses
    > cutoffs_layout = xp.add_cutoffs_table(cutoffs)
    > intervals_layout = xp.add_interval_table(working_intervals)

    """
    def __init__(self,
                 data_sources: dict,
                 x: str | None = None,
                 y: str | None = None,
                 width: int | None = None,
                 height: int | None = None,
                 tools: list | None = None):
        """
        The working intervals and the cutoffs are added with add_interval_table() and add_cutoffs_table()

        :param data_sources:
            dictionary of DataSource's
            All variables within one DataSource have the same length
            The same variable name can be reused across DataSource's
        :param x:
            str
            Name of the X variable
        :param y:
            str
            Name of the Y variable
        :param width:
            int
        :param height:
            int
        :param tools:
        """

        self._data_sources = data_sources
        if x is None:
            x = self.common_variables[0]
        if x not in self.common_variables:
            raise IOError('The x parameter {} is not among the parameters of the source ({})'.format(
                x, ', '.join(self.common_variables) ))
        if y is None:
            y = self.common_variables[1]
        if y not in self.common_variables:
            raise IOError('The y parameter {} is not among the parameters of the source ({})'.format(
                y, ', '.join(self.common_variables) ))
        if width is None:
            width = 600
        if height is None:
            height = 600
        self.width = width
        self.height = height
        self.x = x
        self.y = y
        # if data_sources is not None:
        #     self._sources = {_key: _val.source for _key, _val in data_sources.items()}
        # else:
        #     self._sources = None
        self.xplot = None
        self._source_renderers = {}
        self._size_menu = None
        self._x_menu = None
        self._y_menu = None
        self._menu_callbacks = []
        self._style_table = DataSourceStyle(self._data_sources)
        # Set by add_cutoffs_table() and add_interval_table()
        self._cutoffs_table = None
        self.active_cutoffs = []
        self._interval_table = None
        self.active_intervals = []


        if tools is None:
            tools = default_tools()
        self._tools = tools

        self.fixed_sizes = ['1', '5', '10', '20']
        self.fixed_colors = ['Data set', 'Classification']

    def __len__(self):
        _len = 0
        for _key, _item in self._data_sources.items():
            _var = self.common_variables[0]
            _len += len(_item.cds.data[_var])
        return _len

    @property
    def cutoffs_table(self):
        """The ClassificationTable: the classes used as cutoffs"""
        return self._cutoffs_table

    @property
    def rules_table(self):
        """The CutoffRulesTable of the cutoffs table: the rules the classes are made from"""
        return None if self._cutoffs_table is None else self._cutoffs_table.rules_table

    @property
    def interval_table(self):
        """The WorkingIntervalsTable: the working intervals used as masks"""
        return self._interval_table

    @property
    def working_intervals(self):
        """The Intervals of the interval table, or None"""
        return None if self._interval_table is None else self._interval_table.intervals

    def add_cutoffs_table(self, cutoffs=None, width: int | None = None, verbose: bool = False):
        """
        Adds a table of cutoff rules, and a table of classes made from them, which the 'Apply masks' button of draw()
        uses to mask the data. The classes that are ticked 'Use as cutoff' are combined with OR, and each class is
        the AND of its rules. Can be called before or after draw()

        :param cutoffs:
            One of:
            - a Cutoffs object (one class), a list of Cutoffs objects (one class each), or a list of CutoffRule
            - a ClassificationTable, e.g. the cutoffs_table of another CrossPlotter, or the one given to
              LogPlotter.add_cutoffs_table(). The plots then share the rules and the classes
            - None gives empty tables, where rules and classes can be added
        :param width:
            int
            Width of the tables in pixels, when a new ClassificationTable is made
        :param verbose:
        :return:
            bokeh column layout with the rules table and the classes table
        """
        from bokeh.models import Column
        if isinstance(cutoffs, ClassificationTable):
            self._cutoffs_table = cutoffs
        else:
            self._cutoffs_table = ClassificationTable(rules=cutoffs, width=width)
        rules_layout, classes_layout = self._cutoffs_table.draw(self.common_variables, self.common_units,
                                                                verbose=verbose)
        return Column(rules_layout, classes_layout)

    def add_interval_table(self, working_intervals, width: int | None = None, verbose: bool = False):
        """
        Adds a table of the working intervals, which the 'Apply masks' button of draw() uses to mask the data.
        Can be called before or after draw()

        :param working_intervals:
            One of:
            - an Intervals object. No interval is used to start with
            - a WorkingIntervalsTable, e.g. the interval_table of another CrossPlotter. The plots then share which
              intervals are used, also with a LogPlotter it is given to (LogPlotter.add_interval_table())
        :param width:
            int
            Width of the table in pixels, when a new WorkingIntervalsTable is made
        :param verbose:
        :return:
            bokeh column layout with the table
        """
        if isinstance(working_intervals, WorkingIntervalsTable):
            self._interval_table = working_intervals
        elif isinstance(working_intervals, Intervals):
            self._interval_table = WorkingIntervalsTable(working_intervals, width=width, set_all_active=False)
        else:
            raise TypeError('working_intervals must be an Intervals or a WorkingIntervalsTable, not {}'.format(
                type(working_intervals).__name__))
        return self._interval_table.draw(self._interval_table.cds, verbose=verbose)

    @property
    def all_variables(self):
        _all = []
        for _source in self._data_sources.values():
            _all += [_x for _x in list(_source.keys()) if _x != 'mask']
        return list(set(_all))

    @property
    def templates(self):
        _all = {}
        for _source in self._data_sources.values():
            for _key, _val in _source.templates.items():
                # Avoid incomplete templates
                if _val is None or list(_val.dict().keys())[0] is None:
                    continue
                _all[_key] = _val
        return _all

    @property
    def common_variables(self):
        _list =  list(set.intersection(
            *[set(list(_s.keys())) for _s in self._data_sources.values()]
        ))
        if 'mask' in _list:
            _list.remove('mask')
        return _list

    @property
    def common_units(self):
        _units = []
        _params = []
        for _param in self.common_variables:
            # The 'parameter' mask is typically not specified in the templates
            if _param == 'mask':
                _units.append('')
                continue
            _units.append(
                self.templates[_param].units if _param in self.templates else ''
            )
        return _units

    @property
    def cds(self) -> ColumnDataSource:
        """
        Returns a merged CDS with all the common variables from all data_sources, plus the extra variables
        created by add_x_y_to_cds
        :return:
        """
        _dict = {}
        _i = 0
        for _key, _item in self._data_sources.items():
            _len = 0
            for _var in self.common_variables:
                _len = len(_item.cds.data[_var])
                if _i == 0:
                    _dict[_var] = _item.cds.data[_var]
                else:
                    _dict[_var] = np.append(_dict[_var], _item.cds.data[_var])
            if _i == 0:
                _dict['source_name'] = np.array([_key] * _len)
                _dict['legend_group'] = np.array([_key] * _len)
                _dict['color'] = np.array([cnames[_i % len(cnames)]] * _len)
                _dict['marker'] = np.array([markers[_i % len(markers)]] * _len)
                _dict['size'] = np.array([5.] * _len)
                _dict['opacity'] = np.array([1.] * _len)
                _dict['mask'] = np.array([True] * _len)
            else:
                _dict['source_name'] = np.append(_dict['source_name'], np.array([_key] * _len))
                _dict['legend_group'] = np.append(_dict['legend_group'], np.array([_key] * _len))
                _dict['color'] = np.append(_dict['color'], np.array([cnames[_i % len(cnames)]] * _len))
                _dict['marker'] = np.append(_dict['marker'], np.array([markers[_i % len(markers)]] * _len))
                _dict['size'] = np.append(_dict['size'], np.array([5.] * _len))
                _dict['opacity'] = np.append(_dict['opacity'], np.array([1.] * _len))
                _dict['mask'] = np.append(_dict['mask'], np.array([True] * _len))
            _i += 1

        _dict = add_x_y_to_cds(_dict, self.x, self.y)
        return ColumnDataSource(_dict)

    def _source_lengths(self) -> list:
        """The number of points of each data source, in the order they are merged in self.cds"""
        _var = self.common_variables[0]
        return [len(_source.data[_var]) for _source in self._data_sources.values()]

    def depth_in_m(self) -> np.ndarray | None:
        """
        Returns the MD in meters of every point, in the same order as self.cds, as used by the working intervals mask.
        The MD is taken from 'md' of each data source (Well.data_source() always has it).
        Data without units get the units of the template, or meters.
        Returns None if a data source has no 'md'
        """
        from blixt_geo_py import Q_
        _parts = []
        for _source, _n in zip(self._data_sources.values(), self._source_lengths()):
            if 'md' not in _source.data or len(_source.data['md']) != _n:
                return None
            _md = _source.data['md']
            if not isinstance(_md, pint.Quantity):
                _template = _source.templates.get('md')
                _units = _template.units if _template is not None and _template.units else 'm'
                _md = Q_(np.asarray(_md, dtype=float), _units)
            _parts.append(np.asarray(_md.to('m').magnitude, dtype=float))
        return np.concatenate(_parts) if _parts else np.array([])

    def point_well_names(self) -> list:
        """
        Returns the well name of every point, in the same order as self.cds, as used by the working intervals mask.
        It is the well_name of the data source, written as in the working intervals (case is ignored)
        """
        _wi_wells = {}
        if self.working_intervals is not None:
            _wi_wells = {str(_w).strip().upper(): _w for _w in self.working_intervals.well_names()}
        _names = []
        for _source, _n in zip(self._data_sources.values(), self._source_lengths()):
            _name = str(_source.well_name)
            _names += [_wi_wells.get(_name.strip().upper(), _name)] * _n
        return _names

    # def x_y_source(self,
    #                source_dict: dict,
    #                x: None | str = None,
    #                y: None | str = None,
    #                size: None | float | str = None,
    #                color: None | str = None,
    #                marker: None | str = None,
    #                legend_group: None | str = None,
    #                mask: None | np.ndarray = None
    #                ) -> dict:
    #     """
    #     The idea is to let the input decide which parameter that should be used on the x-axis, y-axis, size, color,
    #     marker and legend
    #     E.G.
    #         if x = 'vp'
    #         WHEN
    #         source_dict = dict(vp=..., vs=..., rho=...)
    #         THEN
    #         x_y_source = dict(x=source_dict['vp'], y=..., etc...)

    #     :param source_dict:
    #     :param x:
    #     :param y:
    #     :param size:
    #     :param color:
    #     :param marker:
    #     :param legend_group:
    #     :param mask:

    #     :return:
    #         dict
    #         transformed_source
    #         The dictionary has at least the following keys:
    #             'x', 'y', 'size', 'color', 'marker' and 'legend_group'
    #     """
    #     _n = len(self)
    #     _vars = list(source_dict.keys())
    #     _dict = {}

    #     if x is not None and x in _vars:
    #         _dict['x'] = source_dict[x]
    #     elif x is not None:
    #         _dict['x'] = x
    #     else:
    #         pass

    #     if y is not None and y in _vars:
    #         _dict['y'] = source_dict[y]
    #     elif y is not None:
    #         _dict['y'] = y
    #     else:
    #         pass

    #     if size is not None and size in _vars:
    #         _dict['size'] = source_dict[size]
    #     elif size is not None:
    #         _dict['size'] = [size] * _n
    #     else:
    #         _dict['size'] = source_dict['size']

    #     if color is not None and color in _vars:
    #         _dict['color'] = source_dict[color]
    #     elif color is not None:
    #         _dict['color'] = [color] * _n
    #     else:
    #         _dict['color'] = source_dict['color']

    #     if marker is not None and marker in _vars:
    #         _dict['marker'] = source_dict[marker]
    #     elif marker is not None:
    #         _dict['marker'] = [marker] * _n
    #     else:
    #         _dict['marker'] = source_dict['marker']

    #     if legend_group is not None and legend_group in _vars:
    #         _dict['legend_group'] = source_dict[legend_group]
    #     elif legend_group is not None:
    #         _dict['legend_group'] = [legend_group] * _n
    #     else:
    #         _dict['legend_group'] = source_dict['legend_group']

    #     if mask is not None:
    #         _dict['mask'] = mask
    #     else:
    #         _dict['mask'] = source_dict['mask']

    #     _dict['source_name'] = source_dict['source_name']
    #     return _dict

    def js_code(self, console_only=False):
        console_only_code = """
            const x_param = x_drop.value;
            console.log('dropdown: ' + cb_obj.value, x_param);
        """
        code1 = """
            const x_param = x_drop.value;
            const y_param = y_drop.value;
            const s_param = s_drop.value;
            //const c_param = c_drop.value;
            //const m_param = m_drop.value;
            //const l_param = l_drop.value;
            const min = min_max[s_param][0];
            const max = min_max[s_param][1];
            const s = [];
            function size(arr1) {
                let s = [];
                for (let i = 0; i < arr1.length; i++) {
                  s.push(10 + 70 * (arr1[i] - min) / (max - min));
                      }
                return s;
            }
            // REPLACE DATA
            for (let i = 0; i < data_keys.length; i++) {
                data_sources[i].data['x'] = orig_data_sources[i].data[x_param];
                data_sources[i].data['y'] = orig_data_sources[i].data[y_param]
                if (min_max[s_param][0] === 'constant') {
                        let length = orig_data_sources[i].data[x_param].length;
                        data_sources[i].data['size'] = Array(length).fill(Number(s_param));
                    } else {
                        data_sources[i].data['size'] = size(orig_data_sources[i].data[s_param]);
                    }
                }
            //
            for (let i = 0; i < data_keys.length; i++) {
                data_sources[i].change.emit();
                }

            // X AXIS
            xaxis.axis_label = x_param;
            if (templates[x_param]['min'] === null || templates[x_param]['min'] === undefined) {
                    console.log('No ' + x_param + ' min value. Use min: ' + min_max[x_param][0]);
                    x_range.start = min_max[x_param][0];
                } else {
                    console.log(x_param + ' min value ' + templates[x_param]['min']);
                    x_range.start = templates[x_param]['min'];
                }
            if (templates[x_param]['max'] === null || templates[x_param]['max'] === undefined) {
                    console.log('No ' + x_param + ' max value. Use max: ' + min_max[x_param][1]);
                    x_range.end = min_max[x_param][1];
                } else {
                    console.log(x_param + ' max value ' + templates[x_param]['max']);
                    x_range.end = templates[x_param]['max'];
                }
            x_range.change.emit()

            // Y AXIS
            yaxis.axis_label = y_param;
            if (templates[y_param]['min'] === null || templates[y_param]['min'] === undefined) {
                    console.log('No ' + y_param + ' min value. Use min: ' + min_max[y_param][0]);
                    y_range.start = min_max[y_param][0];
                } else {
                    console.log(y_param + ' min value ' + templates[y_param]['min']);
                    y_range.start = templates[y_param]['min'];
                }
            if (templates[y_param]['max'] === null || templates[y_param]['max'] === undefined) {
                    console.log('No ' + y_param + ' max value. Use max: ' + min_max[y_param][1]);
                    y_range.end = min_max[y_param][1];
                } else {
                    console.log(y_param + ' max value ' + templates[y_param]['max']);
                    y_range.end = templates[y_param]['max'];
                }
            y_range.change.emit()

            title.text = 'XXX';
            //
            console.log('dropdown: ' + cb_obj.value, x_param);
            """
        code2 = """
            const x_param = x_drop.value;
            const y_param = y_drop.value;
            const s_param = s_drop.value;
            //const c_param = c_drop.value;
            //const m_param = m_drop.value;
            //const l_param = l_drop.value;
            const min = min_max[s_param][0];
            const max = min_max[s_param][1];
            const s = [];
            function size(arr1) {
                let s = [];
                for (let i = 0; i < arr1.length; i++) {
                  s.push(10 + 70 * (arr1[i] - min) / (max - min));
                      }
                return s;
            }
            // REPLACE DATA
            x_y_source.data['x'] = source.data[x_param];
            x_y_source.data['y'] = source.data[y_param];
            if (min_max[s_param][0] === 'constant') {
                    let length = source.data[x_param].length;
                    x_y_source.data['size'] = Array(length).fill(Number(s_param));
                } else {
                    x_y_source.data['size'] = size(source.data[s_param]);
                }
            //
            x_y_source.change.emit();

            // X AXIS
            xaxis.axis_label = x_param;
            if (templates[x_param]['min'] === null || templates[x_param]['min'] === undefined) {
                    console.log('No ' + x_param + ' min value. Use min: ' + min_max[x_param][0]);
                    x_range.start = min_max[x_param][0];
                } else {
                    console.log(x_param + ' min value ' + templates[x_param]['min']);
                    x_range.start = templates[x_param]['min'];
                }
            if (templates[x_param]['max'] === null || templates[x_param]['max'] === undefined) {
                    console.log('No ' + x_param + ' max value. Use max: ' + min_max[x_param][1]);
                    x_range.end = min_max[x_param][1];
                } else {
                    console.log(x_param + ' max value ' + templates[x_param]['max']);
                    x_range.end = templates[x_param]['max'];
                }
            x_range.change.emit()

            // Y AXIS
            yaxis.axis_label = y_param;
            if (templates[y_param]['min'] === null || templates[y_param]['min'] === undefined) {
                    console.log('No ' + y_param + ' min value. Use min: ' + min_max[y_param][0]);
                    y_range.start = min_max[y_param][0];
                } else {
                    console.log(y_param + ' min value ' + templates[y_param]['min']);
                    y_range.start = templates[y_param]['min'];
                }
            if (templates[y_param]['max'] === null || templates[y_param]['max'] === undefined) {
                    console.log('No ' + y_param + ' max value. Use max: ' + min_max[y_param][1]);
                    y_range.end = min_max[y_param][1];
                } else {
                    console.log(y_param + ' max value ' + templates[y_param]['max']);
                    y_range.end = templates[y_param]['max'];
                }
            y_range.change.emit()

            title.text = 'XXX';
            //
            console.log('dropdown: ' + cb_obj.value, x_param);
            """
        code3 = """
            const x_param = x_drop.value;
            const y_param = y_drop.value;
            const s_param = s_drop.value;
            //const c_param = c_drop.value;
            //const m_param = m_drop.value;
            //const l_param = l_drop.value;
            const [min, max] = min_max[s_param] ?? [0, 0];
            const s = [];
            var new_data = x_y_source.data;
            
            function size(arr1) {
                let s = [];
                for (let i = 0; i < arr1.length; i++) {
                  s.push(10 + 70 * (arr1[i] - min) / (max - min));
                      }
                return s;
            }
            // REPLACE DATA
            new_data['x'] = x_y_source.data[x_param];
            new_data['y'] = x_y_source.data[y_param];
            if (s_param === '') {
                    // No value in the size menu, so the style table sets the size of each data source.
                    // Points keep their size if the table has no number for their data source
                    const table_size = {};
                    for (let i = 0; i < style_source.data['name'].length; i++) {
                        table_size[style_source.data['name'][i]] = Number(style_source.data['size'][i]);
                    }
                    const current_size = x_y_source.data['size'];
                    x_y_source.data['size'] = Array.from(x_y_source.data['source_name'], (name, j) =>
                        Number.isNaN(table_size[name] ?? NaN) ? current_size[j] : table_size[name]);
                } else if (min_max[s_param][0] === 'constant') {
                    let length = x_y_source.data[x_param].length;
                    x_y_source.data['size'] = Array(length).fill(Number(s_param));
                } else {
                    x_y_source.data['size'] = size(x_y_source.data[s_param]);
                }
            //
            x_y_source.change.emit();

            // X AXIS
            xaxis.axis_label = x_param;
            if (templates[x_param]['min'] === null || templates[x_param]['min'] === undefined) {
                    console.log('No ' + x_param + ' min value. Use min: ' + min_max[x_param][0]);
                    x_range.start = min_max[x_param][0];
                } else {
                    console.log(x_param + ' min value ' + templates[x_param]['min']);
                    x_range.start = templates[x_param]['min'];
                }
            if (templates[x_param]['max'] === null || templates[x_param]['max'] === undefined) {
                    console.log('No ' + x_param + ' max value. Use max: ' + min_max[x_param][1]);
                    x_range.end = min_max[x_param][1];
                } else {
                    console.log(x_param + ' max value ' + templates[x_param]['max']);
                    x_range.end = templates[x_param]['max'];
                }
            x_range.change.emit()
            
            // Y AXIS
            yaxis.axis_label = y_param;
            if (templates[y_param]['min'] === null || templates[y_param]['min'] === undefined) {
                    console.log('No ' + y_param + ' min value. Use min: ' + min_max[y_param][0]);
                    y_range.start = min_max[y_param][0];
                } else {
                    console.log(y_param + ' min value ' + templates[y_param]['min']);
                    y_range.start = templates[y_param]['min'];
                }
            if (templates[y_param]['max'] === null || templates[y_param]['max'] === undefined) {
                    console.log('No ' + y_param + ' max value. Use max: ' + min_max[y_param][1]);
                    y_range.end = min_max[y_param][1];
                } else {
                    console.log(y_param + ' max value ' + templates[y_param]['max']);
                    y_range.end = templates[y_param]['max'];
                }
            y_range.change.emit()
            
            title.text = 'XXX';
            //
            console.log('dropdown: ' + cb_obj.value, x_param);
            x_y_source.data = new_data;
            """
        if console_only:
            return console_only_code
        else:
            return code3

    def drop_down_menus(self):
        from bokeh.models import Select
        _x_menu =  Select(title='X axis', value=self.x, options=self.common_variables)
        _y_menu =  Select(title='Y axis', value=self.y, options=self.common_variables)
        # With no value in the size menu, the size of each data source is set in the style table
        _size_menu =  Select(title='Size', value='',
                             options= [''] + self.fixed_sizes + self.common_variables)
        _color_menu =  Select(title='Color axis', value=self.common_variables[0],
                              options=self.fixed_colors + self.common_variables)
        _marker_menu =  Select(title='Marker', value=self.common_variables[0], options=self.common_variables)
        _legend_menu =  Select(title='Legend', value=self.common_variables[0], options=self.common_variables)
        return _x_menu, _y_menu, _size_menu, _color_menu, _marker_menu, _legend_menu

    def min_and_max(self):
        _out = {}
        for _key in self.all_variables:
            _min = 1E6; _max = -1E6
            for _source in self._data_sources.values():
                if _key not in list(_source.keys()):
                    continue
                if _source.min_and_max()[_key][0].magnitude < _min:
                    _min = _source.min_and_max()[_key][0].magnitude
                if _source.min_and_max()[_key][1].magnitude > _max:
                    _max = _source.min_and_max()[_key][1].magnitude
            _out[_key] = [_min, _max]
        for _key in self.fixed_sizes:
            _out[_key] = ['constant', 'constant']
        return _out

    def add_data_source_style(self, cds: ColumnDataSource):
        """
        Returns the table that controls the style and the draw order of the data sources.
        Must be called after draw(), because the callback reorders the renderers created there.

        :param cds:
            ColumnDataSource
            The same cds as was used in draw()
        :return:
        """
        code = """
            const x_data = x_source.data;
            const style_data = style_source.data;
            const cols = Object.keys(style_data);
            const nrows = style_data[cols[0]].length;
            const groups = x_data['legend_group'];
            const size_string = "Size";
            
            console.log('Trying to update style in plot')
            
            // Update the colors, markers and sizes based on the style table
            // Iterate over all lines in the settings table
            for (let i = 0; i < nrows; i++) {
                //console.log(style_data['name'][i], style_data['color'][i], style_data['marker'][i], style_data['size'][i]) 
                // iterate over all points in the x-plot
                for (let j = 0; j < groups.length; j++) {
                    if (x_data['legend_group'][j] === style_data['name'][i]) {
                        x_data['color'][j] = style_data['color'][i];
                        x_data['marker'][j] = style_data['marker'][i];
                        // A value in the size menu takes precedence over the size in the table
                        if (s_drop.value === '' && String(style_data['size'][i]) !== size_string) {
                            x_data['size'][j] = Number(style_data['size'][i]);
                        }
                        x_data['opacity'][j] = style_data['opacity'][i];
                    }
                }
            }
            
            // Draw the data sources in the order given by the style table, highest order on top.
            // The rows of x_source stay in place, only the renderers are reordered.
            // Other renderers (trend lines, RPT lines) stay on top of the data
            const order = {};
            for (let i = 0; i < nrows; i++) {
                order[style_data['name'][i]] = Number(style_data['order'][i]);
            }
            const current = plot.renderers.filter(r => source_renderers.includes(r));
            const others = plot.renderers.filter(r => !source_renderers.includes(r));
            // The sort is stable, so data sources with the same order keep their relative position
            const sorted = [...current].sort((a, b) => order[a.name] - order[b.name]);
            if (sorted.some((r, i) => r !== current[i])) {
                plot.renderers = [...sorted, ...others];
            }
            x_source.change.emit()
            
        """
        style_table = self._style_table
        style_cds = style_table.cds
        source_callback = CustomJS(
            args=dict(
                x_source=cds,
                style_source=style_cds,
                s_drop=self._size_menu,
                plot=self.xplot,
                source_renderers=list(self._source_renderers.values())),
            code=code)
        style_cds.js_on_change('patching', source_callback)

        return style_table.draw(style_cds)

    def link_templates(self,
                       cds: ColumnDataSource,
                       log_cds: ColumnDataSource | None = None,
                       well_cds: ColumnDataSource | None = None,
                       log_types: dict | None = None):
        """
        Links the cross plot to a ProjectTemplatesTable, so that edits in the templates dialog update the plot:
            - The color and symbol of a well (well_cds) are used for the data sources of that well, through the data
              source style table. A data source belongs to a well when its name is the well name, or starts with the
              well name followed by a space, as when a LogTable with a name is used in Well.data_source()
            - The min and max of a log type (log_cds) sets the range of the x or y axis when it shows a log of
              that log type
        The current well colors and symbols are applied directly.
        Must be called after draw() and add_data_source_style(). It is a JavaScript callback, so it also works in a
        static html page

        :param cds:
            ColumnDataSource
            The same cds as was used in draw()
        :param log_cds:
            ColumnDataSource
            ProjectTemplatesTable.log_cds
        :param well_cds:
            ColumnDataSource
            ProjectTemplatesTable.well_cds
        :param log_types:
            dict
            {variable: log type}, e.g. {'vp_dry': 'P velocity'}, see templates_table.log_types_of().
            A variable which is not in log_types is linked to the log type with the same name, if any
        """
        from blixt_geo_py.core.templates_table import MPL_TO_BOKEH_MARKER, bokeh_marker
        if self.xplot is None or self._x_menu is None:
            raise ValueError('link_templates() must be called after draw()')
        style_cds = self._style_table.cds

        if well_cds is not None:
            # Apply the current well styles, to the style table and to the points directly, as the style table
            # callback only runs when the style table is edited
            well_styles = {_w.strip().upper(): (_c, bokeh_marker(_s)) for _w, _c, _s in zip(
                well_cds.data['well'], well_cds.data['color'], well_cds.data['symbol'])}
            style_data = {_key: list(_val) for _key, _val in style_cds.data.items()}
            cds_data = dict(cds.data)
            color = np.array(cds_data['color'], dtype=object)
            marker = np.array(cds_data['marker'], dtype=object)
            groups = np.array(cds_data['legend_group'])
            for _i, _name in enumerate(style_data['name']):
                _style = _well_style(_name, well_styles)
                if _style is None:
                    continue
                style_data['color'][_i], style_data['marker'][_i] = _style
                color[groups == _name] = _style[0]
                marker[groups == _name] = _style[1]
            style_cds.data = style_data
            cds_data['color'] = color
            cds_data['marker'] = marker
            cds.data = cds_data

            well_code = """
                const w = well_source.data;
                const s = style_source.data;
                const patches = {color: [], marker: []};
                for (let i = 0; i < w['well'].length; i++) {
                    const well = String(w['well'][i]).trim().toUpperCase();
                    const marker = marker_map[String(w['symbol'][i]).trim()] ?? 'circle';
                    for (let j = 0; j < s['name'].length; j++) {
                        const name = String(s['name'][j]).trim().toUpperCase();
                        if (name !== well && !name.startsWith(well + ' ')) {
                            continue;
                        }
                        if (s['color'][j] !== w['color'][i]) {
                            patches.color.push([j, w['color'][i]]);
                        }
                        if (s['marker'][j] !== marker) {
                            patches.marker.push([j, marker]);
                        }
                    }
                }
                for (const key of Object.keys(patches)) {
                    if (patches[key].length === 0) {
                        delete patches[key];
                    }
                }
                // Patching the style table runs its own callback, which updates the plot
                if (Object.keys(patches).length > 0) {
                    style_source.patch(patches);
                }
            """
            well_callback = CustomJS(
                args=dict(well_source=well_cds, style_source=style_cds, marker_map=MPL_TO_BOKEH_MARKER),
                code=well_code)
            well_cds.js_on_change('patching', well_callback)
            well_cds.js_on_change('data', well_callback)

        if log_cds is not None:
            # The log type of each variable, as the templates dialog has one row per log type
            var_types = {_var: _var for _var in self.common_variables}
            if log_types is not None:
                var_types.update({_var: _type for _var, _type in log_types.items() if _var in var_types})
            range_code = """
                const d = log_source.data;
                function is_number(v) {
                    return v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v));
                }
                function set_range(drop, range) {
                    const log_type = var_types[drop.value];
                    if (log_type === undefined) {
                        return;
                    }
                    const i = d['log_type'].indexOf(log_type);
                    if (i < 0) {
                        return;
                    }
                    if (is_number(d['min'][i])) {
                        range.start = Number(d['min'][i]);
                    }
                    if (is_number(d['max'][i])) {
                        range.end = Number(d['max'][i]);
                    }
                }
                // The axis menus set the ranges from their own templates, so these are updated too
                for (const [variable, log_type] of Object.entries(var_types)) {
                    const i = d['log_type'].indexOf(log_type);
                    if (i < 0) {
                        continue;
                    }
                    for (const cb of menu_callbacks) {
                        const templates = cb.args.templates;
                        if (templates === undefined || templates[variable] === undefined) {
                            continue;
                        }
                        if (is_number(d['min'][i])) {
                            templates[variable]['min'] = Number(d['min'][i]);
                        }
                        if (is_number(d['max'][i])) {
                            templates[variable]['max'] = Number(d['max'][i]);
                        }
                    }
                }
                set_range(x_drop, x_range);
                set_range(y_drop, y_range);
            """
            range_callback = CustomJS(
                args=dict(log_source=log_cds, var_types=var_types, x_drop=self._x_menu, y_drop=self._y_menu,
                          x_range=self.xplot.x_range, y_range=self.xplot.y_range,
                          menu_callbacks=self._menu_callbacks),
                code=range_code)
            log_cds.js_on_change('patching', range_callback)
            log_cds.js_on_change('data', range_callback)

    def fig(self) -> figure:
        xplot = figure(width=self.width, height=self.height, tools=self._tools)
        xplot.toolbar.active_inspect = None
        xplot.toolbar.logo = None
        return xplot

    def draw(self, cds: ColumnDataSource, set_all_intervals_active: bool = False, verbose: bool = False):
        from bokeh.models import CDSView, BooleanFilter, Button, Div, GroupFilter
        import blixt_geo_py.utils.masks as masks
        from blixt_geo_py import Q_

        self.xplot = self.fig()

        # set up drop down menus
        x_menu, y_menu, size_menu, color_menu, marker_menu, legend_menu = self.drop_down_menus()
        self._size_menu = size_menu
        self._x_menu = x_menu
        self._y_menu = y_menu
        # Make non-working menus inactive
        color_menu.disabled = True
        marker_menu.disabled = True
        legend_menu.disabled = True


        # Determine x and y variable
        x_var = x_menu.value
        y_var = y_menu.value
        size_var = size_menu.value

        # Create a BooleanFilter using the 'mask' column
        boolean_filter = BooleanFilter(booleans=cds.data['mask'])

        # Create one renderer per data source, so that the draw order and the visibility of each data source can be
        # controlled individually. They all share the same cds, and each view combines the mask with the data source
        self._source_renderers = {}
        for _name in self._data_sources:
            view = CDSView(filter=boolean_filter & GroupFilter(column_name='source_name', group=_name))
            self._source_renderers[_name] = self.xplot.scatter(
                x='x', y='y', source=cds, view=view, fill_color='color', marker='marker', name=_name,
                legend_label=_name, size='size', fill_alpha='opacity', line_color=None)

        # Axes
        for _var, _axis in zip([x_var, y_var], [self.xplot.xaxis, self.xplot.yaxis]):
            # _axis.axis_label_text_font_size = '10px'
            # _axis.major_label_text_font_size = '10px'
            _axis.axis_label_standoff = 0
            if _var not in list(self.templates.keys()):
                continue
            _axis.axis_label = '{} [{}]'.format(
                self.templates[_var].name, self.templates[_var].units)
        for _var, _range in zip([x_var, y_var], [self.xplot.x_range, self.xplot.y_range]):
            if _var not in list(self.templates.keys()):
                continue
            if self.templates[_var].min is not None:
                _range.start = self.templates[_var].min
            if self.templates[_var].max is not None:
                _range.end = self.templates[_var].max

        # Legend
        if len(self.xplot.legend) > 0:
            self.xplot.legend.click_policy = 'hide'
            self.xplot.legend.location = 'top_right'
            # self.xplot.legend.label_text_font_size = '8pt'

        #
        # Arrange call backs
        #

        # # Try to remove incomplete templates
        # incomplete = []
        # for _key, _val in self.templates.items():
        #     if _val is not None and list(_val.dict().keys())[0] is None:
        #         print(_key, type(_val), len(list(_val.dict().keys())), list(_val.dict().keys()))
        #         incomplete.append(_key)

        # for _key in incomplete:
        #             self.templates.__delitem__(_key)
        # print(self.templates.keys())

        args_dict = dict(x_drop=x_menu,
                         y_drop=y_menu,
                         s_drop=size_menu,
                         style_source=self._style_table.cds,
                         x_range=self.xplot.x_range,
                         y_range=self.xplot.y_range,
                         templates={_key: _val.dict()[_key] for _key, _val in self.templates.items() if _val is not None},
                         # data_keys=[_key for _key in list(sources.keys())],
                         # data_sources=[_val for _val in list(sources.values())],
                         # orig_data_sources=[_val.source for _val in list(self._data_sources.values())],
                         x_y_source=cds,
                         source=self.cds,
                         min_max=self.min_and_max(),
                         # # cmap=exp_cmap,
                         title=self.xplot.title,
                         xaxis=self.xplot.xaxis[0],
                         yaxis=self.xplot.yaxis[0],
                         # # bar=bar
                         )

        # The callbacks that set the axis ranges from the templates. link_templates() updates their templates
        self._menu_callbacks = [CustomJS(args=args_dict, code=self.js_code(console_only=False))]
        x_menu.js_on_change('value', self._menu_callbacks[0])
        # # Update self.x   DIDN'T WORK
        # x_menu.js_on_change('value', CustomJS(args=dict(x_drop=x_menu, x=self.x),
        #                                       code= """ const x_param = x_drop.value;
        #                                         x = x_param; """))

        self._menu_callbacks.append(CustomJS(args=args_dict, code=self.js_code()))
        y_menu.js_on_change('value', self._menu_callbacks[-1])
        # y_menu.js_on_change('value', CustomJS(args=dict(y_drop=y_menu, y=self.y),
        #                                       code= """ const y_param = y_drop.value;
        #                                         console.log('TEST', y_param)
        #                                         y = y_param; """))

        self._menu_callbacks.append(CustomJS(args=args_dict, code=self.js_code()))
        size_menu.js_on_change('value', self._menu_callbacks[-1])

        cds.js_on_change('patching', CustomJS(
            args=dict(source=cds),
            code="""
            console.log('Patching event detected in CrossPlotter');
            """
        ))

        data_change_callback = CustomJS(
            args=dict(source=cds, filter=boolean_filter),
            code="""
            const new_filter = source.data['mask'];
            filter.booleans = new_filter;
            console.log('Data event detected in CrossPlotter');
            """
        )

        def apply_mask_function():
            # The tables of add_cutoffs_table() and add_interval_table(), also when they are added after draw()
            if self.cutoffs_table is not None:
                _mask_ct = self.cutoffs_table.create_mask(cds, verbose=True)
                self.active_cutoffs = self.cutoffs_table.active_cutoffs(self.cutoffs_table.cds)
            else:
                _mask_ct = np.ones(len(cds.data['mask']), dtype=bool)

            if self.interval_table is not None:
                wis_cds = self.interval_table.cds
                _md = self.depth_in_m()
                if _md is None or len(_md) != len(cds.data['mask']):
                    # Tell the user, as an error in this callback is not shown in a notebook or a Voila app
                    print_info('CrossPlotter: the data has no MD (md), so the working intervals are '
                               'not applied', 'warning', logger)
                    apply_mask.label = 'Apply masks (no MD: working intervals ignored)'
                    _mask_wis = np.ones(len(cds.data['mask']), dtype=bool)
                else:
                    _mask_wis = self.interval_table.create_mask(
                        wis_cds, Q_(_md, 'm'), self.point_well_names(), verbose=True)
                self.active_intervals = self.interval_table.active_intervals(wis_cds)
            else:
                _mask_wis = np.ones(len(cds.data['mask']), dtype=bool)

            cds.data['mask'] = masks.combine_masks([_mask_ct, _mask_wis])

        apply_mask = Button(label='Apply masks', button_type='success')
        apply_mask.on_click(apply_mask_function)
        apply_mask.js_on_click(CustomJS(
            args=dict(cb2=data_change_callback),
            code="""
                cb2.execute();
            """
        ))

        reset_mask = Button(label='Reset mask', button_type='success')
        reset_mask.js_on_click(CustomJS(
            args=dict(source=cds, cb2=data_change_callback),
            code = """
                var _data = source.data;
                console.log('Mask is reset');
                for (let j = 0; j < _data['mask'].length; j++) {
                    _data['mask'][j] = true;
                }
                source.data = _data;
                cb2.execute();
            """
        ))
        # This is a test to see if reset_mask can update the plot, and with this extra call it did
        self._menu_callbacks.append(CustomJS(args=args_dict, code=self.js_code()))
        reset_mask.js_on_click(self._menu_callbacks[-1])

        cds.js_on_change('data', data_change_callback)

        return self.xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask

    def show_plot(self, cds, out_file):
        # This is a short cut to give a quick view of the cross plot
        from bokeh.io import output_file
        output_file(out_file)
        xplot, x_menu, y_menu, size_menu, color_menu, apply_mask, reset_mask = self.draw(cds)
        style_table = self.add_data_source_style(cds)
        show(
            row(
                column(
                    xplot,
                    row(x_menu, y_menu, size_menu, color_menu, reset_mask)
                ),
                column(style_table)
            )
        )
