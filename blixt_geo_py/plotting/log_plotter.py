import logging
import os
from copy import deepcopy
from typing import Literal

import bokeh.plotting
import matplotlib as mpl
import numpy as np
from bokeh.io import output_file
from bokeh.layouts import gridplot
from bokeh.layouts import row, column, Spacer
from bokeh.models import BoxSelectTool, GridBox, GridPlot, Row, Column, Div
from bokeh.models import (DataTable, NumberEditor, SelectEditor, StringEditor, StringFormatter,
                          IntEditor, TableColumn, CheckboxEditor, Rect, HTMLTemplateFormatter, Tool)
from bokeh.models import PanTool, WheelZoomTool, ResetTool, SaveTool, CrosshairTool, HoverTool, ColorBar, LogColorMapper
from bokeh.models import (Slider, ColorPicker, Range1d, LinearAxis, LogAxis, Span, Legend, ColumnDataSource, Text,
                          CustomJS, CustomJSTransform, LinearColorMapper, CDSView, BooleanFilter)
from bokeh.models.layouts import LayoutDOM
from bokeh.models.tools import PointDrawTool
# from IPython.core.magics.code import extract_code_ranges
from bokeh.plotting import figure
from bokeh.transform import transform
from pandas import DataFrame, cut


# from blixt_geo_py.utils.utils import necessary_keys
from blixt_geo_py.core.core import Template
from blixt_geo_py.core.seismic import SeismicTraces

logger = logging.getLogger(__name__)

test_file_dir = str(os.path.dirname(__file__).replace(
    'blixt_geo_py\\plotting',
    'test_data'))

output_file(os.path.join(test_file_dir, 'plot.html'))

def default_tools() -> list:
    """
    Returns a new set of the default tools for each call. A bokeh model, like a tool, can only belong to one document,
    so reusing the same tools in a second plot raises "Models must be owned by only a single document"
    """
    return [
        PanTool(),
        WheelZoomTool(),
        HoverTool(),
        # CrosshairTool(),
        ResetTool(),
        SaveTool()
    ]

line_dashes = {
    '-': 'solid',
    '--': 'dashed',
    ':': 'dotted',
    '.-': 'dotdash',
    '-.': 'dashdot'}


class LogPlotter:
    """
    Class for plotting multiple well logs, from one well, in different "columns", all with a common y-axis (time
    or depth)
    """
    from blixt_geo_py.core.core import Cutoffs

    def __init__(self,
                 width: int = 300,
                 height: int = 600,
                 columns: list |None = None,
                 tools: list | None = None
                 ):
        """

        :param width:
        :param height:
        :param columns:
            list
            list of LogColumn objects
        :param tools:
        """

        if columns is None:
            columns = []
        self._width = width
        self._height = height
        self._columns = columns
        # Used to store the original data before we start using cutoffs
        self.original_cds = None

        self.active_cutoffs = []

        if tools is None:
            tools = default_tools()
        self._tools = tools


    @property
    def width(self):
        return self._width

    @width.setter
    def width(self, w):
        self._width = w

    @property
    def height(self):
        return self._height

    @height.setter
    def height(self, h):
        self._height = h

    @property
    def columns(self):
        return self._columns

    @columns.setter
    def columns(self, l: list):
        self._columns = l

    def add_column(self, _column, keep_column_width=True):
        if keep_column_width:
            old_width = self.width
            old_column_width = self.column_width
            self.width = old_width + _column.rel_width * old_column_width
        self._columns.append(_column)

    def insert_column(self, _i, _column, keep_column_width=True):
        if keep_column_width:
            old_width = self.width
            old_column_width = self.column_width
            self.width = old_width + _column.rel_width * old_column_width
        self._columns.insert(_i, _column)

    @property
    def column_width(self):
        n_cols = sum([_column.rel_width for _column in self.columns])
        return int(self.width / n_cols)

    @property
    def logs(self) -> list:
        logs = []
        for _column in self.columns:
            for _line in _column.lines:
                if _line.x not in logs:
                    logs.append(_line.x)
            if _line.y not in logs:
                logs.append(_line.y)
        return logs

    @property
    def units(self) -> list:
        units = []
        for _column in self.columns:
            for _line in _column.lines:
                if _line.units not in units:
                    units.append(_line.units)
        # Also add units for the depth variables:
        units.append('m')
        units.append('ms')
        return units

    def add_settings(self, grid: gridplot, width=None):
        from blixt_geo_py.core.core import TemplatesTable

        # grid can be the column layout returned by draw() when it is given a title
        grid = get_grid_plot(grid)

        code = """
            const data = source.data;
            const cols = Object.keys(data);
            const nrows = data[cols[0]].length;

            console.log('Plot has ${grid.children.length} columns', grid.children.length);
            console.log(`Iterating over ${nrows} rows and ${cols.length} columns:`);
            
            // Iterate over all columns in the gridplot
            for (let _c = 0; _c < grid.children.length; _c++) {
                // Iterate over all renderers
                for (const r of grid.children[_c][0].renderers) {
                    console.log('Plot column ', _c);
                    // If the renderer is a Line glyph
                    if (r.glyph && r.glyph.type === 'Line') {
                        console.log('Found a line renderer:', r.name);
                        // Iterate over all lines in the settings table
                        for (let i = 0; i < nrows; i++) {
                            if (r.name === data['name'][i]) {
                                console.log(data['name'][i]);
                                // sync: false, as the Python properties of the glyph can't take the
                                // values BokehJS sends, which fails with a Bokeh server
                                r.glyph.setv({
                                    line_color: data['line_color'][i],
                                    line_width: Number(data['line_width'][i]),
                                    line_dash: styles[data['line_style'][i]] ?? 'solid'
                                }, {sync: false});
                            }
                        }
                    }
                }
            }

            // for (let i = 0; i < nrows; i++) {
            //     for (let j = 0; j < cols.length; j++) {
            //         const col = cols[j];
            //         const value = data[col][i];
            //         console.log(`Row ${i}, Column '${col}': ${value}`);
            //     }
            // }
        """

        templates = []
        prev_templates = []
        for _col in self.columns:
            for _line in _col.lines:
                if _line.name in prev_templates:
                    # skip templates already added:
                    continue
                templates.append(_line.style)
                prev_templates.append(_line.name)
        table = TemplatesTable(templates, width)
        cds = table.cds

        # js_on_change with 'patching' works
        source_callback = CustomJS(args=dict(source=cds, grid=grid, styles=line_dashes), code=code)
        cds.js_on_change('patching', source_callback)

        # returns a settings table
        return table.draw(cds)

    def link_templates(self, grid: gridplot, log_cds: ColumnDataSource, log_types: dict | None = None):
        """
        Links the lines of the plot to the log types in the log_cds of a ProjectTemplatesTable, so that editing the
        line color, line style, line width, min or max of a log type in the templates dialog updates the plot.
        It is a JavaScript callback, so it also works in a static html page

        :param grid:
            The gridplot returned by draw(), or the column layout it returns when it is given a title
        :param log_cds:
            ColumnDataSource
            ProjectTemplatesTable.log_cds
        :param log_types:
            dict
            {line name: log type}, e.g. {'vp_dry': 'P velocity'}, see templates_table.log_types_of().
            A line which is not in log_types is linked to the log type with the same name as the line, if any
        """
        grid = get_grid_plot(grid)
        if log_types is None:
            log_types = {}
        code = """
            const d = log_source.data;
            const rows = {};
            for (let i = 0; i < d['log_type'].length; i++) {
                rows[d['log_type'][i]] = i;
            }
            function is_number(v) {
                return v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v));
            }
            for (const child of grid.children) {
                const p = child[0];
                if (!p.renderers) {
                    continue;
                }
                let first = true;
                for (const r of p.renderers) {
                    if (!(r.glyph && r.glyph.type === 'Line')) {
                        continue;
                    }
                    const is_first = first;
                    first = false;
                    const log_type = log_types[r.name] ?? r.name;
                    if (!(log_type in rows)) {
                        continue;
                    }
                    const i = rows[log_type];
                    // The style is only changed in the browser (sync: false). With a Bokeh server, BokehJS would
                    // send it as a Value(...), which the Python properties of the Line glyph reject
                    r.glyph.setv({
                        line_color: d['line_color'][i],
                        line_width: Number(d['line_width'][i]),
                        line_dash: styles[d['line_style'][i]] ?? 'solid'
                    }, {sync: false});
                    // The first line of a column uses the x range of the column. The other lines either share it,
                    // or have their own extra x range
                    let range = null;
                    if (r.x_range_name === 'default') {
                        if (is_first) {
                            range = p.x_range;
                        }
                    } else {
                        const extra = p.extra_x_ranges;
                        range = (extra instanceof Map) ? extra.get(r.x_range_name) : extra[r.x_range_name];
                    }
                    if (range) {
                        if (is_number(d['min'][i])) {
                            range.start = Number(d['min'][i]);
                        }
                        if (is_number(d['max'][i])) {
                            range.end = Number(d['max'][i]);
                        }
                    }
                }
            }
        """
        callback = CustomJS(args=dict(log_source=log_cds, grid=grid, styles=line_dashes, log_types=log_types),
                            code=code)
        log_cds.js_on_change('patching', callback)
        log_cds.js_on_change('data', callback)

    def _drawn_plot(self, grid, method: str):
        """The plot given as grid, or else the plot of the last draw() (or draw_ext_toolbar())"""
        if grid is None:
            grid = getattr(self, '_last_drawn', None)
        if grid is None:
            raise RuntimeError('Call draw() before {}(), or give the plot as grid'.format(method))
        return grid

    def add_cutoffs_table(
            self,
            cutoffs=None,
            width: int | None = None,
            grid=None,
            common_cds: ColumnDataSource | None = None):
        """
        Adds a table of classification rules (cutoffs) that masks the data of all the lines in the plot, see
        add_classification_table(). The masked data is shown dimmed, and the plot updates as soon as a rule is
        changed, in the browser.

        Call it after draw(): the plot of the last draw() (or draw_ext_toolbar()) is used, unless grid is given.

        :param cutoffs:
            One of:
            - a Cutoffs object (one class), a list of Cutoffs objects (one class each), or a list of CutoffRule
            - a ClassificationTable, e.g. the cutoffs_table of a CrossPlotter. The plots then share the rules and the
              classes
            - None gives empty tables, where rules and classes can be added
        :param width:
            int
        :param grid:
            The plot from draw(). Default is the plot of the last draw()
        :param common_cds:
            ColumnDataSource
            One common CDS for all line objects in the plot.
            To create a cutoff, the mask can be dependent on the data in the other columns too.
            To make this work, we need to have a CDS which is common for all Lines in the LogPlotter.
            Default is the data source of the lines in the plot, when they share one
        :return:
            bokeh column layout with the table, its buttons and a status line
        """
        grid = self._drawn_plot(grid, 'add_cutoffs_table')
        # The units of each log, from the templates of the lines, to convert the limits of the rules
        log_units = {}
        for _column in self.columns:
            for _line in _column.lines:
                if _line.units:
                    log_units[_line.x] = _line.units
        return add_classification_table(grid, cutoffs, data_cds=common_cds, log_units=log_units, width=width)

    def add_interval_table(
            self,
            working_intervals,
            well_name: str | None = None,
            column_index: int | None = None,
            width: int | None = None,
            grid=None):
        """
        Adds the working intervals (stratigraphy) of one well to the plot, as lines across all columns, and as
        coloured boxes in the column given by column_index, and returns a table that controls them, see
        add_strat_table().

        Call it after draw(): the plot of the last draw() (or draw_ext_toolbar()) is used, unless grid is given.

        :param working_intervals:
            One of:
            - an Intervals object
            - a WorkingIntervalsTable, e.g. the interval_table of a CrossPlotter. The Show checkboxes are then linked
              both ways with the intervals used by that table
            - a dict, as returned by Intervals.get_intervals_dict(well_name)
        :param well_name:
            str
            Name of the well, needed for an Intervals or a WorkingIntervalsTable
        :param column_index:
            int
            The column where the intervals are drawn as coloured boxes. None draws only the lines
        :param width:
            int
        :param grid:
            The plot from draw(). Default is the plot of the last draw()
        :return:
            DataTable
        """
        grid = self._drawn_plot(grid, 'add_interval_table')
        return add_strat_table(grid, working_intervals, width=width, column_index=column_index, well_name=well_name)

    def draw(self, title: str | None = None) -> GridPlot | Column:
        """
        Draws the columns side by side, with a common y-axis
        :param title:
            str
            Title shown centered over all columns
        :return:
            The gridplot of the columns, or, if a title is given, a column layout with the title above the gridplot.
            Use get_grid_plot() to get the gridplot out of the column layout
        """
        children = []
        lines = []
        _w = Span(dimension="width", line_dash="dashed", line_width=1)
        _h = Span(dimension="height", line_dash="dashed", line_width=0)
        for i, _column in enumerate(self.columns):
            _p = create_column_figure(_column, _w, _h, self.column_width, self.height,
                                      _y_range_flipped=i==0,
                                      _x_axis_visible=len(_column) > 0,
                                      _y_axis_visible=i==0,
                                      _tools=self._tools)
            _p.name = _column.name
            _p.output_backend = 'svg'
            children.append(_p)

        # Let the y-axis of all columns be controlled by the y-axis of the first column
        for i, child in enumerate(children):
            if i > 0:
                child.y_range = children[0].y_range

        _grid_plot = gridplot([[_child for _child in children]],
                        toolbar_location='right', merge_tools=True)
        # Used by add_cutoffs_table(), which adds to the plot
        self._last_drawn = _grid_plot

        if title is None:
            return _grid_plot
        return column(self.title_div(title), _grid_plot)

    def title_div(self, title: str) -> Div:
        """
        Returns a Div with the title, centered over the width of all the columns
        """
        _width = sum([int(_column.rel_width * self.column_width) for _column in self.columns])
        title_txt = '<div style="font-size:16px; font-weight:600; margin-bottom:0px; text-align:center; '
        title_txt += 'width:{}px">{}</div>'.format(_width, title)
        return Div(text=title_txt, width=_width)

    def draw_ext_toolbar(self, title: str | None = None):
        """
        Below is a suggestion from CoPilot on how to make the draw() function avoid using merge_tools=True and
        allows the toolbar to be modified later:
        """

        children = []
        lines = []

        _w = Span(dimension="width", line_dash="dashed", line_width=1)
        _h = Span(dimension="height", line_dash="dashed", line_width=1)

        # --- 1. Create all column figures ---
        for i, _column in enumerate(self.columns):
            _p = create_column_figure(
                _column, _w, _h, self.column_width, self.height,
                _y_range_flipped = i==0,
                _x_axis_visible = len(_column) > 0,
                _y_axis_visible = i==0,
                _tools = self._tools
            )
            _p.name = _column.name
            children.append(_p)

        # --- 2. Link the y-ranges ---
        for i, child in enumerate(children):
            if i > 0:
                child.y_range = children[0].y_range

        # ---------------------------------------------------------------
        # ✅ 3. Select ONE master figure whose toolbar will be visible
        # ---------------------------------------------------------------
        master_fig = children[-1]
        master_fig.toolbar_location = "right"

        # ---------------------------------------------------------------
        # ✅ 4. Hide the toolbars of all other figures
        #    (they still have tools — they just don't show a toolbar UI)
        # ---------------------------------------------------------------
        # for fig in children[:-1]:
        for fig in children:
            fig.toolbar_location = None

        # ---------------------------------------------------------------
        # ✅ 5. Build a grid where only the master toolbar is visible
        #    All figures are still independent and responsive to tools.
        # ---------------------------------------------------------------
        # A gridplot still works fine, but we avoid merge_tools=True
        grid = gridplot(
            [[fig for fig in children]],
            toolbar_location=None,   # <- gridplot shouldn't create a toolbar
            merge_tools=False        # <- dynamic updates WILL now work
        )

        # ---------------------------------------------------------------
        # ✅ 6. Combine the grid and master toolbar explicitly
        # ---------------------------------------------------------------
        from bokeh.layouts import row
        from bokeh.plotting import Row

        final_layout = row(grid, master_fig.toolbar)
        # Used by add_cutoffs_table(), which adds to the plot
        self._last_drawn = grid

        if title is None:
            return final_layout
        return column(self.title_div(title), final_layout)


class LogColumn:
    """
    A class that can contain multiple well logs (lines) in the same "column"
    """
    def __init__(self,
                 name: str,
                 rel_width: float = 1.,
                 rel_header_height: float = 0.,
                 lines: list | None = None,
                 seismic_traces: SeismicTraces | None = None,
                 scale: Literal['linear', 'log'] = 'linear',
                 shared_x_scale: bool = False
                 ):
        """
        :param name:
            str
            Unique string that separates the different columns from each other
        :param rel_width:
            float
            Width relative to the width of one of N columns of equal width
            E.G. for a 400 pixel wide LogPlotter with 4 LogColumns with rel_width=1, each LogColumn will be 100 wide
        :param rel_header_height:
            float
            Height of header relative to the total height
        :param lines:
            list
            A list of Line objects
        :param seismic_traces:
            A SeismicTraces objects
        :param scale:
            str
            'linear' or 'log'
        :param shared_x_scale:
            bool
            If True, all lines are plotted against the x axis of the first line. If False, each line gets its own x axis
        """
        if lines is None:
            lines = []
        self._lines = lines
        self.shared_x_scale = shared_x_scale
        self._seismic_traces = seismic_traces
        self._rel_width = rel_width
        self._rel_header_height = rel_header_height
        self._name = name
        if scale is None:
            scale = 'linear'
        self.scale = scale

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, new_name):
        self._name = new_name

    @property
    def rel_width(self):
        return self._rel_width

    @rel_width.setter
    def rel_width(self, rw):
        self._rel_width = rw

    @property
    def rel_header_height(self):
        return self._rel_header_height

    @rel_header_height.setter
    def rel_header_height(self, rh):
        self._rel_header_height = rh

    @property
    def lines(self):
        return self._lines

    @lines.setter
    def lines(self, l: list):
        for _line in l:
            if not isinstance(_line, Line):
                raise IOError('{} is not a Line object'.format(_line))
        self._lines = l

    def add_line(self, _line):
        if not isinstance(_line, Line):
            raise IOError('{} is not a Line object'.format(_line))
        self._lines.append(_line)

    @property
    def seismic_traces(self):
        return self._seismic_traces

    @seismic_traces.setter
    def seismic_traces(self, st: SeismicTraces):
        if not isinstance(st, SeismicTraces):
                raise IOError('{} is not a SeismicTraces object'.format(st))
        self._seismic_traces = st

    def __len__(self):
        if self.seismic_traces is not None:
            return 1
        else:
            return len(self.lines)


class Line:
    """
    Simple class for defining a line object
    """
    def __init__(self,
                 x: str,
                 y: str,
                 cds: ColumnDataSource,
                 style: Template | None = None
                 ):
        """

        :param x:
            string
            Name of X variable
        :param y:
            string
        :param cds:
            ColumnDataSource that can be updated interactively in bokeh.
            The x and y must be strings that exists within this cds. E.G.
            > cds = ColumnDataSource(dict(alpha=<some data>, beta=<some other data>))
            > Line(x='alpha', y='beta', cds=cds)
        :param style:
            Template
            Template object which we use to create the line arguments that goes to the bokeh.figure.line() method.
            Most important arguments are:
            line_color='black', line_style='solid,  line_width=1, name='name'
        """
        self._x = x
        self._y = y
        self.cds = cds
        if style is None:
            style = Template(**dict(line_color='black', line_style='solid', line_width=2, name='TEST',
                                    min=1000., max=13000.))
        self.style = style
        self._name = style.name

    def __len__(self):
        return len(self.cds.data[self.x])

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, new_name):
        self._name = new_name

    @property
    def x(self):
        return self._x

    @property
    def y(self):
        return self._y

    @property
    def line_args(self):
        # handle linestyle
        # if self.style.line_style == '-':
        #     line_dash = 'solid'
        # elif self.style.line_style == '--':
        #     line_dash = 'dashed'
        # elif self.style.line_style == ':':
        #     line_dash = 'dotted'
        # elif self.style.line_style == '-.':
        #     line_dash = 'dotdash'
        if self.style.line_style in ['-', '--', ':', '.-', '-.']:
            line_dash = line_dashes[self.style.line_style]
        else:
            line_dash = 'solid'

        _d = {'line_color': 'blue' if self.style.line_color is None else self.style.line_color,
              'line_width': 1.0 if self.style.line_width is None else self.style.line_width,
              'line_dash': line_dash,
              'legend_label': self.style.name}
        return _d

    @property
    def min(self):
        if self.cds is None:
            return np.nanmin(self.x)
        else:
            return np.nanmin(self.cds.data[self.x])

    @property
    def max(self):
        if self.cds is None:
            return np.nanmax(self._x)
        else:
            return np.nanmax(self.cds.data[self.x])

    @property
    def units(self) -> str:
        units = ''
        if self.style is not None and self.style.units is not None:
            units = self.style.units
        return units


    def x_range(self, from_style=False):
        _min = None
        _max = None
        if from_style:
            if 'min' in list(self.style.keys()):
                _min = self.style.min
            if 'max' in list(self.style.keys()):
                _max = self.style.max

        if _min is None:
            _min = self.min
        if _max is None:
            _max = self.max
        return _min, _max

class WellPlotter(LogPlotter):
    """
    Class for plotting well logs from one well
    """
    from blixt_geo_py.core.well import Well
    from blixt_geo_py.core.core import Cutoffs

    def __init__(self,
                 well: Well,
                 column_content: list,
                 buffer: float | None = None,
                 width: int | None = None,
                 height: int | None = None,
                 scales: list | None = None,
                 rel_widths: list | None = None,
                 ):
        """
        Attempts to plot logs side by side, or together, in different "columns", utilizing the interactive plotting
        possibilities in bokeh
        :param well:
            well object, new format from well.py
        :param column_content:
            list
            List  of lists that contain the names of the logs to plot in each column
            E.G.
                [['rhob', 'neu'], ['vp', 'vs']]
        :param buffer:
            float
            distance in meters
            Log is plotted from top of working interval - buffer to base of working interval + buffer
            Default is 50 m
        :param width:
        :param height:
        :param scales:
            list of strings determining the x scale of each column
            ['log', 'linear'
        :param rel_widths:
            list of floats determining the relative width of each column
            [1., 2., 1.
        :return:
        """
        from blixt_geo_py.utils.utils import print_info

        # Used by add_interval_table()
        self.well_name = well.name
        # This is necessary if we want to be able to use cutoffs to mask out data
        self.data_source = well.data_source()
        self.cds = self.data_source.cds

        # Check that the requested logs exists in the well
        for _col in column_content:
            # Iterate over a copy of the list by slicing!
            for _log in _col[:]:
                if _log not in well.get_log_names:
                    print_info('Log {} does not exist in {}'.format(_log, well.name), 'warning', logger)
                    # flat_list.remove(_log)
                    _col.remove(_log)

        if scales is None:
            scales = ['linear'] * len(column_content)
        if rel_widths is None:
            rel_widths = [1.] * len(column_content)
        if buffer is None:
            buffer = 50.
        if width is None:
            width = 800
        if height is None:
            height = 1000

        # Gather data that should be plotted in each of the columns
        plot_columns = []

        # if wis is not None:
        #     # add an extra column to hold the intervals
        #     strati_col = LogColumn('strati', rel_width=0.3)
        #     plot_columns.append(strati_col)

        for _i, _c in enumerate(column_content):
            plot_columns.append(
                LogColumn(
                    'column_{}'.format(str(_i)),
                    rel_width=rel_widths[_i],
                    # lines=[well.get_log_curve(_l).get_line() for _l in _c],
                    lines=[Line(x=_l, y='md', cds=self.cds, style=self.data_source.templates[_l]) for _l in _c],
                    scale=scales[_i])
            )
        super().__init__(width=width, height=height, columns=plot_columns, tools=None)
        # The log type of each log, used to link the lines to the templates dialog
        self.log_types = {_log.name: _log.log_type for _log in (well.logs or []) if _log.log_type is not None}


    def add_cutoffs_table(self, cutoffs=None, width: int | None = None, grid=None, common_cds=None):
        """
        Adds a table of classification rules (cutoffs) that masks the data of all logs in the plot. The masked data
        is shown dimmed, and the plot updates in the browser as soon as a rule is changed. Call it after draw()

        :param cutoffs:
            The rules to start with: a Cutoffs object, a list of Cutoffs objects or CutoffRule, or a
            ClassificationTable (e.g. the cutoffs_table of a CrossPlotter) to share it. None gives an empty table,
            where rules can be added
        :param width:
            int
        :param grid:
            The plot from draw(). Default is the plot of the last draw()
        :param common_cds:
            Default is the data source of the well
        :return:
            bokeh column layout with the table, its buttons and a status line
        """
        if common_cds is None:
            common_cds = self.cds
        return super().add_cutoffs_table(cutoffs, width, grid=grid, common_cds=common_cds)

    def add_interval_table(self, working_intervals, well_name: str | None = None, column_index: int | None = None,
                           width: int | None = None, grid=None):
        """
        Same as LogPlotter.add_interval_table(), but the well name is the name of the well of this plot
        """
        if well_name is None:
            well_name = self.well_name
        return super().add_interval_table(working_intervals, well_name=well_name, column_index=column_index,
                                          width=width, grid=grid)

    def link_templates(self, grid: gridplot, log_cds: ColumnDataSource, log_types: dict | None = None):
        """
        Same as LogPlotter.link_templates(), but the log types are taken from the logs of the well
        """
        if log_types is None:
            log_types = self.log_types
        super().link_templates(grid, log_cds, log_types)

def create_column_figure(_column: LogColumn,
                         _w: Span | None,
                         _h: Span | None,
                         _width: int,
                         _height: int,
                         _y_range_flipped: bool,
                         _x_axis_visible: bool,
                         _y_axis_visible: bool,
                         _tools: list | None,
                         _title: str | None = None) -> bokeh.plotting.figure:
    """
    Creates a figure for one column

    :param _column:
        LogColumn
    :param _w:
        Span
        Width setting for the shared crosshair
    :param _h:
        Span
        Height setting for the shared crosshair
    :param _width:
        int
        Width of a default column in pixels
    :param _height:
        int
        height of figure in pixels
    :param _y_range_flipped:
        bool
        Set to True to flip the y-axis range
    :param _x_axis_visible:
        bool
        Set to True to show the x-axis
    :param _y_axis_visible:
        bool
        Set to True to show the y-axis
    :param _tools:
        list
        List of tools included in the toolbar, Except for CrossHairTool, which is added separately
    :return:
        Bokeh figure
    """
    if _w is None:
        _w = Span(dimension="width", line_dash="dashed", line_width=1)
    if _h is None:
        _h = Span(dimension="height", line_dash="dashed", line_width=1)
    if _tools is None:
        _tools = "pan,wheel_zoom,box_zoom,reset"

    _p = figure(width=int(_column.rel_width * _width),
                height=int(_height * (1. - _column.rel_header_height)),
                x_axis_location = 'above',
                x_axis_type = _column.scale,
                tools=_tools,
                title=_title)  # , active_inspect=None)
    # style the plot
    _p.toolbar.logo = None
    _p.add_tools(CrosshairTool(overlay=(_w, _h)))
    hover = _p.select(dict(type=HoverTool))
    hover.tooltips = [("(x,y)", "($x, $y)"), ("Value", "@value")]

    if len(_column.lines) > 0:
        _p.x_range = Range1d(*_column.lines[0].x_range(from_style=True))

    _p.xaxis.visible = _x_axis_visible
    _p.xaxis.axis_label_text_font_size='10px'
    _p.xaxis.major_label_text_font_size='10px'
    _p.xaxis.axis_label_standoff=0

    # Add lines with log curves, if they exist in this column
    add_lines(_p, _column)

    # Add seismic, if it exists in this column
    add_seismic_traces(_p, _column)

    _p.y_range.flipped = _y_range_flipped
    _p.yaxis.visible = _y_axis_visible

    # add legends if they exists
    if len(_p.legend) > 0:
        _p.legend.click_policy = 'hide'
        _p.legend.location = 'top_right'
        _p.legend.label_text_font_size = '8pt'

    return _p


def add_lines(_p: bokeh.plotting.figure,
              _column: LogColumn,
              ):
    """
    Add lines to the column figure
    :param _p:
    :param _column:
    :return:
    """
    from blixt_geo_py.utils.utils import print_info
    extra_axes = []
    for j, _line in enumerate(_column.lines):
        _legend_label = _line.line_args['legend_label']
        if j == 0:
            if _line.cds is None:
                print_info('Specifying a line with X and Y arrays is to be deprecated, Use a CDS',
                           'warning', logger)
                _p.line(x=_line.x, y=_line.y, name=_line.name,  **_line.line_args)
            else:
                _p.line(x=_line.x, y=_line.y, source=_line.cds, name=_line.name, **_line.line_args)
            _p.xaxis.axis_label = '{} [{}]'.format(_legend_label, _line.units)
            _p.x_range = Range1d(*_line.x_range(from_style=True))
            # print('XXX', _p.x_range.start, _p.x_range.end)
        elif _column.shared_x_scale and _line.cds is not None:
            _p.line(x=_line.x, y=_line.y, source=_line.cds, name=_line.name, **_line.line_args)
        else:
            _p.extra_x_ranges[_legend_label] = Range1d(*_line.x_range(from_style=True))
            if _line.cds is None:
                _p.line(x=_line.x, y=_line.y, name=_line.name, **_line.line_args, x_range_name=_legend_label)
            else:
                _p.line(x=_line.x, y=_line.y, source=_line.cds, name=_line.name, **_line.line_args, x_range_name=_legend_label)
            if _column.scale == 'log':
                this_ax = LogAxis(axis_label='{} [{}]'.format(_legend_label, _line.units), x_range_name=_legend_label,
                                     axis_label_text_font_size='10px',
                                     major_label_text_font_size = '10px',  # )  # ,
                                     axis_label_standoff=0)  # this only adds space between new axes and its label
            else:
                this_ax = LinearAxis(axis_label='{} [{}]'.format(_legend_label, _line.units), x_range_name=_legend_label,
                                     axis_label_text_font_size='10px',
                                     major_label_text_font_size = '10px',  # )  # ,
                                     axis_label_standoff=0)  # this only adds space between new axes and its label
            extra_axes.append(this_ax)
    for _ax in extra_axes:
        _p.add_layout(_ax, 'above')


def add_seismic_traces(_p: bokeh.plotting.figure,
                _column: LogColumn):
    """
    Similar to add_line(), but adds the seismic traces to the given column _column
    :param _p:
    :param _column:
    :return:
    """
    from blixt_geo_py.core.seismic import seismic_color_map
    trace_cds = None
    _seismic_color_map = None
    if _column.seismic_traces is not None:
        _seismic = _column.seismic_traces
        if _seismic.cds is None:
            trace_cds = ColumnDataSource({'value': [_seismic.traces.T]})
            min_val = np.nanmin(_seismic.traces)
            max_val = np.nanmax(_seismic.traces)
        else:
            trace_cds = _seismic.cds
            min_val = np.nanmin(trace_cds.data['value'])
            max_val = np.nanmax(trace_cds.data['value'])
        _seismic_color_map = seismic_color_map(min_val=min_val, max_val=max_val)
        if trace_cds is not None:
            # _p.image('value', source=trace_cds, color_mapper=_seismic_color_map, dh=test_data_length, dw=128,
            #          x=0, y=0)
            _p.image('value', source=trace_cds, color_mapper=_seismic_color_map,
                     dh=np.max(_seismic.y) - np.min(_seismic.y),
                     dw=np.max(_seismic.x) - np.min(_seismic.x) + 1.,
                     x=np.min(_seismic.x),
                     y=np.min(_seismic.y)
                     )

            _p.xaxis.axis_label = _seismic.title
            # add color bar
            color_bar = ColorBar(color_mapper=_seismic_color_map,
                                 # title='Seismic',
                                 title_text_align = 'right',
                                 label_standoff=3, major_label_text_font_size='10px')
            _p.add_layout(color_bar, 'above')


def add_color_amp(_p):
    from bokeh.models import NumericInput
    orig_max_val = _p._property_values['above'][1].color_mapper.high
    color_amp_factor = NumericInput(value=100, low=10, high=500,
                                    title="Boost color scale (10 - 500%)")
    color_amp_factor.js_on_change('value', CustomJS(
        args=dict(
            c_amp=color_amp_factor,
            c_map=_p._property_values['above'][1].color_mapper,
            max_val=orig_max_val),
        code="""
            c_map.high = max_val * c_amp.value/100.
            c_map.low = -1. * max_val * c_amp.value/100.
            console.log('test:', c_amp.value);
            """))

    return color_amp_factor


def add_strat_table(_p: bokeh.plotting.figure,
                    stratigraphy,
                    width: int | None = None,
                    column_index: int | None = None,
                    well_name: str | None = None) -> bokeh.models.DataTable:
    """
    Adds the stratigraphic levels (working intervals) of one well to the plot, and returns a table that controls them.
    The table shares its Show, Stratigraphy, Level and Color columns with the WorkingIntervalsTable in core.py.

    :param _p:
        Figure to add the stratigraphy too, e.g. the gridplot, or the layout with a title, from LogPlotter.draw()
    :param stratigraphy:
        One of:
        - dict, with at least these key : value pairs:
            'name' : list with the name of each level
            'top' : list of depths [m MD] to the top of each level
          Optional key : value pairs
            'base' : List of depths [m MD] to the base of each level
            'visible' : List of bool
            'level' : List of levels (e.g. 'Group', 'Formation', 'Member')
            'color' :
            'line_style' :
            'line_width' : List of integers
            'font_size' : List of strings, e.g. ['10px', ...]
          e.g. Intervals.get_intervals_dict(well_name)
        - Intervals (blixt_geo_py.core.core), together with well_name
        - WorkingIntervalsTable (blixt_geo_py.core.core), together with well_name. The Show checkboxes are then linked
          both ways with the 'use' (Show) column of that table: switching an interval off in one of them switches it
          off in the other, and in every other plot linked to the same table, e.g. the CrossPlotter that the table
          belongs to (CrossPlotter.interval_table, applied with its 'Apply masks' button). The intervals start with
          the Show state of the table. This runs in the browser, so it also works in a static html page
    :param width:
        width in pixels
    :param column_index:
        int or None
        The figure _p has several columns, or children. If column_index is not None, it plots the graphical
        visualization of intervals (colored rectangles) in this column
    :param well_name:
        str
        Name of the well, needed when stratigraphy is an Intervals or a WorkingIntervalsTable
    :return:
        DataTable
    """
    from blixt_geo_py.core.core import Intervals, WorkingIntervalsTable

    linked_table = None
    if isinstance(stratigraphy, (Intervals, WorkingIntervalsTable)):
        if well_name is None:
            raise ValueError('well_name is needed when the stratigraphy is given as {}'.format(
                type(stratigraphy).__name__))
        if isinstance(stratigraphy, WorkingIntervalsTable):
            linked_table = stratigraphy
            stratigraphy = linked_table.well_intervals(well_name)
        else:
            stratigraphy = stratigraphy.get_intervals_dict(well_name)
    elif isinstance(stratigraphy, dict):
        # A copy, so that the default values added below don't change the caller's dictionary
        stratigraphy = dict(stratigraphy)
    else:
        raise TypeError('stratigraphy must be a dict, an Intervals or a WorkingIntervalsTable, not {}'.format(
            type(stratigraphy).__name__))

    # _p can be the column layout returned by LogPlotter.draw() when it is given a title
    _p = get_grid_plot(_p)
    if width is None:
        width = 600
    code = """
        //Try to loop over all spans
        const data = source.data;
        const mid_points = new Float64Array(data['top'].length);
        const heights = new Float64Array(data['top'].length);
        for (var i = 0; i < spans.length; i++) {
            // The Show checkbox gives true / false, the initial data can also be 1 / 0
            const boolValue = Boolean(data['visible'][i]);
            spans[i].location = data['top'][i];
            spans[i].line_color = data['color'][i];
            spans[i].visible = boolValue;
            spans[i].line_dash = data['line_style'][i];
            spans[i].line_width = data['line_width'][i];
            mid_points[i] = 0.5 * (data['top'][i] + data['base'][i])
            heights[i] = data['base'][i] - data['top'][i]
        };
        source.data['mid'] = mid_points
        source.data['height'] = heights
        source.change.emit();
        """
    _necessary_keys = ['name', 'top']
    _optional_keys = ['base', 'visible', 'level', 'color', 'line_style', 'line_width', 'font_size']
    _current_keys = list(stratigraphy.keys())
    for _key in _necessary_keys:
        if _key not in _current_keys:
            raise IOError('Necessary key {} is lacking in stratigraphy dictionary'.format(_key))

    for _key in _optional_keys:
        # give default values to keys not listed among _current_keys
        if _key not in _current_keys:
            if _key == 'base':
                stratigraphy[_key] = stratigraphy['top']
            elif _key == 'visible':
                stratigraphy[_key] = [True] * len(stratigraphy['top'])
            elif _key == 'level':
                stratigraphy[_key] = [1 if np.mod(i, 2) == 0 else 2 for i in range(len(stratigraphy['top']))]
            elif _key == 'color':
                stratigraphy[_key] = ['blue'] * len(stratigraphy['top'])
            elif _key == 'line_style':
                stratigraphy[_key] = ['solid'] * len(stratigraphy['top'])
            elif _key == 'line_width':
                stratigraphy[_key] = [2] * len(stratigraphy['top'])
            elif _key == 'font_size':
                stratigraphy[_key] =['12px'] * len(stratigraphy['top'])

    # create extra source items
    stratigraphy['mid'] = list(0.5 * (np.array(stratigraphy['top']) + np.array(stratigraphy['base'])))
    stratigraphy['height'] = list(np.array(stratigraphy['base']) - np.array(stratigraphy['top']))

    stratigraphy_frame = DataFrame(stratigraphy)

    names = [str(_n) for _n in sorted(stratigraphy_frame['name'].unique())]
    table_columns = WorkingIntervalsTable.strat_table_columns(names)

    strati_cds = ColumnDataSource(stratigraphy_frame)

    def spans():
        _tmp = []
        for _i, _name in enumerate(strati_cds.data['name']):
            _tmp.append(Span(location=strati_cds.data['top'][_i], dimension='width',
                             line_width=strati_cds.data['line_width'][_i],
                             line_dash=strati_cds.data['line_style'][_i],
                             line_color=strati_cds.data['color'][_i],
                             visible=bool(strati_cds.data['visible'][_i])))
        return _tmp

    def strati_units():
        if column_index is not None:
            for _i, _name in enumerate(strati_cds.data['name']):
                glyph = Rect(x="level", y="mid", width=1, height="height", angle=0, fill_color="color",
                             fill_alpha='visible', line_width=0.)
                _p.children[column_index][0].add_glyph(strati_cds, glyph)
            _p.children[column_index][0].xgrid.grid_line_color = None

    strati_units()

    # Add text
    # When the intervals are drawn in the first column, the names are written in their boxes below instead
    if column_index != 0:
        text_glyph = Text(x=_p.children[0][0].x_range.start, y='top',
                          text='name', text_font_size='font_size', text_alpha='visible')
        _p.children[0][0].add_glyph(strati_cds, text_glyph)
    if column_index is not None:
        text_glyph = Text(x='level', y='mid',
                          text='name', text_font_size='font_size', text_font_style='bold',
                          text_alpha='visible', text_align='center', text_baseline='middle',
                          angle=90., angle_units='deg')
        _p.children[column_index][0].add_glyph(strati_cds, text_glyph)

    _spans = spans()
    for _span in _spans:
        for i, _child in enumerate(_p.children):
            _child[0].add_layout(_span)

    span_callback = CustomJS(args=dict(source=strati_cds, spans=_spans), code=code)

    strati_cds.js_on_change('patching', span_callback)  # 'patching' is important!

    if linked_table is not None:
        link_shown_intervals(linked_table.cds, strati_cds)

    return DataTable(
        source=strati_cds,
        columns=table_columns,
        editable=True,
        width=width,
        index_position=-1,
        index_header='row index',
        index_width=60)


def link_shown_intervals(intervals_cds: ColumnDataSource, strati_cds: ColumnDataSource) -> None:
    """
    Links, both ways and in the browser, the 'use' (Show) column of a WorkingIntervalsTable cds (one row per interval
    name) with the 'visible' (Show) column of a stratigraphy cds of add_strat_table() (one row per occurrence of each
    interval in one well).

    The changes are applied with patch(), as an edit in the table does, so that the other callbacks of the cds (e.g.
    the update of the lines in the log plot) run, and the change reaches Python. Only values that differ are patched,
    so the two callbacks don't trigger each other forever.
    """
    to_strat = CustomJS(args=dict(wis=intervals_cds, strat=strati_cds), code="""
        const use = new Map();
        for (let i = 0; i < wis.data['name'].length; i++) {
            use.set(wis.data['name'][i], Boolean(wis.data['use'][i]));
        }
        const patches = [];
        for (let j = 0; j < strat.data['name'].length; j++) {
            const name = strat.data['name'][j];
            if (use.has(name) && Boolean(strat.data['visible'][j]) !== use.get(name)) {
                patches.push([j, use.get(name)]);
            }
        }
        if (patches.length > 0) {
            strat.patch({visible: patches});
        }
    """)
    # The callbacks of a 'patching' event are not told which rows were changed, so the last known Show state of each
    # row is kept (in the browser) to find them. This matters when an interval occurs more than once in the well
    last_shown = [bool(_v) for _v in strati_cds.data['visible']]
    to_intervals = CustomJS(args=dict(wis=intervals_cds, strat=strati_cds, last_shown=last_shown), code="""
        const changed = new Map();
        const visible = strat.data['visible'];
        for (let j = 0; j < visible.length; j++) {
            const now = Boolean(visible[j]);
            if (now !== last_shown[j]) {
                changed.set(strat.data['name'][j], now);
                last_shown[j] = now;
            }
        }
        const patches = [];
        for (let i = 0; i < wis.data['name'].length; i++) {
            const name = wis.data['name'][i];
            if (changed.has(name) && Boolean(wis.data['use'][i]) !== changed.get(name)) {
                patches.push([i, changed.get(name)]);
            }
        }
        if (patches.length > 0) {
            wis.patch({use: patches});
        }
    """)
    intervals_cds.js_on_change('patching', to_strat)
    strati_cds.js_on_change('patching', to_intervals)


def _unit_conversions(parameters: list, log_units: dict | None, units: list) -> list:
    """
    For add_classification_table(): how to convert a rule limit given in one of the units to the units of each log,
    as [log, unit, a, b], so that  limit_in_log_units = a + b * limit.
    A pair that can't be converted (different dimensions) is left out, and a rule using it is then ignored.
    Without log_units, all limits are used as they are (a = 0, b = 1)
    """
    from blixt_geo_py import Q_
    if log_units is None:
        return []
    dimensionless = {'', 'fract', 'fraction', 'frac', 'dimensionless'}
    conversions = []
    for _log in parameters:
        _lu = log_units.get(_log)
        if _lu is None:
            # Unknown units of the log: use the limits as they are
            conversions += [[_log, _u, 0., 1.] for _u in units]
            continue
        for _u in units:
            try:
                _a = Q_(0., _u).to(_lu).magnitude
                _b = Q_(1., _u).to(_lu).magnitude - _a
                conversions.append([_log, _u, float(_a), float(_b)])
            except Exception:
                if _u == _lu or (_u in dimensionless and _lu in dimensionless):
                    conversions.append([_log, _u, 0., 1.])
    return conversions


def add_classification_table(_p,
                             cutoffs=None,
                             data_cds: ColumnDataSource | None = None,
                             log_units: dict | None = None,
                             width: int | None = None,
                             dim_color: str = 'lightgray') -> Column:
    """
    Adds a table of cutoff rules (e.g. vcl < 0.5, phie > 0.1) and a table of classes made from them (e.g. Sand =
    vcl < 0.5 AND phie > 0.1) to a log plot, which mask the data of all the lines in the plot, like the
    ClassificationTable of the CrossPlotter.

    The classes that are ticked 'Use as cutoff' are combined with OR, and each class is the AND of its rules. They are
    evaluated in the browser at each depth sample, and the lines then only show the samples that belong to a ticked
    class, on top of a dimmed (grey) copy of the full curves. With no class ticked, all data is shown. Rules and
    classes can be edited, added and deleted in the tables, and the plot updates at once, also in a static html page.

    :param _p:
        The plot, e.g. the gridplot, or the layout with a title, from LogPlotter.draw() or WellPlotter.draw()
    :param cutoffs:
        The rules, and the classes, to start with (no class is used as cutoff to start with), see
        ClassificationTable(): a Cutoffs object (one class), a list of Cutoffs objects (one class each), a list of
        CutoffRule, or a ClassificationTable. None gives empty tables, where rules and classes can be added
    :param data_cds:
        ColumnDataSource
        The data of the lines that are masked. All the columns of the plot must share it, so that a rule on one log
        masks the data in all columns (as in WellPlotter). Default is the data source of the lines in the plot, when
        they share one
    :param log_units:
        dict
        Units of each log, e.g. {'vcl': 'fraction', 'vp': 'm/s'}, used to convert the limits of the rules, which are
        given in the units of the Units column. Without it, the limits are used as they are
    :param width:
        int
        Width of the tables in pixels
    :param dim_color:
        str
        Color of the dimmed copy of the curves, shown when any class is used
    :return:
        bokeh column layout with the rules table, the classes table, and a line telling which classes are used (and
        which rules are ignored, e.g. for units that don't match the log)
    """
    from bokeh.models import GlyphRenderer
    from bokeh.models.glyphs import Line as LineGlyph
    from blixt_geo_py.core.core import ClassificationTable

    grid = get_grid_plot(_p)
    if width is None:
        width = 600

    if isinstance(cutoffs, ClassificationTable):
        table = cutoffs
    else:
        table = ClassificationTable(rules=cutoffs, width=width)

    # The line renderers of the plot, and the data source they share
    figures = [_child[0] for _child in grid.children]
    line_renderers = [(_f, _r) for _f in figures for _r in _f.renderers
                      if isinstance(_r, GlyphRenderer) and isinstance(_r.glyph, LineGlyph)
                      and isinstance(_r.data_source, ColumnDataSource)]
    if data_cds is None:
        sources = []
        for _, _r in line_renderers:
            if _r.data_source not in sources:
                sources.append(_r.data_source)
        if len(sources) != 1:
            raise ValueError('The lines of the plot use {} data sources: give the one to mask with data_cds'.format(
                len(sources)))
        data_cds = sources[0]
    line_renderers = [(_f, _r) for _f, _r in line_renderers if _r.data_source is data_cds]
    if len(line_renderers) == 0:
        raise ValueError('No lines in the plot use the given data_cds')

    # The depth (y) columns are never masked
    y_columns = sorted({_r.glyph.y for _, _r in line_renderers if isinstance(_r.glyph.y, str)})
    parameters = [_k for _k in data_cds.data if _k not in y_columns and _k != 'mask'
                  and len(data_cds.data[_k]) > 0 and np.issubdtype(np.asarray(data_cds.data[_k]).dtype, np.number)]

    rules_cds = table.rules_table.cds
    classes_cds = table.cds
    units = sorted({str(_u) for _u in rules_cds.data['units'] if _u is not None} |
                   {str(_u) for _u in (log_units or {}).values() if _u is not None} | {''})
    conversions = _unit_conversions(parameters, log_units, units)

    # An unchanging copy of the data, from which the mask is calculated, and which the dimmed curves show
    full_cds = ColumnDataSource(data={_k: deepcopy(_v) for _k, _v in data_cds.data.items()})
    dimmed = []
    for _f, _r in line_renderers:
        _kwargs = {}
        if _r.x_range_name != 'default':
            _kwargs['x_range_name'] = _r.x_range_name
        dimmed.append(_f.line(x=_r.glyph.x, y=_r.glyph.y, source=full_cds, line_color=dim_color,
                              line_width=_r.glyph.line_width, level='underlay', visible=False, **_kwargs))

    rules_layout, classes_layout = table.draw(parameters, units, log_units)
    status = Div(text='<div style="font-size:11px">No class used as cutoff: all data is shown</div>', width=width)

    apply_classes = CustomJS(
        args=dict(rules=rules_cds, classes=classes_cds, data=data_cds, full=full_cds, dimmed=dimmed,
                  y_columns=y_columns, conversions=conversions, convert=log_units is not None, status=status),
        code="""
        const rd = rules.data;
        const cd = classes.data;
        const conv = new Map(conversions.map((c) => [c[0] + '|' + c[1], [c[2], c[3]]]));
        const n = full.data[y_columns[0]].length;

        // The rules that can be used, by name, and the ones that are ignored
        const valid = new Map();
        const ignored = new Map();
        for (let i = 0; i < rd['name'].length; i++) {
            const param = rd['log'][i];
            const text = param + ' ' + rd['operator'][i] + ' ' + rd['limits'][i] + ' ' + (rd['units'][i] ?? '');
            let limits = String(rd['limits'][i]).split(',').map((s) => parseFloat(s));
            const ab = convert ? conv.get(param + '|' + (rd['units'][i] ?? '')) : [0, 1];
            if (!(param in full.data) || ab === undefined || limits.length == 0 || limits.some((v) => !isFinite(v))
                    || !['<', '<=', '>', '>=', '><', '==', '!='].includes(rd['operator'][i])
                    || (rd['operator'][i] == '><' && limits.length % 2 != 0)) {
                ignored.set(rd['name'][i], text);
                continue;
            }
            valid.set(rd['name'][i], {param: param, op: rd['operator'][i], limits: limits.map((v) => ab[0] + ab[1] * v),
                                      text: text});
        }

        const passes = (rule, v) => {
            const l0 = rule.limits[0];
            switch (rule.op) {
                case '<': return v < l0;
                case '<=': return v <= l0;
                case '>': return v > l0;
                case '>=': return v >= l0;
                case '==': return v == l0;
                case '!=': return v != l0;
                case '><':
                    for (let p = 0; p + 1 < rule.limits.length; p += 2) {
                        if (v >= rule.limits[p] && v <= rule.limits[p + 1]) {
                            return true;
                        }
                    }
                    return false;
            }
            return true;
        };

        // OR over the classes used as cutoff, of the AND of the rules of each class
        const used = [];
        const ignored_used = new Set();
        let keep = null;
        for (let c = 0; c < cd['name'].length; c++) {
            if (!cd['use'][c]) {
                continue;
            }
            const class_rules = [];
            for (const name of Array.from(cd['rules'][c] ?? [])) {
                if (valid.has(name)) {
                    class_rules.push(valid.get(name));
                } else if (ignored.has(name)) {
                    ignored_used.add(ignored.get(name));
                }
            }
            used.push(cd['name'][c] + (class_rules.length > 0 ? ' (' + class_rules.map((r) => r.text).join(' AND ') + ')'
                                                             : ' (no rules: all data)'));
            if (keep === null) {
                keep = new Array(n).fill(false);
            }
            for (let k = 0; k < n; k++) {
                if (keep[k]) {
                    continue;
                }
                let ok = true;
                for (const rule of class_rules) {
                    if (!passes(rule, full.data[rule.param][k])) {
                        ok = false;
                        break;
                    }
                }
                keep[k] = ok;
            }
        }
        if (keep === null) {
            keep = new Array(n).fill(true);
        }

        const new_data = {};
        for (const key of Object.keys(full.data)) {
            const col = full.data[key];
            if (key == 'mask') {
                new_data[key] = keep.slice();
            } else if (used.length > 0 && !y_columns.includes(key) && col.length > 0
                       && (ArrayBuffer.isView(col) || typeof col[0] === 'number')) {
                const masked = new Float64Array(n);
                for (let k = 0; k < n; k++) {
                    masked[k] = keep[k] ? col[k] : NaN;
                }
                new_data[key] = masked;
            } else {
                new_data[key] = col;
            }
        }
        data.data = new_data;
        for (const r of dimmed) {
            r.visible = used.length > 0;
        }
        let txt = used.length > 0 ? 'Showing the data in: ' + used.join(' OR ')
                                  : 'No class used as cutoff: all data is shown';
        if (ignored_used.size > 0) {
            txt += '<br><span style="color:#b00">Ignored rules (check the parameter, operator, units and limits): '
                   + Array.from(ignored_used).join(', ') + '</span>';
        }
        status.text = '<div style="font-size:11px">' + txt + '</div>';
    """)
    for _cds in [rules_cds, classes_cds]:
        _cds.js_on_change('patching', apply_classes)
        _cds.js_on_change('data', apply_classes)

    return column(rules_layout, classes_layout, status)


def get_grid_plot(layout: LayoutDOM) -> GridPlot | LayoutDOM:
    """
    Returns the first GridPlot found in the layout, e.g. the gridplot in the column layout returned by
    LogPlotter.draw() when it is given a title. Returns the layout itself if it contains no GridPlot
    """
    if isinstance(layout, GridPlot):
        return layout
    if isinstance(layout, (Row, Column)):
        for child in layout.children:
            _grid = get_grid_plot(child)
            if isinstance(_grid, GridPlot):
                return _grid
    return layout


def select_column(grid: gridplot, column_name: str) -> figure:
    """
    Return the figure (column) named column_name of the gridplot grid
    :param grid:
        Bokeh gridplot
    :param column_name:
        str
        name of column
    :return:
        figure or None if not found
    """
    return grid.select_one({'name': column_name})


def select_line(grid: gridplot, line_name: str) -> bokeh.models.Line | None:
    """
    Return the figure (column) named column_name of the gridplot grid
    :param grid:
        Bokeh gridplot
    :param line_name:
        str
        name of line
    :return:
        Line or None if not found
    """
    from bokeh.models import Line
    grid = get_grid_plot(grid)
    _line = None
    for _i, _child in enumerate(grid.children):
        _line = _child[0].select_one({'name': line_name})
        if _line is not None:
            return _line
    return _line

def find_figures(obj):
    """Recursively find all Figure objects in a Bokeh layout."""

    figures = []

    if isinstance(obj, figure):
        figures.append(obj)

    elif isinstance(obj, GridPlot):
        # GridBox.children is a list of (child, row, col) tuples
        for child, _, _ in obj.children:
            figures.extend(find_figures(child))

    elif isinstance(obj, GridBox):
        # GridBox.children is a list of (child, row, col) tuples
        for child, _, _ in obj.children:
            figures.extend(find_figures(child))

    elif isinstance(obj, (Row, Column)):
        for child in obj.children:
            figures.extend(find_figures(child))

    # Other layout types can be added if needed

    return figures


def add_tool_to_layout(layout, tool):
    """
    Add tool to all figures in any nested layout.

    Useful for adding a tool to a gridplot, because merge_tools only works if the tools are added
    to all children of a gridplot
    However, it doesn't work! Because (from CoPilot):
        But after the gridplot is built:
            the merged toolbar is detached from the figures
            it does not watch for future changes
            assigning a new toolbar is not supported
            LayoutDOM objects don’t allow re-rendering toolbars in-place

        This is confirmed in Bokeh issues such as:
            “Merged toolbar does not update after modifying tools”
            “GridPlot toolbar is static after creation”
    """
    figs = find_figures(layout)
    for f in figs:
        f.add_tools(tool)
        if isinstance(tool, PointDrawTool):
            f.toolbar.active_tap = tool
