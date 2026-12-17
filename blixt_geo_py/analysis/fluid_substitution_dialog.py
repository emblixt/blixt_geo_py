# -*- coding: utf-8 -*-
"""
An interactive interface to the fluid substitution of run_fluid_substitution(), which is driven by the 'Fluids',
'Fluid mixtures', 'Minerals' and 'Mineral mixtures' sheets of the project table.

FluidSubstitutionDialog shows the four sheets in one Bokeh Dialog:
    - Fluids and Minerals are shown one row at a time, in a one-row editable table, where a drop down selects which
      fluid or mineral is shown
    - Fluid mixtures and Mineral mixtures are shown as editable tables, where rows can be added and deleted

    'Run' runs the fluid substitution on the wells with the edited (unsaved) values, and shows Vp, Vs and Density before
    and after the fluid substitution in one tab per well.
    'Save' writes the edits back to the project table, after making a backup of it (<name>.bak.xlsx).
    'Export' writes one las file per fluid substituted well.

Run, Save and Export are Python callbacks, so the dialog must be run in a Bokeh server (bokeh serve).
"""
import logging
import os
from copy import deepcopy

import numpy as np
import pandas as pd
from collections.abc import Callable

from bokeh.models import (Button, ColumnDataSource, CustomJS, DataTable, Dialog, Div, Select, TabPanel, Tabs,
                          TextInput, TableColumn, SelectEditor, StringEditor, NumberEditor, NumberFormatter,
                          HTMLTemplateFormatter)
from bokeh.plotting import column, row

from blixt_geo_py.analysis.fluid_substitution import run_fluid_substitution, fs_suffix, write_fs_las
from blixt_geo_py.core.core import Cutoffs, Intervals, LogTable
from blixt_geo_py.core.fluids_and_minerals import (read_sheet_table, clean_str, fluid_specs_from_frame,
                                                   mineral_specs_from_frame, substitution_cases_from_frame,
                                                   FLUIDS_REQUIRED, MINERALS_REQUIRED, FLUID_MIXTURES_REQUIRED,
                                                   MINERAL_MIXTURES_REQUIRED)
from blixt_geo_py.io.project_table_writer import normalize, backup, find_header_row, write_cells, write_rows
from blixt_geo_py.utils.utils import print_info

logger = logging.getLogger(__name__)

FLUID_METHODS = ['Batzle and Wang', 'User specified', 'Interpolation']
MINERAL_METHODS = ['', 'Interval average']
FLUID_TYPES = ['Brine', 'Oil', 'Gas', 'User specified', 'Gas condensate']
# The columns of the Fluids and Minerals sheets that hold text, the other columns hold numbers
TEXT_COLUMNS = {'Name', 'Calculation method', 'Gas mixing', 'Cutoffs'}
# Colors of the fluid substituted logs, the input logs keep the color of their template
FS_COLORS = ['#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf']
# The log types that are fluid substituted, and plotted
FS_LOG_TYPES = ['P velocity', 'S velocity', 'Density']
# The key columns of the mixture tables, shown first
KEY_HEADERS = ('Well name', 'Interval name')
# The background colors of the rows of the mixture tables, alternating between consecutive well and interval combos,
# and of the cells that are marked as bad
ROW_COLORS = ('#ffffff', '#e8eef7')
BAD_COLOR = '#ff9999'
# The fields of the mixture cds that hold the style of each row
STYLE_FIELDS = ('bg', 'bad', 'bad_interval')
CELL_TEMPLATE = ('<div style="background:<%= (BAD) ? \'' + BAD_COLOR + '\' : bg %>; margin:-4px -6px; '
                 'padding:4px 6px; height:100%"><%= value %></div>')


def _to_text(value) -> str:
    """
    Returns the value as it is shown in a text cell: '' for empty cells, and whole numbers without decimals, e.g. '1'
    """
    value = normalize(value)
    if value is None:
        return ''
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    return str(value)


def _to_number_or_text(value):
    """
    Returns a number if the text is a number (comma decimals are accepted), else the text. Used for writing the
    'Volume fraction' column, which holds either numbers, 'complement' or a log name
    """
    value = normalize(value)
    if isinstance(value, str):
        try:
            return float(value.replace(',', '.'))
        except ValueError:
            return value
    return value


class SpecSheet:
    """
    The Fluids, or Minerals, sheet of the project table, which is shown one row at a time in a one-row table, where a
    Select chooses which row to show
    """
    def __init__(self, sheet: str, table: pd.DataFrame, methods: list[str]):
        self.sheet = sheet
        self.methods = methods
        table = table[table['Name'].notna()].copy()
        table['Name'] = [clean_str(_n) for _n in table['Name']]
        # The fields of the cds, f0, f1, ..., and their header in the sheet. Name is shown in the select
        self.headers = {'f{}'.format(_i): _h for _i, _h in enumerate(table.columns) if _h != 'Name'}
        # All values of the sheet, {name: {header: value}}, with None for empty cells
        self.values = {_r['Name']: {_h: self._clean(_h, _r[_h]) for _h in self.headers.values()}
                       for _, _r in table.iterrows()}
        self.snapshot = deepcopy(self.values)
        self.select = Select(title=sheet[:-1], options=list(self.values), value=self.names[0] if self.names else '')
        self.current = self.select.value
        self.cds = ColumnDataSource(self._row_data(self.current))
        self.select.on_change('value', self._on_select)

    @staticmethod
    def _clean(header: str, value):
        return normalize(value, numeric=header not in TEXT_COLUMNS)

    @property
    def names(self) -> list[str]:
        return list(self.values)

    def _row_data(self, name: str) -> dict:
        _row = self.values.get(name, {})
        _data = {}
        for _field, _header in self.headers.items():
            _value = _row.get(_header)
            if _header in TEXT_COLUMNS:
                _data[_field] = ['' if _value is None else str(_value)]
            else:
                _data[_field] = [np.nan if _value is None else float(_value)]
        return _data

    def flush(self):
        """
        Stores the values of the one-row table in the row of the currently selected name
        """
        if self.current not in self.values or len(self.cds.data[list(self.headers)[0]]) == 0:
            return
        for _field, _header in self.headers.items():
            self.values[self.current][_header] = self._clean(_header, self.cds.data[_field][0])

    def show(self, name: str):
        """
        Shows the row of the given name in the one-row table
        """
        self.flush()
        self.current = name
        self.cds.data = self._row_data(name)
        if self.select.value != name:
            self.select.value = name

    def _on_select(self, attr, old, new):
        if new != self.current:
            self.show(new)

    def frame(self) -> pd.DataFrame:
        """
        Returns the (edited) sheet as a DataFrame, in the form read_sheet_table() returns it
        """
        self.flush()
        _rows = [dict(Name=_name, **{_h: (np.nan if _v is None else _v) for _h, _v in _row.items()})
                 for _name, _row in self.values.items()]
        return pd.DataFrame(_rows, columns=['Name'] + list(self.headers.values()))

    def changes(self) -> list[tuple]:
        """
        Returns the edited cells as a list of (name, header, new value)
        """
        self.flush()
        return [(_name, _h, _v) for _name, _row in self.values.items() for _h, _v in _row.items()
                if self.snapshot.get(_name, {}).get(_h) != _v]

    def saved(self):
        self.snapshot = deepcopy(self.values)

    def table(self, width: int) -> DataTable:
        number = NumberFormatter(format='0[.][0000]', nan_format='')
        columns = []
        for _field, _header in self.headers.items():
            if _header == 'Calculation method':
                editor = SelectEditor(options=self.methods)
            elif _header in TEXT_COLUMNS:
                editor = StringEditor()
            else:
                editor = NumberEditor(step=0.0001)
            columns.append(TableColumn(field=_field, title=_header, editor=editor, width=max(90, 7 * len(_header)),
                                       **({} if _header in TEXT_COLUMNS else dict(formatter=number))))
        return DataTable(source=self.cds, columns=columns, editable=True, width=width, height=60,
                         index_position=None, autosize_mode='none', sortable=False)


class MixtureSheet:
    """
    The Fluid mixtures, or Mineral mixtures, sheet of the project table, shown as an editable table.

    Only the rows with Use = Yes (that also pass the optional keep function) are shown, and there is no Use column.
    The other rows are hidden, and written back unchanged when saving.
    Well name and Interval name are the first columns, and the rows are sorted by them, so the rows of one well and
    interval are shown together. All values in the table are text, empty cells are ''
    """
    def __init__(self, sheet: str, table: pd.DataFrame, extra_headers: dict | None = None,
                 well_names: list[str] | None = None, keep: Callable[[dict], bool] | None = None):
        """
        :param sheet:
            str
            Name of the sheet
        :param table:
            pd.DataFrame
            The sheet, as read by read_sheet_table()
        :param extra_headers:
            dict
            {header: header it comes after} of optional columns the sheet may lack, e.g. {'Cutoffs': 'Volume fraction'}
        :param well_names:
            list
            The well names are shown with the same spelling as in this list (they are matched ignoring case)
        :param keep:
            Callable
            Called with each Use = Yes row ({header: value}), the row is hidden if it returns False
        """
        self.sheet = sheet
        self.editors = {}
        extra_headers = {} if extra_headers is None else extra_headers
        # The headers of the sheet, in the order of the sheet
        self.sheet_headers = [_h for _h in table.columns if not str(_h).startswith('Unnamed')]
        self.sheet_headers += [_h for _h in extra_headers if _h not in self.sheet_headers]
        # The headers of the table: Well name and Interval name first, and no Use column
        _headers = [_h for _h in self.sheet_headers if _h not in KEY_HEADERS + ('Use',) and _h not in extra_headers]
        for _h, _after in extra_headers.items():
            _headers.insert(_headers.index(_after) + 1 if _after in _headers else len(_headers), _h)
        _headers = list(KEY_HEADERS) + _headers
        self.headers = {'f{}'.format(_i): _h for _i, _h in enumerate(_headers)}
        self._well_names = {_w.lower(): _w for _w in (well_names or [])}

        shown, self.hidden = [], []
        for _, _r in table.iterrows():
            _row = {_h: self._value(_h, _r[_h] if _h in table.columns else None) for _h in self.sheet_headers}
            if all(_v is None for _v in _row.values()):
                continue
            if str(_row.get('Use') or '').lower() == 'yes' and (keep is None or keep(_row)):
                _row['Well name'] = self.well_name(_row['Well name'])
                shown.append(_row)
            else:
                self.hidden.append(_row)
        shown = sorted(shown, key=lambda _r: (str(_r['Well name'] or '').lower(),
                                              str(_r['Interval name'] or '').lower()))
        _data = {_f: [_to_text(_r[_h]) for _r in shown] for _f, _h in self.headers.items()}
        _data.update({_f: [''] * len(shown) for _f in STYLE_FIELDS})
        self.cds = ColumnDataSource(_data)
        self.snapshot = self.shown_rows()

    @staticmethod
    def _value(header: str, value):
        return _to_number_or_text(value) if header == 'Volume fraction' else normalize(value)

    def well_name(self, well):
        """
        Returns the well name with the spelling of the given well names
        """
        if not isinstance(well, str):
            return well
        return self._well_names.get(well.strip().lower(), well.strip())

    def field(self, header: str) -> str:
        return {_h: _f for _f, _h in self.headers.items()}[header]

    def __len__(self):
        return len(self.cds.data['f0'])

    def shown_rows(self) -> list[dict]:
        """
        Returns the rows of the table as {header: value}, as written to the project table
        """
        return [{_h: self._value(_h, self.cds.data[_f][_i]) for _f, _h in self.headers.items()}
                for _i in range(len(self))]

    def rows(self) -> list[dict]:
        """
        Returns all rows as written to the project table: the rows of the table, with Use = Yes, followed by the
        hidden rows
        """
        return [dict(Use='Yes', **_r) for _r in self.shown_rows()] + self.hidden

    def frame(self) -> pd.DataFrame:
        """
        Returns the rows of the table as a DataFrame with Use = Yes, in the form read_sheet_table() returns it
        """
        _rows = [{_h: (np.nan if _v is None else _v) for _h, _v in dict(Use='Yes', **_r).items()}
                 for _r in self.shown_rows()]
        return pd.DataFrame(_rows, columns=['Use'] + list(self.headers.values()))

    def combos(self) -> list[tuple]:
        """
        Returns the (well, interval) of each row of the table
        """
        return list(zip(self.cds.data[self.field('Well name')], self.cds.data[self.field('Interval name')]))

    def changed(self) -> bool:
        return self.shown_rows() != self.snapshot

    def saved(self):
        self.snapshot = self.shown_rows()

    def set_style(self, bad: list[bool] | None = None, bad_interval: list[bool] | None = None):
        """
        Sets the background color of the rows, which alternates between consecutive well and interval combos,
        and the red markers of the Well name and Interval name cells.
        Only changed values are written, so it can be called from an on_change callback of the cds
        """
        _n = len(self)
        _bg, _color, _last = [], 0, None
        for _combo in self.combos():
            _key = combo_key(*_combo)
            if _last is not None and _key != _last:
                _color = 1 - _color
            _bg.append(ROW_COLORS[_color])
            _last = _key
        _new = {
            'bg': _bg,
            'bad': ['1' if _b else '' for _b in (bad or [False] * _n)],
            'bad_interval': ['1' if _b else '' for _b in (bad_interval or [False] * _n)],
        }
        _patch = {}
        for _f, _values in _new.items():
            _changes = [(_i, _v) for _i, _v in enumerate(_values) if self.cds.data[_f][_i] != _v]
            if _changes:
                _patch[_f] = _changes
        if _patch:
            self.cds.patch(_patch)

    def add_row(self):
        """
        Adds a copy of the selected row (or of the last row) below it
        """
        _data = {_f: list(_v) for _f, _v in self.cds.data.items()}
        _n = len(self)
        _selected = sorted(self.cds.selected.indices)
        _i = _selected[-1] if _selected else _n - 1
        for _f in _data:
            _data[_f].insert(_i + 1, _data[_f][_i] if _n > 0 else '')
        self.cds.data = _data
        self.cds.selected.indices = [_i + 1]

    def delete_rows(self):
        """
        Deletes the selected rows
        """
        _selected = set(self.cds.selected.indices)
        if not _selected:
            return
        self.cds.data = {_f: [_v for _i, _v in enumerate(_values) if _i not in _selected]
                         for _f, _values in self.cds.data.items()}
        self.cds.selected.indices = []

    def table(self, width: int, height: int, options: dict) -> DataTable:
        """
        :param options:
            dict
            {header: list of options} of the columns that are edited with a drop down
        """
        columns = []
        for _field, _header in self.headers.items():
            editor = SelectEditor(options=options[_header]) if _header in options else StringEditor()
            self.editors[_header] = editor
            if _header == 'Well name':
                _bad = 'bad'
            elif _header == 'Interval name':
                _bad = 'bad || bad_interval'
            else:
                _bad = 'false'
            formatter = HTMLTemplateFormatter(template=CELL_TEMPLATE.replace('BAD', _bad))
            columns.append(TableColumn(field=_field, title=_header, editor=editor, formatter=formatter,
                                       width=max(80, 7 * len(_header))))
        return DataTable(source=self.cds, columns=columns, editable=True, width=width, height=height,
                         index_position=None, sortable=False, selectable=True)


def combo_key(well, interval) -> tuple:
    """
    Returns the well and interval in the form they are compared with, ignoring case
    """
    return str(well or '').strip().lower(), str(interval or '').strip().lower()


class FluidSubstitutionDialog:
    def __init__(self,
                 project_table: str,
                 wells: dict,
                 log_table: LogTable,
                 working_intervals: Intervals,
                 cutoffs: list[Cutoffs] | None = None,
                 pvt_table: dict | None = None,
                 results_folder: str | None = None,
                 result_file_postfix: str = 'FS',
                 width: int | None = None,
                 plot_height: int | None = None):
        """
        Interactive fluid substitution, see run_fluid_substitution() for a description of the input

        :param project_table:
            str
            Full path name of the project table, which holds the Fluids, Fluid mixtures, Minerals and Mineral mixtures
        :param wells:
            dict
            {WELL NAME: Well}, with the well names in upper case
        :param log_table:
            LogTable
            The logs of 'P velocity', 'S velocity', 'Density' and 'Porosity' that are used
        :param working_intervals:
            Intervals
            The intervals of the Interval name column
        :param cutoffs:
            list of Cutoffs
            The lithologies (e.g. sand) the fluid substitution can be limited to, with log names
            (see Cutoffs.use_log_table()). They are selected by their name in the Cutoffs column of the fluid
            mixtures. Without a Cutoffs, the whole interval is fluid substituted
        :param pvt_table:
            dict
            See run_fluid_substitution()
        :param results_folder:
            str
            The default folder of the exported las files
        :param result_file_postfix:
            str
            The default postfix of the exported las files, <WELL NAME>_<postfix>.las
        :param width:
            int
            Width of the tables in the dialog
        :param plot_height:
            int
            Height of the well plots
        """
        if not os.path.isfile(project_table):
            raise FileNotFoundError('The project table {} does not exist'.format(project_table))
        self.project_table = project_table
        self.wells = wells
        self.log_table = log_table.single_log(FS_LOG_TYPES + ['Porosity'])
        self.cutoffs = {_c.name: _c for _c in (cutoffs or [])}
        if None in self.cutoffs:
            raise ValueError('The cutoffs must have a name, which is selected in the Cutoffs column')
        self.working_intervals = working_intervals
        self.pvt_table = pvt_table
        self.results_folder = results_folder if results_folder is not None else os.path.dirname(project_table)
        self.result_file_postfix = result_file_postfix
        self.width = 900 if width is None else width
        self.plot_height = 800 if plot_height is None else plot_height
        self.backup_file = None
        self.dialog = None
        self.results: dict[str, list[str]] = {}
        # The tags used for each well in the last run, {WELL NAME: [tags]}
        self.tags: dict[str, list] = {}

        self.fluids = SpecSheet('Fluids', read_sheet_table(project_table, 'Fluids', FLUIDS_REQUIRED),
                                FLUID_METHODS)
        self.minerals = SpecSheet('Minerals', read_sheet_table(project_table, 'Minerals', MINERALS_REQUIRED),
                                  MINERAL_METHODS)
        self.fluid_mixtures = MixtureSheet(
            'Fluid mixtures', read_sheet_table(project_table, 'Fluid mixtures', FLUID_MIXTURES_REQUIRED),
            extra_headers={'Cutoffs': 'Volume fraction'}, well_names=list(wells))
        # The mineral mixtures follow the fluid mixtures, only those of the wells and intervals of the fluid mixtures
        # are shown
        fluid_combos = {combo_key(*_c) for _c in self.fluid_mixtures.combos()}
        self.mineral_mixtures = MixtureSheet(
            'Mineral mixtures', read_sheet_table(project_table, 'Mineral mixtures', MINERAL_MIXTURES_REQUIRED),
            well_names=list(wells),
            keep=lambda _r: combo_key(_r['Well name'], _r['Interval name']) in fluid_combos)
        self.fluid_mixtures.cds.on_change('data', self._on_mixtures_change)
        self.mineral_mixtures.cds.on_change('data', self._on_mixtures_change)
        self.update_styles()

        self._message = Div(text='')
        self.folder_input = TextInput(title='Export folder', value=self.results_folder, width=400)
        self.postfix_input = TextInput(title='Postfix', value=self.result_file_postfix or '', width=100)
        self.plots = column(Div(text='Run the fluid substitution to see the results here'))

    def _show_message(self, text: str, error: bool = False):
        print_info(text, 'error' if error else 'info', logger)
        self._message.text = '<div style="color:{}">{}</div>'.format('red' if error else 'black', text)

    def _on_mixtures_change(self, attr, old, new):
        self.update_styles()

    def missing_minerals(self) -> list[tuple]:
        """
        Returns the (well, interval) of the fluid mixtures that have no mineral mixture
        """
        minerals = {combo_key(*_c) for _c in self.mineral_mixtures.combos()}
        _out = []
        for _combo in self.fluid_mixtures.combos():
            if combo_key(*_combo) not in minerals and _combo not in _out:
                _out.append(_combo)
        return _out

    def mineral_options(self) -> dict:
        """
        Returns the options of the Well name and Interval name drop downs of the mineral mixtures, which are the
        wells and intervals of the fluid mixtures
        """
        combos = self.fluid_mixtures.combos()
        return {
            'Well name': sorted({_w for _w, _ in combos if _w}),
            'Interval name': sorted({_i for _, _i in combos if _i}),
        }

    def update_styles(self):
        """
        Updates the row colors of the mixture tables, marks the fluid mixtures without a mineral mixture, and the
        intervals that are not in the well, in red, and updates the drop downs of the mineral mixtures
        """
        minerals = {combo_key(*_c) for _c in self.mineral_mixtures.combos()}
        combos = self.fluid_mixtures.combos()
        self.fluid_mixtures.set_style(
            bad=[combo_key(*_c) not in minerals for _c in combos],
            bad_interval=[not self.interval_exists(*_c) for _c in combos])
        self.mineral_mixtures.set_style(
            bad_interval=[not self.interval_exists(*_c) for _c in self.mineral_mixtures.combos()])
        for _header, _options in self.mineral_options().items():
            if _header in self.mineral_mixtures.editors and                     list(self.mineral_mixtures.editors[_header].options) != _options:
                self.mineral_mixtures.editors[_header].options = _options

    def interval_exists(self, well: str, interval: str) -> bool:
        if not well or not interval:
            return False
        return len(self.working_intervals.get_intervals(interval, well)) > 0

    def cases(self) -> tuple[list, list]:
        """
        Returns the fluid and mineral substitution cases of the (edited) tables
        """
        fluids = fluid_specs_from_frame(self.fluids.frame())
        minerals = mineral_specs_from_frame(self.minerals.frame())
        fluid_cases = substitution_cases_from_frame(self.fluid_mixtures.frame(), fluids, from_fluid_mixture=True)
        mineral_cases = substitution_cases_from_frame(self.mineral_mixtures.frame(), minerals,
                                                      from_fluid_mixture=False)
        return fluid_cases, mineral_cases

    def run(self) -> dict[str, list[str]] | None:
        """
        Runs the fluid substitution with the values of the tables, and updates the plots.
        A new run replaces the fluid substituted logs of the last run

        :return:
            {WELL NAME: [names of the fluid substituted logs]}, or None if it failed
        """
        missing = self.missing_minerals()
        if missing:
            self._show_message('There is no mineral mixture for {}'.format(
                ', '.join('{} {}'.format(*_c) for _c in missing)), error=True)
            return None
        try:
            fluid_cases, mineral_cases = self.cases()
            results = run_fluid_substitution(
                self.wells, self.project_table, self.log_table, None, self.working_intervals,
                pvt_table=self.pvt_table, fluid_cases=fluid_cases, mineral_cases=mineral_cases, overwrite=True,
                cutoffs=self.cutoffs)
        except Exception as e:
            logger.exception('The fluid substitution failed')
            self._show_message('The fluid substitution failed: {}'.format(e), error=True)
            return None
        self.results = results
        self.tags = {}
        for _case in fluid_cases:
            _tags = self.tags.setdefault(_case.well.upper(), [])
            if _case.tag not in _tags:
                _tags.append(_case.tag)
        self.update_plots()
        if len(results) == 0:
            self._show_message('There are no fluid mixtures', error=True)
        else:
            self._show_message('Fluid substituted {}'.format(', '.join(
                '{} ({})'.format(_w, ', '.join(_l)) for _w, _l in results.items())))
        return results

    def column_content(self, well_name: str) -> list[list[str]]:
        """
        Returns the log names plotted in each column: the input log followed by its fluid substituted logs
        """
        return [[self.log_table[_t]] + ['{}_{}'.format(self.log_table[_t], fs_suffix(_tag))
                                        for _tag in self.tags.get(well_name, [])]
                for _t in FS_LOG_TYPES]

    def well_plot(self, well_name: str):
        """
        Returns the plot of Vp, Vs and Density, before and after the fluid substitution, of the well.
        The first column shows the working intervals. Below the plot are a settings table, where the color, width
        and style of the lines can be changed, and a table of the working intervals
        """
        from blixt_geo_py.plotting.log_plotter import WellPlotter, add_strat_table
        content = self.column_content(well_name)
        # An empty first column holds the working intervals, as in Well.plot()
        plotter = WellPlotter(self.wells[well_name], [[]] + content, width=self.width, height=self.plot_height,
                              rel_widths=[0.3] + [1.] * len(content))
        for _column in plotter.columns[1:]:
            # Plot the logs before and after on the same scale
            _column.shared_x_scale = True
            for _j, _line in enumerate(_column.lines[1:]):
                _style = deepcopy(_line.style)
                _style.name = _line.x
                _style.line_color = FS_COLORS[_j % len(FS_COLORS)]
                _line.style = _style
                # The renderers are named by the line, and the settings table finds the lines by their name
                _line.name = _line.x
        grid = plotter.draw(title=well_name)
        settings = plotter.add_settings(grid, width=self.width // 2)
        strat_table = add_strat_table(grid, self.working_intervals.get_intervals_dict(well_name),
                                      width=self.width // 2, column_index=0)
        return column(grid, row(settings, strat_table))

    def update_plots(self):
        """
        Shows the plots of the last run, one tab per well
        """
        if len(self.results) == 0:
            self.plots.children = [Div(text='No wells were fluid substituted')]
            return
        tabs = [TabPanel(child=self.well_plot(_w), title=_w) for _w in self.results]
        self.plots.children = [Tabs(tabs=tabs)]

    def export(self, folder: str | None = None, postfix: str | None = None) -> list[str]:
        """
        Writes the fluid substituted wells of the last run to <folder>/<WELL NAME>_<postfix>.las, and overwrites
        existing files.

        :return:
            The names of the las files
        """
        folder = self.folder_input.value if folder is None else folder
        postfix = self.postfix_input.value if postfix is None else postfix
        if len(self.results) == 0:
            self._show_message('Run the fluid substitution before exporting', error=True)
            return []
        try:
            os.makedirs(folder, exist_ok=True)
            files = [write_fs_las(self.wells[_w], folder, postfix, overwrite=True) for _w in self.results]
        except Exception as e:
            logger.exception('The export failed')
            self._show_message('The export failed: {}'.format(e), error=True)
            return []
        self._show_message('Exported {}'.format(', '.join(files)))
        return files

    def changes(self) -> dict:
        """
        Returns the edits that are not saved:
            {'Fluids': [(name, header, value), ...], 'Minerals': [...],
             'Fluid mixtures': bool, 'Mineral mixtures': bool}
        """
        return {
            self.fluids.sheet: self.fluids.changes(),
            self.minerals.sheet: self.minerals.changes(),
            self.fluid_mixtures.sheet: self.fluid_mixtures.changed(),
            self.mineral_mixtures.sheet: self.mineral_mixtures.changed(),
        }

    def save(self, file_name: str | None = None) -> dict:
        """
        Writes the edits to the project table. In the Fluids and Minerals sheets only the edited cells are written.
        The rows of a mixture sheet are written again when the mixture table is edited.
        The first time it saves, it makes a backup copy of the project table, <name>.bak.xlsx

        :param file_name:
            str
            Full path name of the project table. Default is the project table the values were read from
        :return:
            The changes that were saved, see changes()
        """
        from openpyxl import load_workbook
        from blixt_geo_py.io.io import check_if_excelfile_writable

        if file_name is None:
            file_name = self.project_table
        changes = self.changes()
        if not any(changes.values()):
            self._show_message('No changes to save')
            return {}

        if self.backup_file is None:
            self.backup_file = backup(file_name)
        if not check_if_excelfile_writable(file_name):
            self._show_message('Could not write to {}. Is it open in Excel?'.format(os.path.basename(file_name)),
                               error=True)
            return {}

        wb = load_workbook(file_name)
        n_cells, sheets = 0, []
        for _sheet, _required in ((self.fluids, FLUIDS_REQUIRED), (self.minerals, MINERALS_REQUIRED)):
            if changes[_sheet.sheet]:
                _header_row = find_header_row(wb[_sheet.sheet], _required)
                n_cells += len(write_cells(wb, _sheet.sheet, _header_row, 'Name', changes[_sheet.sheet]))
        for _sheet, _required in ((self.fluid_mixtures, FLUID_MIXTURES_REQUIRED),
                                  (self.mineral_mixtures, MINERAL_MIXTURES_REQUIRED)):
            if changes[_sheet.sheet]:
                write_rows(wb, _sheet.sheet, find_header_row(wb[_sheet.sheet], _required), _sheet.rows(),
                           add_missing_headers=True)
                sheets.append(_sheet.sheet)
        wb.save(file_name)

        for _sheet in (self.fluids, self.minerals, self.fluid_mixtures, self.mineral_mixtures):
            _sheet.saved()
        self._show_message('Saved {} cells{} to {}'.format(
            n_cells, '' if not sheets else ', and the rows of {},'.format(' and '.join(sheets)),
            os.path.basename(file_name)))
        return changes

    def draw(self) -> tuple:
        """
        :return:
            The button that opens the dialog, and the dialog. The dialog must be added to a layout to be available,
            e.g. layout.elements = [dialog], or use widget() which does this
        """
        def title(text):
            return Div(text='<div style="font-size:12px; font-weight:600">{}</div>'.format(text))

        fluid_mix_options = {
            'Well name': list(self.wells),
            'Interval name': sorted(self.working_intervals.interval_names()),
            'Substitution order': ['Initial', 'Final'],
            'Fluid name': self.fluids.names,
            'Fluid type': FLUID_TYPES,
            'Cutoffs': [''] + list(self.cutoffs),
        }
        mineral_mix_options = dict(self.mineral_options(), **{'Mineral name': self.minerals.names})

        def mixture_controls(sheet: MixtureSheet):
            add = Button(label='Add row', width=90)
            add.on_click(sheet.add_row)
            delete = Button(label='Delete rows', width=90)
            delete.on_click(sheet.delete_rows)
            return row(add, delete)

        run = Button(label='Run', button_type='primary', width=90)
        run.on_click(lambda: self.run())
        save = Button(label='Save to project table', button_type='success')
        save.on_click(lambda: self.save())
        export = Button(label='Export las files', button_type='success')
        export.on_click(lambda: self.export())
        close = Button(label='Close', width=90)

        self.dialog = Dialog(
            title='Fluid substitution',
            content=column(
                Div(text='Run uses the values in the tables. Save writes them to {}. '
                         'Only the mixtures with Use = Yes are shown, the others are kept as they are. '
                         'Red wells and intervals have no mineral mixture, or the interval is not in the '
                         'well'.format(os.path.basename(self.project_table)), width=self.width),
                title('Fluids'), self.fluids.select, self.fluids.table(self.width),
                title('Fluid mixtures'),
                self.fluid_mixtures.table(self.width, 250, fluid_mix_options), mixture_controls(self.fluid_mixtures),
                title('Minerals'), self.minerals.select, self.minerals.table(self.width),
                title('Mineral mixtures'),
                self.mineral_mixtures.table(self.width, 150, mineral_mix_options),
                mixture_controls(self.mineral_mixtures),
                row(run, save, close),
                row(self.folder_input, self.postfix_input, column(Div(text=''), export)),
                self._message),
            visible=False,
            close_action='hide')
        close.js_on_click(CustomJS(args=dict(dialog=self.dialog), code='dialog.visible = false;'))

        button = Button(label='Fluid substitution', button_type='success')
        button.js_on_click(CustomJS(args=dict(dialog=self.dialog), code='dialog.visible = true;'))
        return button, self.dialog

    def widget(self):
        """
        Returns a column with the button that opens the dialog, and the plots of the fluid substituted wells below it.
        The dialog is attached to the column
        """
        button, dialog = self.draw()
        layout = column(row(button), self.plots)
        layout.elements = [dialog]
        return layout
