"""
Collection of objects and methods used throughout blixt_geo_py

"""
import logging
import os
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pint
from bokeh.models import (DataTable, PanTool, BoxZoomTool, WheelZoomTool, ResetTool, SaveTool, CrosshairTool,
                          HoverTool, TextInput)
from bokeh.models import (Slider, ColorPicker, Range1d, LinearAxis, LogAxis, Span, Legend, ColumnDataSource, Text,
                          CustomJS, CustomJSTransform, LinearColorMapper, CheckboxEditor, Select)
from bokeh.plotting import column, row
from bokeh.plotting import figure, show

from .. import Q_


from blixt_geo_py.utils.version import info
from blixt_geo_py.utils.utils import fix_well_name, isnan, print_info
from blixt_geo_py.utils.masks import create_mask as _create_mask
from blixt_geo_py.utils.masks import combine_masks as _combine_masks

logger = logging.getLogger(__name__)


class LogTable(dict):
    """
    Creates the mapping between a log type (e.g. 'P velocity') and a specific log (e.g. 'vp_oil')

    The log names are always stored in lowercase letters.
    A LogTable is a "multi log" LogTable (multi_log is True) as soon as one log type has a list of log names. Then all
    log types have a list of log names, also those with only one log, so that all values are of the same type.
    """
    # Class level defaults, so that they exist before __init__() has run, e.g. while unpickling
    multi_log = False
    name = None
    _selected_logs = None

    def __init__(self,
                 log_table: dict | None = None,
                 name: str | None = None
    ):
        """
                log_table = {
                   'P velocity': 'vp',
                   'S velocity': 'vs',
                   'Density': 'rhob',
                   'Porosity': 'phie',
                   'Volume': 'vcl'}
        we also support the "multi log" log table, if you want to access specific, but multiple, logs for
        a log type.
                log_table = {
                   'P velocity': ['vp_virg', 'vp_brine', 'vp_oil', 'vp_gas'],
                   'S velocity': ['vs_virg', 'vs_brine', 'vs_oil', 'vs_gas'],
                   'Density': ['rhob_virg', 'rhob_brine', 'rhob_oil', 'rhob_gas']}
        Single log names and lists can be mixed, which gives a multi log LogTable, e.g.
                LogTable({'Density': 'rhob', 'Resistivity': ['rdep', 'rmed']})
            gives
                {'Density': ['rhob'], 'Resistivity': ['rdep', 'rmed']}

        :param name:
        :param log_table:
            dict
            Is not modified
        """
        super().__init__()
        self.multi_log = False
        self.name = name
        if log_table is not None:
            self.update(log_table)

    def __setitem__(self, key, value):
        """
        Stores the log name(s) in lowercase letters, and keeps all the values of the same type:
        - Adding a list of log names to a normal LogTable turns it into a multi log LogTable, where the existing log
          names are turned into lists
        - Adding a single log name to a multi log LogTable stores it as a list with one log name
        """
        if isinstance(value, (list, tuple)):
            value = [self._log_name(_x) for _x in value]
            if not self.multi_log:
                self.multi_log = True
                for _key, _value in list(self.items()):
                    super().__setitem__(_key, [_value])
        else:
            value = self._log_name(value)
            if self.multi_log:
                value = [value]
        super().__setitem__(key, value)

    @staticmethod
    def _log_name(log_name) -> str:
        if not isinstance(log_name, str):
            raise TypeError('Log names in a LogTable must be strings, not {}'.format(type(log_name)))
        return log_name.lower()

    def update(self, *args, **kwargs):
        # dict.update() does not use __setitem__, so do it item by item
        for _key, _value in dict(*args, **kwargs).items():
            self[_key] = _value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def copy(self) -> 'LogTable':
        return LogTable(self, name=self.name)

    @property
    def invert(self) -> dict:
        if self.multi_log:
            out = {}
            for k, v in self.items():
                for _v in v:
                    out[_v] = k
            return out
            # return {v[0]: k for k, v in self.items()}
        return {v: k for k, v in self.items()}

    def from_invert(self, inv_dict):
        """
        Adds the log names of an inverted log table, log name: log type, which gives a multi log LogTable
        """
        tmp = {}
        for v in inv_dict.values():
            tmp[v] = []
        for k, v in inv_dict.items():
            tmp[v].append(k)
        for k in list(tmp.keys()):
            self.__setitem__(k, tmp[k])


    @property
    def dict(self) -> dict:
        return {k: v for k, v in self.items()}

    @property
    def log_names(self)-> list:
        """
        Returns list of all log names
        :return:
        """
        log_names = []
        for key in list(self.keys()):
            if self.multi_log:
                log_names += self[key]
            else:
                log_names.append(self[key])
        return log_names

    @property
    def log_types(self) -> list:
        """
        Returns a list of the associated log type for each log
        :return:
        """
        log_types = []
        for key in list(self.keys()):
            if self.multi_log:
                log_types += [key] * len(self[key])
            else:
                log_types.append(key)
        return log_types

    # def un_translate(self, rename_logs: dict):
    #     """
    #     The LogTable often contains translated log name(s), which is necessary as the same LogTable should be
    #     able to be used across multiple las files, which all use different names for the 'same' log.
    #     E.G. PHIE is called CPI_PHIE in one las file, and XXX_PHIE in another

    #     This method returns a new LogTable which uses the 'un-translated' log names, and leaves the original LogTable
    #     untouched

    #     :param rename_logs:
    #         dict
    #         E.G.
    #             {'phie': 'CPI_PHIE'}
    #             where the key is the wanted well log name, and the value is the well log names
    #             to translate from
    #             OR
    #             {'phie': ['CPI_PHIE', 'PHIE_TEST']}
    #             NOTE
    #             Because the value list (e.g. ['CPI_PHI', 'PHIE_TEST'] can contain several log names (BUT rarely do so),
    #             and we can't know which one to use, we take the first item. But raise a warning
    #     :return
    #         LogTable with the 'un-translated' log names
    #     """
    #     un_translated_log_table = deepcopy(self)
    #     if rename_logs is not None:
    #         for _log_name, _log_type in zip(self.log_names, self.log_types):
    #             if _log_name.lower() in [_l.lower() for _l in list(rename_logs.keys())]:
    #                 if isinstance(rename_logs[_log_name.lower()], list) and len(rename_logs[_log_name.lower()]) > 1:
    #                     warn_txt = 'We bluntly assume you want to un-translate using the first name in the list:'
    #                     warn_txt += ' {}, and not the second: {} (and so on)'.format(
    #                         rename_logs[_log_name][0], rename_logs[_log_name][1])
    #                     print_info(warn_txt, 'warning', logger)

    #                 # Do the un-translation. Different for multi log LogTables
    #                 if self.multi_log:
    #                     _log_list = [_l.lower() for _l in un_translated_log_table[_log_type]]
    #                     _i = _log_list.index(_log_name.lower())
    #                     _log_list.pop(_i)
    #                     if isinstance(rename_logs[_log_name.lower()], list):
    #                         _log_list.insert(_i, rename_logs[_log_name.lower()][0].lower())
    #                     else:
    #                         _log_list.insert(_i, rename_logs[_log_name.lower()].lower())
    #                     un_translated_log_table[_log_type] = _log_list
    #                 else:
    #                     un_translated_log_table[_log_type] = rename_logs[_log_name][0].lower()
    #     return un_translated_log_table

    def keep(self, logs_to_keep):
        """
        Because LogTables are used to select which logs that are to be read from a las file, but that they also
        are meant as a selection for multiple wells and las files, we need a way to only keep the log names that
        are present in one las file

        :param logs_to_keep:
            list
            List of log names that should be kept
            e.g. ['vsh', 'phie']

        :return:
            LogTable

        """
        _dict = {}
        if self.multi_log:
            for _key in list(self.keys()):
                keep = False
                _these_params = []
                for _param in logs_to_keep:
                    if _param in self[_key]:
                        keep = True
                        _these_params.append(_param)
                if keep:
                    _dict[_key] = _these_params
        else:
            for _key in list(self.keys()):
                if self[_key] in logs_to_keep:
                    _dict[_key] = self[_key]
        return LogTable(_dict, name=self.name)

    def select_log(self, log_type: str) -> str:
        """
        Returns the one log name to use for the given log type, for code that can only use one log per log type.

        When a multi log LogTable has several logs for the log type, the user is shown the list of logs and asked for
        the index of the log to use. This LogTable remembers the answer, so the question is not repeated when it is
        used for several wells or intervals. copy() gives a LogTable that asks again.

        :param log_type:
            str
            e.g. 'P velocity'
        :return:
            str
            The log name
        """
        if not self.multi_log:
            return self[log_type]
        log_names = self[log_type]
        if len(log_names) == 0:
            raise ValueError('There are no logs for log type {} in the LogTable'.format(log_type))
        if len(log_names) == 1:
            return log_names[0]
        if self._selected_logs is None:
            self._selected_logs = {}
        if self._selected_logs.get(log_type) not in log_names:
            self._selected_logs[log_type] = self._ask_for_log(log_type, log_names)
        return self._selected_logs[log_type]

    def _ask_for_log(self, log_type: str, log_names: list) -> str:
        _table = '' if self.name is None else ' in LogTable {}'.format(self.name)
        print('Only one log can be used here, but log type {}{} has several:'.format(log_type, _table))
        for _i, _log_name in enumerate(log_names):
            print('  {}: {}'.format(_i, _log_name))
        while True:
            try:
                answer = input('Index of the {} log to use [0-{}]: '.format(log_type, len(log_names) - 1))
            except EOFError:
                err_txt = 'Can not ask which {} log to use, as there is no user input. Use a LogTable with one of ' \
                          'these logs: {}'.format(log_type, ', '.join(log_names))
                print_info(err_txt, 'error', logger, raiser='IOError')
            try:
                index = int(answer)
            except ValueError:
                index = -1
            if 0 <= index < len(log_names):
                return log_names[index]
            print('{} is not an index between 0 and {}'.format(answer, len(log_names) - 1))

    def single_log(self, log_types: list | None = None) -> 'LogTable':
        """
        Returns a LogTable with one log per log type, for code that does not support multi log LogTables.
        See select_log() for how the logs are selected. A LogTable that isn't multi log is returned as it is.

        :param log_types:
            list
            The log types that are needed. The other log types are left out, so that the user isn't asked about logs
            that aren't used. Those not in this LogTable are ignored, so that the caller can report them.
            If None, all the log types are used
        :return:
            LogTable
        """
        if not self.multi_log:
            return self
        if log_types is None:
            log_types = list(self.keys())
        return LogTable({_type: self.select_log(_type) for _type in log_types if _type in self}, name=self.name)


class CutoffRule:
    """
    Class for rules for cutoffs
    NOTE, a parameter (param) is masked OUT if its value is NOT within the given rules and limits
    This behaviour is guaranteed through the function create_mask in blixt_geo_py.utils.masks.py
    EG:
    > t = np.arange(10)
    > mask = create_mask(t,'>=',8)
    > print(t[mask])
    >      array([8, 9])
    """
    def __init__(self,
                 param: str | None = None,
                 operator: str | None = None,
                 limit: pint.Quantity | list | str | None = None,
                 name: str | None = None,
                 from_string: str | None = None):
        """

        :param param:
            name of the parameter (e.g. 'Vsh') OR log type  (e.g. 'Volume')
        :param operator:
            string or None
            representing the masking operation
            '<':  masked_less
            '<=': masked_less_equal
            '>':  masked_greater
            '>=': masked_greater_equal
            '><': masked_inside
                The limit is [low, high], or several ranges [low1, high1, low2, high2, ...] where the data is kept
                inside any of them. E.G. Intervals.get_cutoff_rule() for an interval that occurs twice in a well
            '==': masked_equal
            '!=': masked_not_equal

            When the operator is None, and limit is a str, the CutoffRule refers to a specific Interval

        :param limit:
            pint.Quantity | list | str
            If limit is a string, the CutoffRule becomes an interval cutoff, where the string is the name of
            the interval we limit the data to.
        :param name:
            Name of the rule
            Useful for classifying data according to a set of rules sharing the same name
        :param from_string:
            str
            Interpret a string, following the same rules as the built-in __str__ method
            E.G.: "P velocity><[10, 1000][m/s]"
            Is over-ruled by param, operator and limit

        """
        raise_unit_error = False
        self.interval_cutoff = False

        # instantiate 'param'
        self.param = param

        # over-rule from_string whenever param is set
        if param is not None:
            from_string = None

        self.__name__ = name
        self.name = name

        # Only check the operator and the limits if param is given
        if param is not None:
            # instantiate 'operator'
            if operator is None and not isinstance(limit, str):
                error_txt = 'If no operator is provided, the limit must be the name of an interval, not {}'.format(limit)
                print_info(error_txt, 'error', logger=logger, raiser='IOError')
            if isinstance(operator, str):
                if operator not in [ '<', '<=', '>', '>=', '><', '==', '!=']:
                    error_txt = 'Could not match "{}" with any valid operator'.format(operator)
                    print_info(error_txt, 'error', logger=logger, raiser='IOError')


            # instantiate 'limit'
            if isinstance(limit, list):
                for _item in limit:
                    if not isinstance(_item, pint.Quantity):
                        raise_unit_error = True
                if operator == '><' and (len(limit) < 2 or len(limit) % 2 != 0):
                    error_txt = ("The '><' operator needs pairs of limits, [low, high] or [low1, high1, low2, high2, "
                                 "...], not {} limits".format(len(limit)))
                    print_info(error_txt, 'error', logger=logger, raiser='IOError')
            elif isinstance(limit, str):
                self.interval_cutoff = True
            elif not isinstance(limit, pint.Quantity):
                raise_unit_error = True
            if raise_unit_error:
                error_txt = 'Limits must be provided as a pint.Quantity (has units)'
                print_info(error_txt, 'error', logger=logger, raiser='IOError')
        else:
            operator = None
            limit = None

        self.operator = operator
        self.limit = limit

        if isinstance(from_string, str):
            # Remember structure: "P velocity><[10, 1000][m/s]" OR "Porosity<0.35[]"
            o = None  # operator
            p = None  # parameter
            l = None  # limit(s)
            u = None  # units
            for operator in [ '<=', '>=', '><', '==', '!=', '>', '<', ':']:
                # Try to split the string using one of the approved operators
                _split = from_string.split(operator)  # returns a list
                if len(_split) == 2:
                    p = _split[0]
                    o = operator
                    rest = _split[1]
                    _split2 = rest.split('][')  # If successful, the limits are a list (with units)
                    if len(_split2) == 2:
                        l = _split2[0].lstrip('[').split(',')
                        u = _split2[1].rstrip(']')
                    else:  # Limits are a value, then with a unit within square brackets
                        _split3 = rest.split('[')
                        l = _split3[0]
                        u = _split3[1].rstrip(']')

                    break
            self.param = p.strip()
            if o == ':':  # case of intervals as limit
                self.operator = None
            else:
                self.operator = o
            if isinstance(l, list):
                _l = [Q_(float(_x), u) for _x in l]
            else:
                try:
                    _l = Q_(float(l), u)
                except ValueError:
                    _l = l
            self.limit = _l
            # print(p, o, _l, u)


    def __str__(self):
        _param = '' if self.param is None else self.param
        _operator = '' if self.operator is None else self.operator
        _units = ''
        if isinstance(self.limit, list):
            _limits = '[{}]'.format(', '.join([str(m.magnitude) for m in self.limit]))
            _units = str(self.limit[0].units)
        elif isinstance(self.limit, pint.Quantity):
            _limits = str(self.limit.magnitude)
            _units = str(self.limit.units)
        elif isinstance(self.limit, str):  # The case when we use Intervals to define a CutoffRule
            _limits = ':{}'.format(self.limit)
        else:
            _limits = self.limit
        return '{}{}{}[{}]'.format( _param, _operator, _limits, _units)

    def create_mask(self, data: dict[str, np.ndarray], verbose: bool = False):
        """
        Calculates the boolean mask for the input data by naively assuming it has the same units as the given limits

        :param data:
            dict
            Dictionary in which the key must match the name of the parameter (self.param)

        :return:
            Boolean mask
        """
        if self.operator is None or self.limit is None:
            print_info('No operator and/or limit defined for this CutoffRule: {}'.format(self.name), 'warning', logger)
            return np.array(np.ones(len(data)), dtype=bool)
        if self.param.lower() not in list(data.keys()):
            print_info('The cutoff parameter: {} does not match any of the data keys {}'.format(
                self.param, ', '.join(list(data.keys()))), 'warning', logger)
            return np.array(np.ones(len(data)), dtype=bool)
        _mask = _create_mask(data[self.param.lower()], self.operator, self.limit)
        if verbose:
            fig, ax = plt.subplots()
            # ax.plot(data[self.param.lower()][_mask])
            ax.plot(data[self.param.lower()])
            ax.set_xlabel('Index')
            ax.set_ylabel(self.param)

        return _mask

def _flatten_rule_groups(rules) -> list:
    """
    Turns the different ways of giving cutoff rules into groups of rules: [(group name or None, [CutoffRule, ...]), ...]
      - a Cutoffs object: one group, named after the Cutoffs
      - a list of Cutoffs objects: one group each
      - a list of CutoffRule: rules sharing a name form one group, and each rule without a name is a group of its own
      - None: no groups
    """
    if rules is None:
        return []
    if isinstance(rules, Cutoffs):
        return [(rules.name, list(rules.cutoffs))]
    if isinstance(rules, CutoffRule):
        rules = [rules]
    rules = list(rules)
    if all(isinstance(_r, Cutoffs) for _r in rules):
        return [(_c.name, list(_c.cutoffs)) for _c in rules]
    groups = []
    named = {}
    for _rule in rules:
        if not isinstance(_rule, CutoffRule):
            raise TypeError('Cutoff rules must be given as CutoffRule or Cutoffs, not {}'.format(type(_rule).__name__))
        if _rule.name:
            if _rule.name not in named:
                named[_rule.name] = (_rule.name, [])
                groups.append(named[_rule.name])
            named[_rule.name][1].append(_rule)
        else:
            groups.append((None, [_rule]))
    return groups


def _flatten_rules(rules) -> list:
    """
    The cutoff rules of a Cutoffs object, a list of Cutoffs objects or a list of CutoffRule, in the order given.
    (Unlike _flatten_rule_groups(), rules sharing a name are not moved together)
    """
    if rules is None:
        return []
    if isinstance(rules, Cutoffs):
        return list(rules.cutoffs)
    if isinstance(rules, CutoffRule):
        return [rules]
    _rules = []
    for _r in rules:
        if isinstance(_r, Cutoffs):
            _rules += list(_r.cutoffs)
        elif isinstance(_r, CutoffRule):
            _rules.append(_r)
        else:
            raise TypeError('Cutoff rules must be given as CutoffRule or Cutoffs, not {}'.format(type(_r).__name__))
    return _rules


def _unique_rule_names(rules: list) -> list:
    """
    Unique names for a list of cutoff rules, as the classes of a ClassificationTable refer to the rules by name.
    A rule without a name gets 'Cutoff n', and a repeated name gets ' (2)', ' (3)', ... added
    """
    names = []
    n = 0
    for _rule in rules:
        _name = _rule.name
        if not _name:
            n += 1
            _name = 'Cutoff {}'.format(n)
            while _name in names:
                n += 1
                _name = 'Cutoff {}'.format(n)
        _base, _k = _name, 2
        while _name in names:
            _name = '{} ({})'.format(_base, _k)
            _k += 1
        names.append(_name)
    return names


def _rule_limits_text(rule) -> tuple:
    """The limits of a CutoffRule as a comma separated string, and their units, as shown in the CutoffRulesTable"""
    if isinstance(rule.limit, list):
        return ', '.join([str(_x.magnitude) for _x in rule.limit]), str(format(rule.limit[0].units, '~'))
    if isinstance(rule.limit, pint.Quantity):
        return str(rule.limit.magnitude), str(format(rule.limit.units, '~'))
    # An interval cutoff (the limit is the name of an interval) or no limit
    return '' if rule.limit is None else str(rule.limit), ''


class CutoffRulesTable:
    """
    Table of cutoff rules (CutoffRule's), with the columns Name, Parameter, Units, Operator and Limits.
    Rules can be added and removed in the table. The classes of a ClassificationTable are made from these rules.
    """
    keys = ['name', 'log', 'units', 'operator', 'limits']
    operators = ['<', '<=', '>', '>=', '><', '==', '!=']

    def __init__(self, rules=None, width: int | None = None):
        """
        :param rules:
            A list of CutoffRule, a Cutoffs object, or a list of Cutoffs objects
        :param width:
            int
        """
        if width is None:
            width = 600
        self.width = width
        self.height = 150
        self._rules = _flatten_rules(rules)
        # The (unique) names of the rules in the table, in the same order as self.rules
        self.names = _unique_rule_names(self._rules)
        _dict = {_k: [] for _k in self.keys}
        for _name, _rule in zip(self.names, self._rules):
            _limits, _units = _rule_limits_text(_rule)
            _dict['name'].append(_name)
            _dict['log'].append(_rule.param)
            _dict['units'].append(_units)
            _dict['operator'].append('' if _rule.operator is None else _rule.operator)
            _dict['limits'].append(_limits)
        self._cds = ColumnDataSource(_dict)

    @property
    def rules(self) -> list:
        """The rules the table was made from"""
        return self._rules

    @property
    def cds(self) -> ColumnDataSource:
        """
        ColumnDataSource with the columns 'name', 'log', 'units', 'operator' and 'limits' (comma separated).
        It is the same object each time, so that the table, and the tables and plots listening to it, share it
        """
        return self._cds

    @staticmethod
    def to_rules(cds: ColumnDataSource, verbose: bool = False) -> list:
        """
        Returns the CutoffRule's of the rows of a CutoffRulesTable cds, named after their Name column.
        Rows that can't be turned into a rule (e.g. limits that are not numbers, or interval cutoffs) are skipped,
        with a warning
        """
        rules = []
        for i, _name in enumerate(cds.data['name']):
            _op = cds.data['operator'][i]
            _units = cds.data['units'][i] or ''
            try:
                _limits = [Q_(float(_s), _units) for _s in str(cds.data['limits'][i]).split(',')]
                _limit = _limits if (len(_limits) > 1 or _op == '><') else _limits[0]
                rules.append(CutoffRule(param=cds.data['log'][i], operator=_op, limit=_limit, name=_name))
            except Exception as _e:
                print_info('Cutoff rule {} ({} {} {} {}) is skipped: {}'.format(
                    _name, cds.data['log'][i], _op, cds.data['limits'][i], _units, _e), 'warning', logger)
        return rules

    def rule_masks(self, data, cds: ColumnDataSource | None = None) -> dict:
        """
        Returns the mask of each rule of the table, {rule name: mask}, which is True where the data fulfills the rule.
        Rules on parameters that are not in the data are left out, with a warning.
        NOTE the data has no units, so the data and the limits of the rules must be in the same units

        :param data:
            ColumnDataSource, or dict, with the data, where the keys match the Parameter of the rules
        :param cds:
            The cds of this table. Default is self.cds
        """
        import blixt_geo_py.utils.masks as masks
        if cds is None:
            cds = self.cds
        if isinstance(data, ColumnDataSource):
            data = data.data
        _masks = {}
        for _rule in self.to_rules(cds):
            if _rule.param not in data:
                print_info('Cutoff rule {} is ignored: there is no {} in the data'.format(_rule.name, _rule.param),
                           'warning', logger)
                continue
            _masks[_rule.name] = masks.create_mask(np.asarray(data[_rule.param], dtype=float), _rule.operator,
                                                   _rule.limit)
        return _masks

    def table_columns(self, parameters: list, units: list) -> list:
        from bokeh.models import SelectEditor, StringEditor, TableColumn
        return [
            TableColumn(field='name', title='Name', editor=StringEditor()),
            TableColumn(field='log', title='Parameter', editor=SelectEditor(options=list(parameters))),
            TableColumn(field='units', title='Units', editor=SelectEditor(options=list(units))),
            TableColumn(field='operator', title='Operator', editor=SelectEditor(options=self.operators)),
            TableColumn(field='limits', title='Limits (comma separated)', editor=StringEditor())
        ]

    def draw(self, parameters: list | None = None, units: list | None = None, log_units: dict | None = None):
        """
        Returns the table, with a title and 'Add rule' / 'Delete selected rules' buttons, which work in the browser

        :param parameters:
            list
            Parameters (logs) the rules can use. Default is the parameters of the rules
        :param units:
            list
            Units offered in the Units column. Default is the units of the rules
        :param log_units:
            dict
            Units of each parameter, given to a new rule
        :return:
            bokeh column layout
        """
        from bokeh.models import Button, DataTable, Div
        cds = self.cds
        if parameters is None:
            parameters = sorted(set(cds.data['log']))
        if units is None:
            units = sorted(set(cds.data['units']) | {''})
        title = Div(text="""<div style="font-size:12px; font-weight:600; margin-bottom:0px; text-align:center">
                            Cutoff rules</div>""")
        table = DataTable(source=cds, columns=self.table_columns(parameters, units), editable=True,
                          width=self.width, height=self.height, index_position=-1, index_header='index')
        add_row = Button(label='Add rule', button_type='success')
        add_row.js_on_click(CustomJS(args=dict(rules=cds, parameters=list(parameters), log_units=log_units or {}),
                                     code="""
            const param = parameters.length > 0 ? parameters[0] : '';
            const unit = (log_units instanceof Map ? log_units.get(param) : log_units[param]) ?? '';
            const data = {};
            for (const key of Object.keys(rules.data)) {
                data[key] = Array.from(rules.data[key]);
            }
            // A new, unique name
            let n = data['name'].length + 1;
            while (data['name'].includes('Cutoff ' + n)) {
                n++;
            }
            data['name'].push('Cutoff ' + n);
            data['log'].push(param);
            data['units'].push(unit);
            data['operator'].push('>');
            data['limits'].push('0');
            rules.data = data;
        """))
        delete_rows = Button(label='Delete selected rules', button_type='warning')
        delete_rows.js_on_click(CustomJS(args=dict(rules=cds), code=_DELETE_SELECTED_ROWS_JS.replace('SOURCE', 'rules')))
        return column(title, table, row(add_row, delete_rows))


# Deletes the selected rows of the data source SOURCE (replaced by the name of the argument)
_DELETE_SELECTED_ROWS_JS = """
    const selected = new Set(SOURCE.selected.indices);
    if (selected.size == 0) {
        return;
    }
    const data = {};
    for (const key of Object.keys(SOURCE.data)) {
        data[key] = Array.from(SOURCE.data[key]).filter((v, i) => !selected.has(i));
    }
    SOURCE.selected.indices = [];
    SOURCE.data = data;
"""


class ClassificationTable:
    """
    Table of classes, each made from one or more of the rules of a CutoffRulesTable, with the columns
    'Use as cutoff', Class and Cutoff rules.

    The rules of a class are combined with AND. The classes that are ticked 'Use as cutoff' are combined with OR:
    the data that belongs to any of them is kept. With no class ticked, all data is kept.

    The rules of a class are chosen in a multiple choice menu below the table, for the selected class. The classes
    follow the rules table: a rule that is renamed, or deleted, there is renamed, or removed, in the classes too.
    """
    keys = ['use', 'name', 'rules']

    def __init__(self,
                 rules=None,
                 rules_table: CutoffRulesTable | None = None,
                 classes: list | None = None,
                 width: int | None = None):
        """
        :param rules:
            The cutoff rules, which also decide the classes to start with (none of them used as cutoff):
              - a Cutoffs object: one class with all its rules, named after the Cutoffs
              - a list of Cutoffs objects (e.g. [sand, shale]): one class each
              - a list of CutoffRule: one class for the rules sharing a name, and one for each rule without a name
        :param rules_table:
            CutoffRulesTable
            An existing rules table to use instead of rules. Then there are no classes to start with, unless given
        :param classes:
            list of dict
            The classes to start with, instead of the ones made from rules, e.g.
            [{'name': 'Sand', 'rules': ['Cutoff 1', 'Cutoff 2'], 'use': False}, ...]
        :param width:
            int
        """
        if width is None:
            width = 600
        self.width = width
        self.height = 120
        if isinstance(rules, CutoffRulesTable):
            rules_table, rules = rules, None
        groups = _flatten_rule_groups(rules)
        if rules_table is None:
            rules_table = CutoffRulesTable([_r for _, _group in groups for _r in _group], width=width)
        self._rules_table = rules_table

        if classes is None:
            classes = []
            _i = 0
            for _n, (_group_name, _group) in enumerate(groups):
                _names = rules_table.names[_i:_i + len(_group)]
                _i += len(_group)
                if _group_name:
                    _class_name = _group_name
                elif isinstance(rules, Cutoffs) or (isinstance(rules, list) and rules and
                                                    isinstance(rules[0], Cutoffs)):
                    _class_name = 'Class {}'.format(_n + 1)
                else:
                    _class_name = _names[0]
                classes.append({'name': _class_name, 'rules': list(_names), 'use': False})
        _dict = {_k: [] for _k in self.keys}
        for _c in classes:
            _dict['use'].append(bool(_c.get('use', False)))
            _dict['name'].append(_c['name'])
            _dict['rules'].append(list(_c.get('rules', [])))
        self._cds = ColumnDataSource(_dict)

    @property
    def rules_table(self) -> CutoffRulesTable:
        return self._rules_table

    @property
    def cds(self) -> ColumnDataSource:
        """ColumnDataSource with the columns 'use', 'name' (the class) and 'rules' (a list of rule names per class)"""
        return self._cds

    @property
    def rules(self) -> list:
        """The rules of the rules table"""
        return self.rules_table.rules

    @property
    def classes(self) -> dict:
        """{class name: [CutoffRule, ...]}, from the current content of the tables"""
        _rules = {_r.name: _r for _r in self.rules_table.to_rules(self.rules_table.cds)}
        return {_name: [_rules[_n] for _n in _names if _n in _rules]
                for _name, _names in zip(self.cds.data['name'], self.cds.data['rules'])}

    def create_mask(self, data, classes_cds: ColumnDataSource | None = None,
                    rules_cds: ColumnDataSource | None = None, verbose: bool = False) -> np.ndarray:
        """
        Returns the boolean mask that keeps the data belonging to any of the classes that are ticked 'Use as cutoff'
        (OR), where each class is the AND of its rules. With no class ticked, all data is kept.
        NOTE the data has no units, so the data and the limits of the rules must be in the same units

        :param data:
            ColumnDataSource, or dict, with the data. Its keys must match the Parameter of the rules
        :param classes_cds:
            The cds of this table. Default is self.cds
        :param rules_cds:
            The cds of the rules table. Default is self.rules_table.cds
        """
        if classes_cds is None:
            classes_cds = self.cds
        if rules_cds is None:
            rules_cds = self.rules_table.cds
        _data = data.data if isinstance(data, ColumnDataSource) else data
        n = len(next(iter(_data.values())))
        rule_masks = self.rules_table.rule_masks(_data, rules_cds)
        used = [_i for _i, _u in enumerate(classes_cds.data['use']) if _u]
        if len(used) == 0:
            return np.ones(n, dtype=bool)
        mask = np.zeros(n, dtype=bool)
        for _i in used:
            _class_mask = np.ones(n, dtype=bool)
            for _name in classes_cds.data['rules'][_i]:
                if _name in rule_masks:
                    _class_mask &= rule_masks[_name]
            if verbose:
                print_info('Class {} keeps {} of {} samples'.format(classes_cds.data['name'][_i],
                                                                     int(_class_mask.sum()), n), 'info', logger)
            mask |= _class_mask
        return mask

    def active_cutoffs(self, classes_cds: ColumnDataSource | None = None,
                       rules_cds: ColumnDataSource | None = None) -> list:
        """The classes used as cutoffs, with their rules, e.g. ['Sand: vcl<0.5[] AND phie>0.1[]']"""
        if classes_cds is None:
            classes_cds = self.cds
        if rules_cds is None:
            rules_cds = self.rules_table.cds
        _rules = {_r.name: _r for _r in self.rules_table.to_rules(rules_cds)}
        return ['{}: {}'.format(_name, ' AND '.join(str(_rules[_n]) for _n in _names if _n in _rules))
                for _use, _name, _names in zip(classes_cds.data['use'], classes_cds.data['name'],
                                               classes_cds.data['rules']) if _use]

    def table_columns(self) -> list:
        from bokeh.models import CheckboxEditor, StringEditor, TableColumn, HTMLTemplateFormatter
        rules_formatter = HTMLTemplateFormatter(template='<%= (value || []).join(", ") %>')
        return [
            TableColumn(field='use', title='Use as cutoff', editor=CheckboxEditor(), width=60),
            TableColumn(field='name', title='Class', editor=StringEditor()),
            TableColumn(field='rules', title='Cutoff rules (choose below)', formatter=rules_formatter)
        ]

    def draw(self, parameters: list | None = None, units: list | None = None, log_units: dict | None = None,
             verbose: bool = False):
        """
        Returns the rules table and the classes table, which work in the browser

        :param parameters:
            list
            Parameters (logs) the rules can use. Default is the parameters of the rules
        :param units:
            list
            Units offered for the rules. Default is the units of the rules
        :param log_units:
            dict
            Units of each parameter, given to a new rule
        :return:
            rules_layout, classes_layout
            The rules table (with its buttons), and the classes table with the menu to choose the rules of the
            selected class and its buttons
        """
        from bokeh.models import Button, DataTable, Div, MultiChoice
        rules_cds = self.rules_table.cds
        classes_cds = self.cds
        rules_layout = self.rules_table.draw(parameters, units, log_units)

        title = Div(text="""<div style="font-size:12px; font-weight:600; margin-bottom:0px; text-align:center">
                            Classifications</div>""")
        table = DataTable(source=classes_cds, columns=self.table_columns(), editable=True, width=self.width,
                          height=self.height, index_position=-1, index_header='index')
        chooser = MultiChoice(title='Select a class above to choose its cutoff rules',
                              options=list(rules_cds.data['name']), value=[], disabled=True, width=self.width)

        # Selecting a class shows its rules in the menu
        classes_cds.selected.js_on_change('indices', CustomJS(args=dict(classes=classes_cds, chooser=chooser),
                                                              code="""
            const selected = classes.selected.indices;
            if (selected.length != 1) {
                chooser.disabled = true;
                chooser.title = 'Select a class above to choose its cutoff rules';
                return;
            }
            const i = selected[0];
            chooser.title = 'Cutoff rules of ' + classes.data['name'][i] + ' (combined with AND)';
            chooser.value = Array.from(classes.data['rules'][i] ?? []);
            chooser.disabled = false;
        """))
        # Changing the menu changes the rules of the selected class
        chooser.js_on_change('value', CustomJS(args=dict(classes=classes_cds, chooser=chooser), code="""
            const selected = classes.selected.indices;
            if (selected.length != 1) {
                return;
            }
            const i = selected[0];
            const now = Array.from(classes.data['rules'][i] ?? []);
            const chosen = Array.from(chooser.value);
            if (now.length != chosen.length || now.some((v, k) => v !== chosen[k])) {
                classes.patch({rules: [[i, chosen]]});
            }
        """))
        # The classes follow the rules table: renamed rules are renamed, deleted rules removed, and the menu offers
        # the current rules. The last known rule names are kept to find the renamed and deleted ones
        last_names = list(rules_cds.data['name'])
        follow_rules = CustomJS(args=dict(rules=rules_cds, classes=classes_cds, chooser=chooser,
                                          last_names=last_names), code="""
            const names = Array.from(rules.data['name']);
            const renamed = new Map();
            if (names.length == last_names.length) {
                for (let i = 0; i < names.length; i++) {
                    if (names[i] !== last_names[i]) {
                        renamed.set(last_names[i], names[i]);
                    }
                }
            }
            const current = new Set(names);
            const update = (list) => Array.from(list ?? []).map((n) => renamed.has(n) ? renamed.get(n) : n)
                                                         .filter((n) => current.has(n));
            const patches = [];
            for (let i = 0; i < classes.data['rules'].length; i++) {
                const before = Array.from(classes.data['rules'][i] ?? []);
                const after = update(before);
                if (after.length != before.length || after.some((v, k) => v !== before[k])) {
                    patches.push([i, after]);
                }
            }
            last_names.length = 0;
            last_names.push(...names);
            chooser.options = names;
            const value = update(chooser.value);
            if (value.length != chooser.value.length || value.some((v, k) => v !== chooser.value[k])) {
                chooser.value = value;
            }
            if (patches.length > 0) {
                classes.patch({rules: patches});
            }
        """)
        rules_cds.js_on_change('patching', follow_rules)
        rules_cds.js_on_change('data', follow_rules)

        add_class = Button(label='Add class', button_type='success')
        add_class.js_on_click(CustomJS(args=dict(classes=classes_cds), code="""
            const data = {};
            for (const key of Object.keys(classes.data)) {
                data[key] = Array.from(classes.data[key]);
            }
            let n = data['name'].length + 1;
            while (data['name'].includes('Class ' + n)) {
                n++;
            }
            data['use'].push(false);
            data['name'].push('Class ' + n);
            data['rules'].push([]);
            classes.data = data;
        """))
        delete_classes = Button(label='Delete selected classes', button_type='warning')
        delete_classes.js_on_click(CustomJS(args=dict(classes=classes_cds),
                                            code=_DELETE_SELECTED_ROWS_JS.replace('SOURCE', 'classes')))
        classes_layout = column(title, table, chooser, row(add_class, delete_classes))
        return rules_layout, classes_layout


class Cutoffs:
    def __init__(self,
                 cutoffs: list | None = None,
                 name: str | None = None,
                 from_string: str | None = None,
                 from_dict: dict | None = None
                 ):
        """

        :param name:
        :param cutoffs:
            List of CutOffRules
        :param from_string:
            str
            Interpret a string,
            E.G.: "VCL>0.8[], PHIE<0.1[], vp><[2000, 4000][m/s], interval:Heather FM[]"

            Is over-ruled by cutoffs when it is set
        :param from_dict:
            dict
            {<Parameter>: [<Operator>, <Limit>]} or {<Parameter>: [<Operator>, <Limit>, <Units>]}, e.g.
            {'Volume': ['<', 0.5], 'Porosity': ['><', [0.1, 0.2]], 'P velocity': ['>', 3000, 'm/s']}
            The parameter is a log type (see use_log_table()) or a log name. A limit without units is dimensionless,
            unless units are given as the third item; a limit can also be a pint Quantity (or a list of them).
            The rules are named 'Cutoff 1', 'Cutoff 2', ... See Cutoffs.from_dict().
            Is over-ruled by cutoffs and from_string
        """
        import re
        self.name = name

        # over-rule from_string and from_dict when cutoffs are set
        if cutoffs is not None:
            from_string = None
            from_dict = None
        else:
            cutoffs = []
        if from_string is not None:
            from_dict = None
        if from_dict is not None:
            cutoffs = self.rules_from_dict(from_dict)

        cutoff_names = []

        # Interpret the from_string to create cutoff rules
        if isinstance(from_string, str):
            #  To find a comma that is NOT within square brackets
            pattern = r',(?=(?:[^\[\]]*\[[^\[\]]*\])*[^\[\]]*$)'
            parts = re.split(pattern, from_string)
            # print("Split result:", [p.strip() for p in parts])
            for p in parts:
                cutoffs.append(
                    CutoffRule(from_string=p)
                )


        for _key in cutoffs:
            if not isinstance(_key, CutoffRule):
                error_txt = 'Cutoffs must be provided as a CutoffRule'
                print_info(error_txt, 'error', logger=logger, raiser='IOError')
            if _key.param in cutoff_names:
                warn_txt = '{} is repeated and last occurrence is ignored'.format(_key.param)
                print_info(warn_txt, 'warning', logger=logger)
            cutoff_names.append(_key.param)

        self.cutoffs = cutoffs

    @classmethod
    def from_dict(cls, rules: dict, name: str | None = None) -> 'Cutoffs':
        """
        Creates a Cutoffs object from a dictionary {<Parameter>: [<Operator>, <Limit>(, <Units>)]}, e.g.
            Cutoffs.from_dict({'Volume': ['<', 0.5], 'Porosity': ['><', [0.1, 0.2]], 'P velocity': ['>', 3000, 'm/s']})
        See the from_dict argument of Cutoffs()
        """
        return cls(cutoffs=cls.rules_from_dict(rules), name=name)

    @staticmethod
    def rules_from_dict(rules: dict) -> list:
        """
        The CutoffRule's of a dictionary {<Parameter>: [<Operator>, <Limit>(, <Units>)]}, named 'Cutoff 1', ...
        """
        def _quantity(_value, _units):
            if isinstance(_value, pint.Quantity):
                return _value if _units is None else _value.to(_units)
            return Q_(float(_value), '' if _units is None else _units)

        _rules = []
        for _n, (_param, _spec) in enumerate(rules.items()):
            if not isinstance(_spec, (list, tuple)) or len(_spec) not in (2, 3):
                raise ValueError('The rule of {} must be [<Operator>, <Limit>] or [<Operator>, <Limit>, <Units>], '
                                 'not {}'.format(_param, _spec))
            _operator, _limit = _spec[0], _spec[1]
            _units = _spec[2] if len(_spec) == 3 else None
            if isinstance(_limit, (list, tuple)):
                _limit = [_quantity(_v, _units) for _v in _limit]
            else:
                _limit = _quantity(_limit, _units)
            _rules.append(CutoffRule(param=_param, operator=_operator, limit=_limit, name='Cutoff {}'.format(_n + 1)))
        return _rules

    @property
    def cutoff_params(self):
        return [_x.param for _x in self.cutoffs]

    def __len__(self):
        return len(self.cutoffs)

    def __str__(self):
        return ', '.join([str(m) for m in self.cutoffs])

    def append(self, new_cutoffs):
        if isinstance(new_cutoffs, list):
            for i, co in enumerate(new_cutoffs[:]):
                if co.param in self.cutoff_params:
                    warn_txt = '{} is repeated and last occurrence is ignored'.format(co.param)
                    print_info(warn_txt, 'warning', logger=logger)
                    _ = new_cutoffs.pop(i)
            self.cutoffs = self.cutoffs + new_cutoffs
        elif isinstance(new_cutoffs, CutoffRule):
            if new_cutoffs.param in self.cutoff_params:
                warn_txt = '{} is repeated and last occurrence is ignored'.format(new_cutoffs.param)
                print_info(warn_txt, 'warning', logger=logger)
            else:
                self.cutoffs.append(new_cutoffs)

    def get_dict(self):
        """
        Returns a dictionary with the rules in a format used by many functions
        NOTE that the units of the limits are ignored
        :return:
        dict(<param1>=[<operator>: <limit>], ...)
        """
        return_dict = {}
        for rule in self.cutoffs:
            this_list = [rule.operator]
            if isinstance(rule.limit, pint.Quantity):
                this_list.append(rule.limit.magnitude)
            elif isinstance(rule.limit, list):
                this_list.append([rule.limit[0].magnitude, rule.limit[1].magnitude])
            elif isinstance(rule.limit, str):
                this_list.append(rule.limit)

            return_dict[rule.param] = this_list
        return return_dict

    def use_log_table(self, log_table: LogTable):
        """
        Returns a new CutOffs object where the parameter names have been converted from 'log type' (e.g. 'P velocity')
         to 'log names' (e.g. 'vp_brine')

        :param log_table:
            In a multi log LogTable, the user is asked which log to use if a rule's log type has several logs
        :return:
        """
        new_rules = deepcopy(self.cutoffs)
        for _rule in new_rules:
            try:
                _rule.param = log_table.select_log(_rule.param)
            except KeyError:
                # warn_txt = 'Log type {} is not found in log_table: {}'.format(
                #     _rule.param, ', '.join(list(log_table.keys())))
                # print_info(warn_txt, 'warning', logger=logger)
                continue
        return Cutoffs(cutoffs=new_rules, name=self.name)

    def from_string(self, input_string: str):
        """
        Creates a list of CutoffRule's given a list similar to:
            "VCL>0.8[], PHIE<0.1[], vp><[2000, 4000][m/s], interval:Heather FM[]"

        :param input_string:
            str
            e.g.
            "VCL>0.8, PHIE<0.1"
        :return:
        """
        if self.cutoffs is None:
            self.cutoffs = [CutoffRule(from_string=_x) for _x in input_string.split(',')]

    def create_mask(self, data: dict[str, np.ndarray], verbose: bool = False):
        return(_combine_masks([
            _r.create_mask(data, verbose=verbose) for _r in self.cutoffs
        ]))

class Template:
    """
    Template class
    """
    def __init__(self,
                 full_name: str | None = None,
                 name: str | None = None,
                 well: str | None = None,
                 units: str | None = None,
                 min: float | None = None,
                 max: float | None = None,
                 colormap: str | None = None,
                 center: float | None = None,
                 bounds: list | None = None,
                 scale: str | None = None,
                 line_color: str | None = None,
                 line_style: str | None = None,
                 line_width: float | None = None,
                 fill_color: str | None = None,
                 marker: str | None = None
                 ):

        self.full_name = full_name
        self.name = name
        self.well = well
        self.units = units
        self.min = min
        self.max = max
        self.colormap = colormap
        self.center = center
        self.bounds = bounds
        self.scale = scale
        self.line_color = line_color
        self.line_style = line_style
        self.line_width = line_width
        self.fill_color = fill_color
        self.marker = marker

    def keys(self):
        return self.__dict__.keys()

    def __str__(self):
        """
        Return better readable string representation of template object.
        """
        keys = list(self.keys())
        try:
            i = max([len(k) for k in keys])
        except ValueError:
            # no keys
            return ''
        pattern = "%%%ds: %%s" % i
        head = [pattern % (k, self.__dict__[k]) for k in keys]
        return "\n".join(head)

    def get_from_project(self,
                         project_file: str,
                         log_type: str):
        """

        :param project_file:
            str
            Full pathname of project xlsx file
        :param log_type:
            str
            Name of the log type, e.g. "S Velocity"
        :return:
        """
        table = pd.read_excel(project_file, header=1, sheet_name='Templates', engine='openpyxl')
        all_templates = templates_from_table(table)
        for key in list(all_templates[log_type].keys()):
            self.__setattr__(key, all_templates[log_type][key])

        # # Also add the style settings for the wells
        # table = pd.read_excel(project_file, header=1, sheet_name='Well settings', engine='openpyxl')
        # all_templates = templates_from_table(table, well_style=True)
        # for key in list(all_templates[log_type].keys()):
        #     self.__setattr__(key, all_templates[log_type][key])

    def dict(self):
        return {self.name: self.__dict__}

    @classmethod
    def from_dict(cls, template_dict: 'dict | Template | None') -> 'Template':
        """
        Creates a Template from a template dictionary, as used by the plotting functions, e.g.
            {'full_name': 'Sonic', 'unit': 'us/ft', 'min': 60., 'max': 120., 'line color': 'g'}

        :param template_dict:
            dict, Template or None
            Both the attribute names of Template, and the old keys with spaces, e.g. 'line color' and 'unit', are
            accepted. Keys that are not attributes of Template, e.g. 'description' and 'type', are ignored.
            A Template is returned as it is, and None returns an empty Template
        :return:
            Template
        """
        if template_dict is None:
            return cls()
        if isinstance(template_dict, Template):
            return template_dict
        if not isinstance(template_dict, dict):
            raise TypeError('Template should be a dictionary, not {}'.format(type(template_dict)))
        attributes = vars(cls()).keys()
        kwargs = {}
        for key, value in template_dict.items():
            key = _TEMPLATE_KEYS.get(key, key)
            if key in attributes:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def default_templates(cls) -> dict:
        """
        Returns a dictionary of log type: Template, with default templates for some log types
        A new set of Templates is returned for each call, so they can be modified without changing the defaults
        """
        return {_key: cls(**_kwargs) for _key, _kwargs in _DEFAULT_TEMPLATES.items()}

    def plot_settings(self):
        """
        Returns the settings of this template in a form directly useful for the plotting functions

        :return:
            label, limits, line_style, plot_style
            str, list, dict, dict
            e.g.
            'Sonic [us/ft]',
            [60., 120.],
            {'lw': 1, 'color': '#2ca02c', 'ls': '-'},
            {'cmap': 'jet', 'cnt': None, 'bnds': None, 'scale': 'lin'}
        """
        label = self.full_name if self.full_name is not None else self.name
        label = '' if label is None else str(label)
        if self.units is not None:
            label += ' [{}]'.format(self.units)

        limits = [_to_float(self.min), _to_float(self.max)]
        line_style = {'lw': self.line_width, 'color': self.line_color, 'ls': self.line_style}
        plot_style = {'cmap': self.colormap, 'cnt': self.center, 'bnds': self.bounds, 'scale': self.scale}
        return label, limits, line_style, plot_style


def _to_float(value):
    """
    Returns value as a float, or None if that's not possible
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Maps the old keys of the template dictionaries to the attribute names of Template
_TEMPLATE_KEYS = {
    'unit': 'units',
    'line color': 'line_color',
    'line style': 'line_style',
    'line width': 'line_width',
    'fill color': 'fill_color',
}

# Used by Template.default_templates()
_DEFAULT_TEMPLATES = {
    'Resistivity': dict(full_name='Resistivity', name='Resistivity', units='$\\Omega m$', min=0.2, max=200.,
                        colormap='jet', scale='log', line_color='#1f77b4', line_style='-', line_width=1),
    'Sonic': dict(full_name='Sonic', name='Sonic', units='$\\mu s/F$', min=60., max=120.,
                  colormap='jet', scale='lin', line_color='#2ca02c', line_style='-', line_width=1),
    'TOC': dict(full_name='TOC', name='TOC', units='%', min=1., max=5.,
                colormap='jet', scale='lin', line_color='#9467bd', line_style='-', line_width=1, marker='*'),
}


class TemplatesTable:
    def __init__(self,
                 templates: list,
                 width: int | None = None):
        """

        :param templates:
            list
            List of Template objects
        :param width:
        """
        if width is None:
            width = 600
        self.width = width
        self.height = 200
        if templates is None:
            templates = []
        self._templates = templates
        self.keys = ['name', 'line_color', 'line_width', 'line_style']
        self.line_styles = {'-': 'solid', '--': 'dashed', ':': 'dotted', '-.': 'dashdot', '.-': 'dotdash'}

        _dict = {_key: [] for _key in self.keys}
        # for _t in self._templates:
        for _t in self.templates:
            for _key in self.keys:
                _val = _t.__dict__[_key]
                if _val is None:
                    if _key == 'line_color':
                        _val = 'blue'
                    elif _key == 'line_width':
                        _val = 1.
                    elif _key == 'line_style':
                        _val = '-'
                _dict[_key].append(_val)

        self._cds = ColumnDataSource(_dict)

    @property
    def templates(self):
        return self._templates

    @templates.setter
    def templates(self, new_templates):
        self._templates = new_templates

    @property
    def cds(self) -> ColumnDataSource:
        return self._cds

    @cds.setter
    def cds(self, new_cds):
        if isinstance(new_cds, ColumnDataSource):
            self._cds = new_cds
        elif isinstance(new_cds, dict):
            self._cds = ColumnDataSource(new_cds)
        else:
            raise IOError('New cds must be either ColumnDataSource or Dict, not {}'.format(
                type(new_cds)
            ))

    def table_columns(self):
        from bokeh.models import (SelectEditor, StringEditor, TableColumn, IntEditor, HTMLTemplateFormatter)
        colored_cell_template = """
                <div style="background:<%= 
                    (function color_from_val(){
                        return(line_color)
                        }()) %>; 
                    color: white"> 
                <%= value %>
                </div>
            """
        formatter = HTMLTemplateFormatter(template=colored_cell_template)

        table_columns = [
            TableColumn(field='name', title='Name', editor=SelectEditor(options=[_t.name for _t in self.templates])),
            TableColumn(field='line_color', title='Line color', editor=StringEditor(), formatter=formatter),
            TableColumn(field='line_width', title='Line width', editor=IntEditor(step=1)),
            TableColumn(field='line_style', title='Line style',
                        editor=SelectEditor(options=list(self.line_styles.keys())))
        ]
        return table_columns

    def draw(self,
             cds: ColumnDataSource) -> DataTable:
        """
        Returns a table

        :param cds:
            ColumnDataSource
            Source for style used for plotting data
        :return:
        """

        return DataTable(
            source=cds,
            columns=self.table_columns(),
            editable=True,
            width=self.width,
            height=self.height,
            index_position=-1,
            index_header='index'
        )

class StratUnit(object):
    """
    Contains information about one specific stratigraphic unit (Group, Formation, Member, ...)
    Must have a unique name
    """

    def __init__(self,
                 name: str,
                 level: int,
                 desc=None,
                 source=None,
                 color=None
                 ):
        """

        :param name:
        :param level:
            int
            High number indicates higher order intervals (e.g. a sub interval, "Stage" or "Member"), while lower number indicate
            lower order hierarchies (e.g. "Era" or "Group")
            Set it to 0 when unknown or uncertain
            This integer is used in log_plotter.py to draw rectangles to represent the stratigraphic unit
        :param desc:
        :param source:
            str
            E.G. <User name>, or  "sodir", ...
        :param color:
        """
        if name is None:
            raise IOError('An Interval must have a name')
        self.name = name
        self.level = level
        self.desc = desc
        self.source = source
        self.color = color

    def __str__(self):
        return print_function(self)

    def __getitem__(self, item):
        return self.__dict__[item]

    def keys(self):
        return self.__dict__.keys()


class Interval:
    """
   Creates a relation between a strat. unit and a well, and the top and base of the strat. unit in that well
    """
    def __init__(self,
                 well: str,
                 top: pint.Quantity,
                 base: pint.Quantity,
                 interval_info: StratUnit,
                 depth_type: str | None = None):
        """

        :param well:
        :param top:
        :param base:
        :param interval_info:
        :param depth_type:
            str
        """
        import blixt_geo_py.core.log_curve as brlc
        self.well = well
        if depth_type is None:
            depth_type = 'md'
        self.top = brlc.handle_depth(top, depth_units=None, depth_type=depth_type)
        self.base = brlc.handle_depth(base, depth_units=None, depth_type=depth_type)
        self.interval_info = interval_info

    def __str__(self):
        return print_function(self)
    @property
    def name(self):
        return self.interval_info.name

    # Dont know if a need setters?
    # @name.setter
    # def name(self, value):
    #     self.interval_info.name = value

    @property
    def level(self):
        return self.interval_info.level

    @property
    def color(self):
        return self.interval_info.color

    @property
    def source(self):
        return self.interval_info.source

    @property
    def desc(self):
        return self.interval_info.desc

    @property
    def thickness(self):
        return self.base - self.top

    @property
    def mid(self):
        return 0.5 * (self.top + self.base)

    def distance_to_top(self, this_depth: pint.Quantity):
        """
        Distance to top of interval.
        Positive values when this_depth is deeper than top
        :param this_depth:
            pint.Quantity
        :return:
            pint.Quantity
        """
        return -1. * (self.top - this_depth)  # putting self.top ensures the result uses the same units as self.top

    def distance_to_base(self, this_depth: pint.Quantity):
        """
        Distance to base of interval.
        Positive values when this_depth is shallower than base
        :param this_depth:
            pint.Quantity
        :return:
            pint.Quantity
        """
        return self.base - this_depth


class Intervals(object):
    """
    Object that holds a number of working intervals / tops for many wells
    """
    def __init__(self,
                 name: str | None = None,
                 intervals: list | None = None,
                 verbose=False):
        """
        :param name:
            str
        :param intervals:
            list list(Interval)
            List of all single intervals
        :param verbose:
            bool
        """
        self.name = name
        if intervals is None:
            self.intervals = []
        elif isinstance(intervals, list):
            self.intervals = intervals
        else:
            raise IOError('Intervals must be a list (of intervals)')

    def __len__(self):
        return len(self.intervals)

    def __str__(self):
        return print_function(self)

    def interval_names(self) -> list:
        return list(set([_x.name for _x in self.intervals]))

    def keep_wells(self, well_names: list):
        for _interval in self.intervals[:]:
            if _interval.well not in well_names:
                self.intervals.remove(_interval)

    def keep_intervals(self, interval_names: list):
        for _interval in self.intervals[:]:
            if _interval.name.lower() not in [_name.lower() for _name in interval_names]:
                self.intervals.remove(_interval)

    def well_names(self) -> list:
        return list(set([_x.well for _x in self.intervals]))

    def get_intervals(self, interval_name: str, well_name: str) -> list:
        """
        Returns all occurrences of the interval in the well, sorted by their top.
        An interval can occur more than once in a well, e.g. when it is repeated by a fault.
        Empty list if the interval is not in the well
        """
        _intervals = [_interval for _interval in self.intervals
                      if _interval.name.lower() == interval_name.lower() and _interval.well.lower() == well_name.lower()]
        return sorted(_intervals, key=lambda _int: _int.top)

    def get_interval(self, interval_name: str, well_name: str) -> Interval | None:
        """
        Returns the interval in the well, or None if it is not in the well.
        When the interval occurs more than once in the well, the shallowest is returned, with a warning.
        Use get_intervals(), get_cutoff_rule(), get_mid() or distance_to_top() to take all occurrences into account
        """
        _intervals = self.get_intervals(interval_name, well_name)
        if len(_intervals) == 0:
            return None
        if len(_intervals) > 1:
            print_info('Interval {} occurs {} times in {}. Only the shallowest is returned by get_interval()'.format(
                interval_name, len(_intervals), well_name), 'warning', logger)
        return _intervals[0]

    def get_mid(self, interval_name: str, well_name: str) -> pint.Quantity | None:
        """
        Returns the mid depth of the interval in the well, or None if it is not in the well.
        When the interval occurs more than once, it is the mean of the mid depths of all occurrences, weighted by
        their thickness. That is the mean depth of the samples inside the interval, for evenly sampled data
        """
        _intervals = self.get_intervals(interval_name, well_name)
        if len(_intervals) == 0:
            return None
        if len(_intervals) == 1:
            return _intervals[0].mid
        _thickness = sum([_int.thickness for _int in _intervals], Q_(0., 'm'))
        if _thickness.magnitude == 0:
            return _intervals[0].mid
        return sum([_int.mid * _int.thickness for _int in _intervals], Q_(0., 'm**2')) / _thickness

    def distance_to_top(self, interval_name: str, well_name: str, this_depth: pint.Quantity) -> pint.Quantity:
        """
        Distance from the top of the interval to each depth in this_depth, positive when this_depth is deeper.
        When the interval occurs more than once in the well, the distance is to the top of the occurrence that
        contains the depth. Depths outside all occurrences are NaN.
        When the interval only occurs once, it is the same as Interval.distance_to_top(), also outside the interval

        :param this_depth:
            pint.Quantity
            Depth (md), a single value or an array
        """
        _intervals = self.get_intervals(interval_name, well_name)
        if len(_intervals) == 0:
            raise IOError('Interval {} is not in {}'.format(interval_name, well_name))
        if len(_intervals) == 1:
            return _intervals[0].distance_to_top(this_depth)
        _depth = np.atleast_1d(this_depth.to('m').magnitude).astype(float)
        _distance = np.full(_depth.shape, np.nan)
        for _int in _intervals:
            _inside = (_depth >= _int.top.to('m').magnitude) & (_depth <= _int.base.to('m').magnitude)
            # A depth at the base of one occurrence and the top of the next belongs to the shallowest
            _inside &= np.isnan(_distance)
            _distance[_inside] = _depth[_inside] - _int.top.to('m').magnitude
        if np.ndim(this_depth.magnitude) == 0:
            _distance = _distance[0]
        return Q_(_distance, 'm').to(_intervals[0].top.units)

    def get_well_depth_range(self,  well_name):
        min_top = 1E6
        max_base = -1E6
        for _interval in self.intervals:
            if _interval.well != well_name:
                continue
            if _interval.top.magnitude <= min_top:
                min_top = _interval.top.magnitude
            if _interval.base.magnitude >= max_base:
                max_base = _interval.base.magnitude
        return min_top,  max_base

    def get_well_intervals(self, well_name, sorted_by_top: bool = False) -> list:
        _levels = []
        for _interval in self.intervals:
            if _interval.well.lower() == well_name.lower():
                _levels.append(_interval)

        if sorted_by_top:
           sorted_levels = sorted(_levels, key=lambda _int: _int.top)
        else:
            sorted_levels = _levels

        return sorted_levels

    def check_for_overlapping_intervals(self, well_name: str | None = None, tolerance: pint.Quantity | None = None) -> list:
        """
        Returns list of overlapping intervals.
        Empty list if no overlaps are found
        :param well_name:
            Only checks for overlaps among intervals in this well
        :param tolerance:
        :return:
        """
        if tolerance is None:
            tolerance = Q_(5., 'm')

        if well_name is None:
            _wells = self.well_names()
        else:
            _wells = [well_name]

        overlaps = []
        for _well in _wells:
            _well_intervals = self.get_well_intervals(_well)
            # Compare each pair of intervals once. Two occurrences of the same interval are compared too, as an
            # interval may occur more than once in a well, but not at the same depth
            for i, _interval_a in enumerate(_well_intervals):
                for _interval_b in _well_intervals[i + 1:]:
                    if np.abs(_interval_a.top.to('m').magnitude - _interval_b.top.to('m').magnitude) < tolerance.to('m').magnitude:
                        overlaps.append('{} overlaps with {} in {}'.format(_interval_b.name, _interval_a.name, _well))

        return overlaps


    def add_interval(self, interval: Interval):
        self.intervals.append(interval)

    def get_strat_units(self) -> dict:
        """
        Returns a dictionary which contains all the StratUnit content
        :return:
        """
        strat_unit_dict = {'name': [], 'level': [], 'desc': [], 'source': [], 'color': []}
        for _interval in self.intervals:
            if _interval.name in strat_unit_dict['name']:  # avoid repeating
                continue
            else:
                strat_unit_dict['name'].append(_interval.name)
                strat_unit_dict['level'].append(_interval.level)
                strat_unit_dict['desc'].append(_interval.desc)
                strat_unit_dict['source'].append(_interval.source)
                strat_unit_dict['color'].append(_interval.color)
        return strat_unit_dict

    def get_intervals_dict(self,
                           well_name: str | None = None, show_only_intervals: list | None = None) -> dict:
        """
        Returns a dictionary with all intervals

        :param well_name:
            str or None
            if well_name is not None, it filters out all other wells

        :param show_only_intervals:
            list or None
            If None, all intervals are set visible
            If list of interval names, only these are set visible
        :return:
        """
        # intervals_dict = {'well': [], 'name': [], 'top MD [m]': [], 'base MD [m]': [],
        intervals_dict = {'well': [], 'name': [], 'top': [], 'base': [],
                          'level': [], 'color': [], 'source': [], 'visible': [], 'note': []}
        for _interval in self.intervals:
            if well_name is not None:
                if well_name.upper() != _interval.well.upper():
                    continue
            intervals_dict['well'].append(_interval.well.upper())
            intervals_dict['name'].append(_interval.name)
            # intervals_dict['top MD [m]'].append(_interval.top.to('m').magnitude)
            # intervals_dict['base MD [m]'].append(_interval.base.to('m').magnitude)
            intervals_dict['top'].append(_interval.top.to('m').magnitude)
            intervals_dict['base'].append(_interval.base.to('m').magnitude)
            intervals_dict['level'].append(_interval.level)
            intervals_dict['color'].append(_interval.color)
            intervals_dict['source'].append(_interval.source)
            if show_only_intervals is None:
                intervals_dict['visible'].append(True)
            else:
                if _interval.name.lower() in [xx.lower() for xx in show_only_intervals]:
                    intervals_dict['visible'].append(True)
                else:
                    intervals_dict['visible'].append(False)
            intervals_dict['note'].append(_interval.desc)
        return intervals_dict

    def get_cutoff_rule(self, interval_name: str, well_name: str) -> CutoffRule:
        """
        Returns a CutoffRule on md that keeps the data inside the interval in the well.
        When the interval occurs more than once in the well, the data inside any of the occurrences is kept:
            md><[top1, base1, top2, base2, ...]
        When the interval is not in the well, the rule covers the depth range of all intervals in the well
        """
        _intervals = self.get_intervals(interval_name, well_name)
        if len(_intervals) == 0:
            _top, _base = self.get_well_depth_range(well_name)
            return CutoffRule('md', '><', [Q_(_top, 'm'), Q_(_base, 'm')])
        return CutoffRule('md', '><', [_depth for _int in _intervals for _depth in (_int.top, _int.base)])

    def write_to_excel(self, file_name, intervals_sheet, interval_info_sheet, append: bool = False):
        import openpyxl
        int_rows = 0
        int_info_rows = 0
        int_header = True
        info_header = True
        if not os.path.isfile(file_name):
            wb = openpyxl.Workbook()
            wb.save(filename=file_name)
        elif append:
            # Figure out the row numbers where we can start appending data
            wb = openpyxl.load_workbook(file_name)
            try:
                sheet = wb[intervals_sheet]
                int_rows = sheet.max_row
                int_header = False
            except KeyError:   # this sheet doesn't exist, so we create it later
                pass
            try:
                sheet = wb[interval_info_sheet]
                int_info_rows = sheet.max_row
                info_header = False
            except KeyError:   # this sheet doesn't exist, so we create it later
                pass
            wb.close()

        # First collect and write the interval info
        interval_info_dict = self.get_strat_units()
        df = pd.DataFrame(interval_info_dict)
        with pd.ExcelWriter(file_name, mode='a', if_sheet_exists='overlay', engine='openpyxl') as writer:
            df.to_excel(
                writer, sheet_name=interval_info_sheet, startcol=0, startrow=int_info_rows, index=False,
                header=info_header)

        # Then the individual intervals in each well
        intervals_dict = self.get_intervals_dict()
        df = pd.DataFrame(intervals_dict)
        with pd.ExcelWriter(file_name, mode='a', if_sheet_exists='overlay', engine='openpyxl') as writer:
            df.to_excel(
                writer, sheet_name=intervals_sheet, startcol=0, startrow=int_rows, index=False,
                header=int_header)

    def read_sodir_tops(self, file_name, testing=True):
        df = pd.read_excel(file_name, engine='openpyxl')
        for i, well_name in enumerate(df['Wellbore name']):
            well_name = fix_well_name(well_name)
            _top = df['Top depth [m]'][i]
            _base = df['Bottom depth [m]'][i]
            _name = df['Lithostrat. unit'][i]
            _level = df['Level'][i]
            if _level == 'GROUP':
                l = 0
            elif _level == 'FORMATION':
                l = 1
            else:
                l = 2

            _interval_info = StratUnit(_name, l, source='SoDir')
            _interval = Interval(well_name, Q_(float(_top), 'm'), Q_(float(_base), 'm'),
                                 interval_info=_interval_info)

            self.add_interval(_interval)

            if testing and (i > 40):
                break

    def read_blixt_tops(self, file_name: str, intervals_sheet: str = 'Working intervals',
                        interval_info_sheet: str = 'Stratigraphic units'):
        # see if there is a sheet with interval info
        strat_units = None
        if interval_info_sheet in list(pd.read_excel(file_name, engine='openpyxl', sheet_name=None)):
            strat_units = {}
            strat_units_table = pd.read_excel(file_name, engine='openpyxl', sheet_name=interval_info_sheet, header=4)
            for _i, _name in enumerate(strat_units_table['Name']):
                if isinstance(strat_units_table['Use'][_i], float) or ('no' in strat_units_table['Use'][_i].lower()):  # skip strat. units that are not in Use
                    continue
                strat_units[_name] = StratUnit(_name,
                                               strat_units_table['Level'][_i],
                                               desc=strat_units_table['Description'][_i],
                                               source=strat_units_table['Source'][_i],
                                               color=strat_units_table['Color'][_i],
                                               )

        df = pd.read_excel(file_name, engine='openpyxl', sheet_name=intervals_sheet, header=4)
        for i, well_name in enumerate(df['Given well name']):
            interval_name = df['Interval name'][i]
            this_strat_unit = None
            if strat_units is None:
                this_level = get_level_from_name(interval_name, source='sodir')
                this_strat_unit = StratUnit(interval_name, this_level, source='blixt')
            else:
                if interval_name not in list(strat_units.keys()):  # only read the strat. units which are in Use
                    continue
                this_strat_unit = strat_units[interval_name]
            _interval = Interval(
                well=well_name.upper(),
                top=Q_(float(df['Top depth'][i]), 'm'),
                base=Q_(float(df['Base depth'][i]), 'm'),
                interval_info=this_strat_unit
            )

            self.add_interval(_interval)

    def bokeh_plot(self,
                   well_name: str,
                   p: figure):
        pass


class WorkingIntervalsTable:
    def __init__(self,
                 intervals: Intervals,
                 width: int | None = None,
                 set_all_active: bool = True):
        """

        :param intervals:
            blixt_geo_py.core.core.Intervals object

        :param width:
        """
        if width is None:
            width = 600
        self.width = width
        self.height = 300
        self._intervals = intervals
        """
        Returns a ColumnDataSource with the following columns:
            'use', 'name', 'level', 'wells', 'color'
        :return:
            ColumnDataSource
        """
        _well_names = self.intervals.well_names()
        _interval_names = self.intervals.interval_names()

        _dict = self.intervals.get_strat_units()
        _ = _dict.pop('desc')
        _ = _dict.pop('source')
        if set_all_active:
            _dict['use'] = [True] * len(_dict['name'])
        else:
            _dict['use'] = [False] * len(_dict['name'])

        # add a column with the well names that contains the interval of each row
        _wells = []
        for _name in _dict['name']:
            _wl = []
            for _wn in _well_names:
                if len(self.intervals.get_intervals(_name, _wn)) > 0:
                    _wl.append(_wn)
            _wells.append(_wl)

        _dict['wells'] = [', '.join(_w) for _w in _wells]

        self._cds =  ColumnDataSource(_dict)

    @property
    def intervals(self):
        return self._intervals

    @property
    def cds(self) -> ColumnDataSource:
        return self._cds

    @cds.setter
    def cds(self, new_cds):
        if isinstance(new_cds, ColumnDataSource):
            self._cds = new_cds
        elif isinstance(new_cds, dict):
            self._cds = ColumnDataSource(new_cds)
        else:
            raise IOError('New cds must be either ColumnDataSource or Dict, not {}'.format(
                type(new_cds)
            ))

    def __dict__(self):
        return self.intervals.get_intervals_dict()

    def active_intervals_dict(self, cds: ColumnDataSource) -> dict:
        """
        Returns a dictionary suitable for a ColumnDataSource which contains all intervals for all wells
        with their top (m MD) and base and "active" status (status determined by the 'cds' input)

        :param cds:
            ColumnDataSource
            The self.cds of WorkingIntervalsTable
            It is used to set which intervals are active or not

        :return:
        {'interval': [...], 'well': [...], 'top': [...], 'base': [...], 'active': [...]}
        An interval that occurs more than once in a well has one item per occurrence
        """
        _dict = dict(
            interval=[],
            well=[],
            top=[],
            base=[],
            active=[]
        )
        for _int_name in self.intervals.interval_names():
            for _wname in self.intervals.well_names():
                for _int in self.intervals.get_intervals(_int_name, _wname):
                    _dict['interval'].append(_int_name)
                    _dict['well'].append(_wname)
                    _dict['top'].append(_int.top.to('m').magnitude)
                    _dict['base'].append(_int.base.to('m').magnitude)
                    # iterate over all working intervals in 'cds' to see which are active or not
                    _active = False
                    for _i, _i_n in enumerate(cds.data['name']):
                        if _i_n == _int_name and _wname in cds.data['wells'][_i] and cds.data['use'][_i]:
                            _active = True
                    _dict['active'].append(_active)
        return _dict

    def active_intervals(self, cds: ColumnDataSource) -> list:
        _list = []
        for _i, _i_n in enumerate(cds.data['name']):
            if cds.data['use'][_i]:
                _list.append(_i_n)
        return _list

    def create_mask(self, cds: ColumnDataSource, md: pint.Quantity, wells: list | None = None, verbose:bool = False) -> np.array:
        """
        Returns a boolean mask which is True within the intervals that are set Active in the table.
        :param cds:
            ColumnDataSource
            The internal cds property of self.
            Needed as input to active_intervals_dict()
        :param md:
            pint.Quantity
            Array of measured depth with units
        :param wells:
            list
            If provided, must have the same length as the md array
            Our data in cross_plotter.py have merged data from several wells into one array,
            so this list contains the name of the well from which the corresponding md value
            comes from
        :return:
        """
        _intervals = self.active_intervals_dict(cds)
        _mask = np.zeros(len(md), dtype=bool)  # initial mask with all False
        any_active_wis = False
        if wells is None:
            for i, _md in enumerate(md.to('m')):
                for j, _active in enumerate(_intervals['active']):
                    if _active:
                        if (_md.magnitude >= _intervals['top'][j]) and (_md.magnitude < _intervals['base'][j]):
                           _mask[i] = True
                           any_active_wis = True
        else:
            for i, _md in enumerate(md.to('m')):
                for j, _active in enumerate(_intervals['active']):
                    if _active and (_intervals['well'][j] == wells[i]):
                        # print('XXX', _active, _intervals['well'][j], wells[i])
                        if (_md.magnitude >= _intervals['top'][j]) and (_md.magnitude < _intervals['base'][j]):
                            _mask[i] = True
                            any_active_wis = True

        if not any_active_wis:  # No masking was done, need to set all to True
            _mask = np.ones(len(md), dtype=bool)

        return _mask

    @staticmethod
    def color_formatter():
        """
        Formatter that colors a cell by the value of the 'color' column of its row.
        Shared by the working intervals table and the stratigraphy table of add_strat_table() in log_plotter.py
        """
        from bokeh.models import HTMLTemplateFormatter
        return HTMLTemplateFormatter(template="""
                <div style="background:<%=
                    (function color_from_val(){
                        return(color)
                        }()) %>;
                    color: white">
                <%= value %>
                </div>
            """)

    def well_intervals(self, well_name: str, cds: ColumnDataSource | None = None) -> dict:
        """
        Returns the intervals of one well, as used by add_strat_table() in log_plotter.py (one item per occurrence of
        each interval, see Intervals.get_intervals_dict()), where 'visible' follows the 'use' (Show) column of this
        table.

        :param well_name:
            str
        :param cds:
            ColumnDataSource
            The cds of this table. Default is self.cds
        :return:
            dict with 'well', 'name', 'top', 'base', 'level', 'color', 'source', 'visible' and 'note'
        """
        if cds is None:
            cds = self.cds
        _use = {_n: bool(_u) for _n, _u in zip(cds.data['name'], cds.data['use'])}
        _dict = self.intervals.get_intervals_dict(well_name)
        _dict['visible'] = [_use.get(_n, True) for _n in _dict['name']]
        return _dict

    @staticmethod
    def strat_table_columns(names: list) -> list:
        """
        Columns of the stratigraphy table of one well, drawn by add_strat_table() in log_plotter.py, with one row per
        occurrence of each interval. The Show, Stratigraphy, Level and Color columns are the same as in the working
        intervals table (see table_columns())

        :param names:
            list of str
            Interval names offered by the Stratigraphy drop down
        """
        from bokeh.models import (SelectEditor, StringEditor, StringFormatter, IntEditor, NumberEditor, TableColumn,
                                  CheckboxEditor)
        line_widths = ['1', '2', '3', '4', '5']
        line_styles = ['solid', 'dashed', 'dotted', 'dotdash', 'dashdot']
        return [
            TableColumn(field='visible', title='Show', editor=CheckboxEditor(), width=30),
            TableColumn(field='name', title='Stratigraphy', editor=SelectEditor(options=names),
                        formatter=StringFormatter(font_style='bold')),
            TableColumn(field='level', title='Level', editor=IntEditor(step=1), width=30),
            TableColumn(field='top', title='Top [m MD]', editor=NumberEditor()),
            TableColumn(field='base', title='Base [m MD]', editor=NumberEditor()),
            TableColumn(field='color', title='Color', editor=StringEditor(),
                        formatter=WorkingIntervalsTable.color_formatter()),
            TableColumn(field='line_style', title='Line style', editor=SelectEditor(options=line_styles)),
            TableColumn(field='line_width', title='Line width', editor=SelectEditor(options=line_widths), width=30),
            TableColumn(field='font_size', title='Font size', editor=StringEditor())
        ]

    def table_columns(self):
        """
        Creates the columns that the table should use
        :return:
        """
        from bokeh.models import (SelectEditor, StringEditor, StringFormatter, IntEditor, TableColumn, CheckboxEditor)

        formatter = self.color_formatter()
        table_columns = [
            TableColumn(field='use', title='Show',
                        editor=CheckboxEditor(),
                        width=30),
            TableColumn(field='name', title='Stratigraphy',
                        formatter=StringFormatter(font_style='bold')),
            TableColumn(field='level', title='Level',
                        editor=IntEditor(step=1),
                        width=30),
            TableColumn(field='wells', title='Wells'),
            TableColumn(field='color', title='Color',
                        editor=StringEditor(),
                        formatter=formatter)
        ]
        return table_columns

    def draw(self,
             cds: ColumnDataSource,
             verbose: bool = False
             ):
        """
        Returns a table and some buttons

        :param cds:
            ColumnDataSource
            Source for all working intervals
        :param verbose:
        :return:
        """
        from bokeh.models import DataTable, CheckboxGroup, Div

        active_intervals = ColumnDataSource(self.active_intervals_dict(cds))

        active_callback = CustomJS(
            args=dict(act_int=active_intervals),
            code="""
                const data_active = act_int.data;
                console.log('active_intervals has been updated');
                for (let j = 0; j < data_active['interval'].length; j++) {
                    console.log('   - Interval: ' + data_active['interval'][j] + ' is active? ' + data_active['active'][j]);
                }
            """
        )

        source_callback = CustomJS(
            args=dict(source=cds, act_int=active_intervals, cb=active_callback),
            code="""
                const data_table = source.data;
                var data_active = act_int.data;
                for (let i = 0; i < data_table['name'].length; i++) {
                    for (let j = 0; j < data_active['interval'].length; j++) {
                        if (data_table['name'][i] === data_active['interval'][j]) {
                            data_active['active'][j] = data_table['use'][i]
                            console.log('  Interval: ' + data_table['name'][i] + ' in well: ' + data_active['well'][j] + ' is active? ' + data_active['active'][j]);
                        }
                    }
                }
                act_int.data = data_active;
                // source.data = data_table;
                // cb.execute();
            """
        )

        cds.js_on_change('patching', source_callback)  # 'patching' is necessary. Don't know what it means

        title = Div(text =
                    """
                    <div style="font-size:12px; font-weight:600; margin-bottom:0px; text-align:center">
                        Working intervals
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

        return column(title, dt, sizing_mode='stretch_width')  # , use_wis


class AttributeDict(dict):
    """
    A dictionary whose items can also be accessed as attributes, e.g. d.name is the same as d['name']
    Dictionaries stored in it are converted to AttributeDicts, so that nested items also can be accessed as attributes,
    e.g. header.well_info.well.value
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, AttributeDict):
            value = AttributeDict(value)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        # dict.update() does not use __setitem__, so do it item by item
        for _key, _value in dict(*args, **kwargs).items():
            self[_key] = _value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __getattr__(self, name):
        # Only called when the normal attribute lookup fails. Raise an AttributeError, not a KeyError, for missing
        # items, so that hasattr() and copy.deepcopy() work
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name) from None


class Header(AttributeDict):
    """
    Class for well and log header information
    A Header object may contain all header information (also known as meta data) of a Well or a LogCurve object.
    The items may be accessed or modified either in the dictionary style, header['name'], or as an attribute,
    header.name. Every Header has the keys in defaults(), which are required by the import and export functions.

    Setting any item, other than the creation_date and the modification_date, updates the modification_date
    :param header:
        dict
        Dictionary containing meta information of a single Well or LogCurve object
    """
    @staticmethod
    def defaults() -> dict:
        """
        Returns the default items of a Header. Called for each new Header, so that the creation_date is the time the
        Header was created
        """
        return {
            'name': None,
            'well': None,
            'creation_info': info(),
            'creation_date': datetime.now().isoformat(),
            'orig_filename': None,
            'modification_date': None,
            'modification_history': '',
            'note': '',
            'log_type': None
        }

    def __init__(self, header: dict | None = None):
        # Set the defaults without updating the modification_date
        super().__init__()
        for _key, _value in self.defaults().items():
            dict.__setitem__(self, _key, _value)
        if header is not None:
            self.update(header)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if key not in ['creation_date', 'modification_date']:
            super().__setitem__('modification_date', datetime.now().isoformat())

    def __str__(self):
        """
        Return better readable string representation of Header object.
        """
        # keys = ['creation_date', 'modification_date', 'temp_gradient', 'temp_ref']
        keys = list(self.keys())
        try:
            i = max([len(k) for k in keys])
        except ValueError:
            # no keys
            return ''
        pattern = "%%%ds: %%s" % (i)
        head = [pattern % (k, self[k]) for k in keys]
        return "\n".join(head)

    def _repr_pretty_(self, p, cycle):
        p.text(str(self))


class LithoFluid:
    """
    Class containing the elastic properties, and the statistics describing it, for one single "litho fluid"
    (an element that describes a specific lithology with a specific fluid content)

    Vp, Vs and Rho can be given as functions to serve as input to a quasi 2D seismic model.
    They are then functions of an integer input "i" that parameterizes the elastic properties in the "lateral"
    direction
    """
    def __init__(self,
                 name: str | None = None,
                 vp: float | pint.Quantity | Callable[[int], pint.Quantity] | None = None,
                 vs: float | pint.Quantity | Callable[[int], pint.Quantity] | None = None,
                 rho: float | pint.Quantity | Callable[[int], pint.Quantity] | None = None,
                 vp_std_dev: float | pint.Quantity | None = None,
                 vs_std_dev: float | pint.Quantity | None = None,
                 rho_std_dev: float | pint.Quantity | None = None,
                 vp_vs_cc: float | pint.Quantity | None = None,
                 vp_rho_cc: float | pint.Quantity | None = None,
                 vs_rho_cc: float | pint.Quantity | None = None,
                 default: str | None = None
                 ):
        """

        :param name:
        :param vp:
            The sonic speed, pressure velocity, of the lithofluid
            It can be given as a function (FunctionType) which is useful when using a LithoFluid as input to a
            quasi 2D model to describe a velocity change in the lateral direction (Vp is parameterized by an index)
            E.G.
                vp(_i) = pint.Quantity(3000. + _i *5), 'm/s')
        :param vs:
        :param rho:
        :param vp_std_dev:
        :param vs_std_dev:
        :param rho_std_dev:
        :param vp_vs_cc:
        :param vp_rho_cc:
        :param vs_rho_cc:
        :param default:
        """

        self.name = name
        if isinstance(vp, Callable) or isinstance(vs, Callable) or isinstance(rho, Callable):
            self.type = 'quasi 2D'
        else:
            self.type = '1D'

        # Avoid integer input
        vp = float(vp) if isinstance(vp, int) else vp
        vs = float(vs) if isinstance(vs, int) else vs
        rho = float(rho) if isinstance(rho, int) else rho
        vp_std_dev = float(vp_std_dev) if isinstance(vp_std_dev, int) else vp_std_dev
        vs_std_dev = float(vs_std_dev) if isinstance(vs_std_dev, int) else vs_std_dev
        rho_std_dev = float(rho_std_dev) if isinstance(rho_std_dev, int) else rho_std_dev


        # Give default units and values (of shale) if not specified
        self.vp = Q_(vp, 'm/s') if isinstance(vp, float) else (Q_(3445, 'm/s') if vp is None else vp if isinstance(vp, Callable) else vp.to('m/s'))
        self.vs = Q_(vs, 'm/s') if isinstance(vs, float) else (Q_(1767, 'm/s') if vs is None else vs if isinstance(vs, Callable) else vs.to('m/s'))
        self.rho = Q_(rho, 'g/cm**3') if isinstance(rho, float) else (Q_(2.6, 'g/cm**3') if rho is None else rho if isinstance(rho, Callable) else rho.to('g/cm**3'))
        self.vp_std_dev = Q_(vp_std_dev, 'm/s') if isinstance(vp_std_dev, float) else (Q_(208, 'm/s') if vp_std_dev is None else vp_std_dev.to('m/s'))
        self.vs_std_dev = Q_(vs_std_dev, 'm/s') if isinstance(vs_std_dev, float) else (Q_(171, 'm/s') if vs_std_dev is None else vs_std_dev.to('m/s'))
        self.rho_std_dev= Q_(rho_std_dev, 'g/cm**3') if isinstance(rho_std_dev, float) else (Q_(0.036123123, 'g/cm**3') if rho_std_dev is None else rho_std_dev.to('g/cm**3'))
        self.vp_vs_cc = Q_(vp_vs_cc) if isinstance(vp_vs_cc, float) else (Q_(0.89) if vp_vs_cc is None else vp_vs_cc)
        self.vp_rho_cc = Q_(vp_rho_cc) if isinstance(vp_rho_cc, float) else (Q_(0.08) if vp_rho_cc is None else vp_rho_cc)
        self.vs_rho_cc = Q_(vs_rho_cc) if isinstance(vs_rho_cc, float) else (Q_(-0.07) if vs_rho_cc is None else vs_rho_cc)

        if default is not None:
            if default == 'shale':
                self.name = default
                self.vp = Q_(3445, 'm/s')
                self.vs = Q_(1767, 'm/s')
                self.rho = Q_(2.6, 'g/cm**3')
                self.vp_std_dev = Q_(208, 'm/s')
                self.vs_std_dev = Q_(171, 'm/s')
                self.rho_std_dev = Q_(0.036123123, 'g/cm**3')
                self.vp_vs_cc = Q_(0.89)
                self.vp_rho_cc = Q_(0.08)
                self.vs_rho_cc = Q_(-0.07)
            elif default == 'brine_sst':
                self.name = default
                self.vp = Q_(3675, 'm/s')
                self.vs = Q_(2086, 'm/s')
                self.rho = Q_(2.4, 'g/cm**3')
                self.vp_std_dev = Q_(260, 'm/s')
                self.vs_std_dev = Q_(188, 'm/s')
                self.rho_std_dev = Q_(0.092, 'g/cm**3')
                self.vp_vs_cc = Q_(0.92)
                self.vp_rho_cc = Q_(0.62)
                self.vs_rho_cc = Q_(0.65)
            elif default == 'oil_sst':
                self.name = default
                self.vp = Q_(3587, 'm/s')
                self.vs = Q_(2097, 'm/s')
                self.rho = Q_(2.3, 'g/cm**3')
                self.vp_std_dev = Q_(287, 'm/s')
                self.vs_std_dev = Q_(187, 'm/s')
                self.rho_std_dev = Q_(0.098, 'g/cm**3')
                self.vp_vs_cc = Q_(0.91)
                self.vp_rho_cc = Q_(0.58)
                self.vs_rho_cc = Q_(0.63)
            elif default == 'gas_sst':
                self.name = default
                self.vp = Q_(3535, 'm/s')
                self.vs = Q_(2127, 'm/s')
                self.rho = Q_(2.26, 'g/cm**3')
                self.vp_std_dev = Q_(307, 'm/s')
                self.vs_std_dev = Q_(181, 'm/s')
                self.rho_std_dev = Q_(0.12, 'g/cm**3')
                self.vp_vs_cc = Q_(0.89)
                self.vp_rho_cc = Q_(0.49)
                self.vs_rho_cc = Q_(0.58)
            else:
                raise IOError('default must be either "shale", "brine_sst", "oil_sst" or "gas_sst", not {}'.format(default))


    def to_sums_dict(self, index: int | None = None) -> dict:
        """
        Returns a dictionary which is compatible with the RokDoc "sums and average" file format
        :return:
        """
        if isinstance(self.vp, Callable):
            if index is None:
                index = 0
            return_dict = {'VpMean': self.vp(index).to('m/s').magnitude,
                           'VsMean': self.vs(index).to('m/s').magnitude,
                           'RhoMean': self.rho(index).to('g/cm**3').magnitude,
                           'VpStdDev': self.vp_std_dev.to('m/s').magnitude,
                           'VsStdDev': self.vs_std_dev.to('m/s').magnitude,
                           'RhoStdDev': self.rho_std_dev.to('g/cm**3').magnitude,
                           'VpVsCorrCoef': self.vp_vs_cc.magnitude,
                           'VpRhoCorrCoef': self.vp_rho_cc.magnitude,
                           'VsRhoCorrCoef': self.vs_rho_cc.magnitude}
        else:
            return_dict = {'VpMean': self.vp.to('m/s').magnitude,
                           'VsMean': self.vs.to('m/s').magnitude,
                           'RhoMean': self.rho.to('g/cm**3').magnitude,
                           'VpStdDev': self.vp_std_dev.to('m/s').magnitude,
                           'VsStdDev': self.vs_std_dev.to('m/s').magnitude,
                           'RhoStdDev': self.rho_std_dev.to('g/cm**3').magnitude,
                           'VpVsCorrCoef': self.vp_vs_cc.magnitude,
                           'VpRhoCorrCoef': self.vp_rho_cc.magnitude,
                           'VsRhoCorrCoef': self.vs_rho_cc.magnitude}
        return return_dict


    def from_excel(self, *args, **kwargs):
        """
        Deprecated, use from_RokDoc()
        """
        print_info('LithoFluid.from_excel() is renamed to from_RokDoc()', 'warning', logger)
        return self.from_RokDoc(*args, **kwargs)

    def from_RokDoc(self,
                    excel_file: str,
                    name: str,
                    avg_type: str | None = None):
        """
        Reads litho fluid properties from a RokDoc 'sums and averages' excel file, e.g. one written by
        StatsCalculation.save_rokdoc_output()
        :param excel_file:
        :param name:
        :param avg_type:
        :return:
        """
        from blixt_geo_py.io.io import read_sums_and_averages
        postfix = ''
        if avg_type is None:
            avg_type = 'mean'
        if avg_type == 'mean':
            postfix = 'Mean'
        elif avg_type == 'median':
            postfix = 'Median'
        elif avg_type == 'mode':
            postfix = 'Mode'
        else:
            raise IOError('avg_type can be either "mean", "median" or "mode", not {}'.format(avg_type))

        all_data = read_sums_and_averages(excel_file)

        self.name = name
        self.vp = Q_(all_data[name]['Vp'+postfix], 'm/s')
        self.vs = Q_(all_data[name]['Vs'+postfix], 'm/s')
        self.rho= Q_(all_data[name]['Rho'+postfix], 'g/cm**3')
        self.vp_std_dev = Q_(all_data[name]['VpStdDev'], 'm/s')
        self.vs_std_dev = Q_(all_data[name]['VsStdDev'], 'm/s')
        self.rho_std_dev= Q_(all_data[name]['RhoStdDev'], 'g/cm**3')
        self.vp_vs_cc = Q_(all_data[name]['VpVsCorrCoef'])
        self.vp_rho_cc = Q_(all_data[name]['VpRhoCorrCoef'])
        self.vs_rho_cc= Q_(all_data[name]['VsRhoCorrCoef'])

    @staticmethod
    def summary_name(wi_name: str, suffix: str | None = '', well: str | None = 'All') -> str:
        """
        Returns the default name of a litho fluid read by from_summary(), e.g. 'Sand F_sand' for all wells, and
        'WELL_A Sand F_sand' for one well, like the names in StatsCalculation.save_rokdoc_output()
        """
        name = '{}_{}'.format(wi_name, suffix) if suffix else wi_name
        return name if (well or 'All') == 'All' else '{} {}'.format(well, name)

    def from_summary(self,
                     file_name: str,
                     wi_name: str,
                     suffix: str | None = '',
                     well: str | None = 'All',
                     avg_type: str = 'mean',
                     name: str | None = None):
        """
        Reads litho fluid properties from an excel file written by StatsCalculation.save_summary(), for one interval,
        suffix and well. The correlation coefficients are taken from its 'correlations' sheet, and where these are
        lacking, the default values are kept, see analysis.calc_statistics.read_litho_fluid_stats()

        :param file_name:
            str
            full pathname of the excel file
        :param wi_name:
            str
            Name of the working interval
        :param suffix:
            str
            The suffix used for the working interval. Leave out if it had none
        :param well:
            str
            Name of the well, 'All' for all wells together, or e.g. 'Projected to 2000 m'
        :param avg_type:
            str
            'mean' or 'median'
        :param name:
            str
            Name of the litho fluid. By default, see summary_name()
        """
        from blixt_geo_py.analysis.calc_statistics import read_litho_fluid_stats
        kwargs, names_in_file = read_litho_fluid_stats(file_name, wi_name, suffix, well, avg_type)
        # Through __init__(), so that lacking correlations get the default values
        self.__init__(name=name or self.summary_name(*names_in_file), **kwargs)

    def plot(self,
             ax = None,
             label: str | None = None,
             color: str | None = None):
        """
        Plot this litho fluid in a AI vs Vp/Vs plot with its statistics
        :param ax:
            matplotlib axes
        :param label:
        :param color:
        :return:

        """
        import matplotlib.pyplot as plt
        import blixt_geo_py.analysis.avo_monte_carlo as havo
        from blixt_geo_py.plotting import helpers as uhelp
        from blixt_geo_py.plotting import crossplot as xp
        if label is None:
            label = self.name
        if color is None:
            color = 'b'
        if ax is None:
            fig, ax = plt.subplots()

        n_samps = 1000
        vp, vs, rho = havo.elastics_from_stats(self.to_sums_dict(), n_samps)

        x_data = vp * rho
        x_unit = 'g/cc m/s'
        y_data = vp / vs
        y_unit = '-'
        xtempl = {'full_name': 'AI', 'unit': x_unit}
        ytempl = {'full_name': 'Vp/Vs', 'unit': y_unit}


        _ = xp.plot(
            x_data,
            y_data,
            cdata=color,
            cbar=False,
            xtempl=xtempl,
            ytempl=ytempl,
            edge_color=False,
            ax=ax,
            label=label
        )
        uhelp.confidence_ellipse(x_data, y_data, ax, n_std=1.0, edgecolor='k')
        uhelp.confidence_ellipse(x_data, y_data, ax, n_std=2.0, edgecolor='k', linestyle='--')
        # Includes the labels of any litho fluids already plotted in this ax. A litho fluid may have no name
        if label:
            ax.legend()

    def to_model_layer(self,
                       name: str | None = None,
                       case: str | None = None,
                       color: str | None = None,
                       thickness: float | pint.Quantity = Q_(25., 'm')):
        from blixt_geo_py.core.models import Layer
        if name is None:
            name = self.name
        if isinstance(thickness, float):
            thickness = Q_(thickness, 'm')
        return Layer(name, case, color, thickness, self)

    def fluid_sub(self,
                  s_w1 = Q_(1.,''),
                  s_w2 = Q_(0.2, ''),
                  hc: dict | None = None,
                  mineral: dict | None = None,
                  brine: dict | None = None,
                  phi: pint.Quantity | None = None,
                  tag: str | None = None,
                  fluid_mix = 'Reuss',
                  verbose: bool = False):

        """
        Simplistic fluid substitution.
        Returns a new LithoFluid after fluid substitution.
        By default we assume an initial fluid of 100% brine, and a final fluid with 80% oil and 20% brine.

        :param s_w1:
            fraction
            Initial water saturation
        :param s_w2:
            fraction
            Final water saturation
        :param hc:
            dict
            Dictionary with density and bulk modulus of the hydrocarbons,
            By default the 'oil' of default_fluids in utils/definitions.py
        :param mineral:
            dict
            Dictionary with density and modulus of the (bulk) minerals (really a mixture of minerals),
            By default the 'quartz' of default_minerals in utils/definitions.py
        :param brine:
            dict
            Dictionary with density and bulk modulus of the brine,
            By default the 'brine' of default_fluids in utils/definitions.py
        :param phi:
            pint.Quantity
            Porosity
            By default it is calculated using the mass balance equation
        :param fluid_mix:
            str
            'Reuss' for uniform fluid mix, and 'Voigt' for patchy fluid mix
        :param verbose:
            bool

        :return:
            LithoFluid with fluid substituted results
            If the porosity is negative, a warning is given and no fluid substitution is done. The returned LithoFluid
            is then a copy of this one, with the same values and the same name, while the name otherwise gets the tag
        """
        from blixt_geo_py.rp.rp_core import gassmann_vel, por_from_mass_balance, k_from_v, k_dry
        from blixt_geo_py.utils.definitions import default_fluids, default_minerals

        if tag is None:
            tag = 'hc'
        name='{}_{}'.format(str(self.name), tag)

        if hc is None:
            hc = default_fluids['oil']
        if mineral is None:
            mineral = default_minerals['quartz']
        if brine is None:
            brine = default_fluids['brine']

        # Bulk modulus of fluid 1 [2]  in [GPa]
        if fluid_mix == 'Reuss':
            k_f1 = (s_w1.to('dimensionless').magnitude / brine['k'].to('GPa').magnitude +
                    (1. - s_w1.to('dimensionless').magnitude) / hc['k'].to('GPa').magnitude )**(-1)
            k_f2 = (s_w2.to('dimensionless').magnitude / brine['k'].to('GPa').magnitude +
                    (1. - s_w2.to('dimensionless').magnitude) / hc['k'].to('GPa').magnitude )**(-1)
        else:  # for patchy (Voigt) fluid mix
            k_f1 = (s_w1.to('dimensionless').magnitude * brine['k'].to('GPa').magnitude +
                    (1. - s_w1.to('dimensionless').magnitude) * hc['k'].to('GPa').magnitude)
            k_f2 = (s_w2.to('dimensionless').magnitude * brine['k'].to('GPa').magnitude +
                    (1. - s_w2.to('dimensionless').magnitude) * hc['k'].to('GPa').magnitude)

        # Density of fluid 1 [2] in [g/cm3]
        rho_f1 = (s_w1.to('dimensionless').magnitude * brine['rho'].to('G/cc').magnitude +
                  (1. - s_w1.to('dimensionless').magnitude) * hc['rho'].to('G/cc').magnitude)
        rho_f2 = (s_w2.to('dimensionless').magnitude * brine['rho'].to('G/cc').magnitude +
                (1. - s_w2.to('dimensionless').magnitude) * hc['rho'].to('G/cc').magnitude)

        estimated = False
        if phi is None:
            estimated = True
            phi = Q_(por_from_mass_balance(
                self.rho.to('G/cc').magnitude,
                mineral['rho'].to('G/cc').magnitude,
                rho_f1), '')

        if np.any(phi.to('dimensionless').magnitude < 0.):
            if estimated:
                reason = 'The porosity estimated with the mass balance equation is negative ({}). This happens when ' \
                         'the litho fluid (density {}) is denser than the mineral (density {} G/cc).'.format(
                    phi.to('dimensionless').magnitude, self.rho, mineral['rho'].to('G/cc').magnitude)
            else:
                reason = 'The given porosity is negative ({}).'.format(phi.to('dimensionless').magnitude)
            print_info('No fluid substitution of {} is done. {} A negative porosity gives wrong results, which can '
                       'still look believable, e.g. a density that increases when brine is replaced by gas.'.format(
                self.name, reason), 'warning', logger)
            return deepcopy(self)

        _k_dry =  k_dry(
            k_from_v(self.vp.to('km/s').magnitude,
                     self.vs.to('km/s').magnitude,
                     self.rho.to('G/cc').magnitude),
            mineral['k'].to('GPa').magnitude,
            k_f1,
            phi.to('dimensionless').magnitude
        )

        if verbose:
            print('Litho-fluid Fluid substitution: {} - {}:'.format(self.name, name))
            print('  From inital to final Sw: {} - {}'.format(s_w1.magnitude, s_w2.magnitude))
            print('  Inital to final fluid density: {} - {}'.format(rho_f1, rho_f2))
            if estimated:
                print('  Porosity is estimated to ', phi)
            else:
                print('  Porosity is given ', phi)

            print('  K_dry: {}\n  K_dry / K_min: {}'.format(_k_dry, _k_dry/mineral['k'].to('GPa').magnitude))

        _vp, _vs, _rho, _k_2 = gassmann_vel(
            self.vp.to('m/s').magnitude,
            self.vs.to('m/s').magnitude,
            self.rho.to('G/cc').magnitude,
            k_f1,
            rho_f1,
            k_f2,
            rho_f2,
            mineral['k'].to('GPa').magnitude,
            phi.to('dimensionless').magnitude)

        if verbose:
            print('  Vp: {} - {}'.format(self.vp.to('m/s').magnitude, _vp))
            print('  Vs: {} - {}'.format(self.vs.to('m/s').magnitude, _vs))
            print('  Rho: {} - {}'.format(self.rho.to('G/cc').magnitude, _rho))

        return LithoFluid(
            name=name,
            vp=_vp, vs=_vs, rho=_rho
        )

class LithoFluids:
    """
    Class containing the properties of the different litho fluids that can be modelled
    """
    def __init__(self,
                 litho_fluids: list | None = None
                 ):
        if litho_fluids is None:
            litho_fluids = []
        self._litho_fluids = litho_fluids

    @property
    def litho_fluids(self):
        return self._litho_fluids

    @litho_fluids.setter
    def litho_fluids(self, value: list):
        self._litho_fluids = value

    def __add__(self, other: LithoFluid):
        self._litho_fluids.append(other)

    def __len__(self):
        return len(self.litho_fluids)

    def __getitem__(self, item):
        for _lf in self.litho_fluids:
            if _lf.name is None:
                continue
            if _lf.name.lower() == item.lower():
                return _lf
        print_info('No litho fluid named {} is found'.format(item), 'warning', logger)
        return None

    def from_excel(self, *args, **kwargs):
        """
        Deprecated, use from_RokDoc()
        """
        print_info('LithoFluids.from_excel() is renamed to from_RokDoc()', 'warning', logger)
        return self.from_RokDoc(*args, **kwargs)

    def from_RokDoc(self,
                    excel_file: str,
                    avg_type: str | None = None):
        """
        Reads litho fluid properties from a RokDoc 'sums and averages' excel file, e.g. one written by
        StatsCalculation.save_rokdoc_output(), and adds them to the list of LithoFluids
        :param excel_file:
        :param avg_type:
        :return:
        """
        from blixt_geo_py.io.io import read_sums_and_averages
        postfix = ''
        if avg_type is None:
            avg_type = 'mean'
        if avg_type == 'mean':
            postfix = 'Mean'
        elif avg_type == 'median':
            postfix = 'Median'
        elif avg_type == 'mode':
            postfix = 'Mode'
        else:
            raise IOError('avg_type can be either "mean", "median" or "mode", not {}'.format(avg_type))

        all_data = read_sums_and_averages(excel_file)

        all_litho_fluids = []
        for _name in list(all_data.keys()):
            all_litho_fluids.append(
                LithoFluid(
                    name=_name,
                    vp=Q_(all_data[_name]['Vp'+postfix], 'm/s'),
                    vs=Q_(all_data[_name]['Vs'+postfix], 'm/s'),
                    rho=Q_(all_data[_name]['Rho'+postfix], 'g/cm**3'),
                    vp_std_dev=Q_(all_data[_name]['VpStdDev'], 'm/s'),
                    vs_std_dev=Q_(all_data[_name]['VsStdDev'], 'm/s'),
                    rho_std_dev=Q_(all_data[_name]['RhoStdDev'], 'g/cm**3'),
                    vp_vs_cc=Q_(all_data[_name]['VpVsCorrCoef']),
                    vp_rho_cc=Q_(all_data[_name]['VpRhoCorrCoef']),
                    vs_rho_cc=Q_(all_data[_name]['VsRhoCorrCoef'])
                )
            )
            self.litho_fluids = all_litho_fluids

    def from_summary(self,
                     file_name: str,
                     selection: tuple | list,
                     avg_type: str = 'mean',
                     names: list | None = None):
        """
        Reads litho fluid properties from an excel file written by StatsCalculation.save_summary(), one litho fluid for
        each (interval, suffix, well) in selection, see LithoFluid.from_summary(). They replace the current list of
        LithoFluids, like from_RokDoc() does

        :param file_name:
            str
            full pathname of the excel file
        :param selection:
            (interval, suffix, well) tuple, or a list of these, e.g.
                [('Sand F', 'sand', 'All'), ('Sand F', 'shale', 'All'), ('Sand E', '', 'WELL_A')]
            The suffix may be '' or None if the interval had none, and the well None for 'All'
        :param avg_type:
            str
            'mean' or 'median'
        :param names:
            list of str, one per item in selection
            Names of the litho fluids. By default, see LithoFluid.summary_name()
        """
        if isinstance(selection, tuple):
            selection = [selection]
        for _item in selection:
            if not isinstance(_item, (tuple, list)) or len(_item) != 3:
                raise TypeError('Each item in selection must be an (interval, suffix, well) tuple, not {!r}'.format(
                    _item))
        if names is None:
            names = [None] * len(selection)
        if len(names) != len(selection):
            raise ValueError('The number of names, {}, must be same as the number of selections, {}'.format(
                len(names), len(selection)))
        litho_fluids = []
        for (_wi_name, _suffix, _well), _name in zip(selection, names):
            _lf = LithoFluid()
            _lf.from_summary(file_name, _wi_name, _suffix, _well, avg_type, _name)
            litho_fluids.append(_lf)
        # LithoFluids finds a litho fluid by its name, regardless of case
        _names = [_lf.name.lower() for _lf in litho_fluids]
        repeated = sorted({_lf.name for _lf in litho_fluids if _names.count(_lf.name.lower()) > 1})
        if len(repeated) > 0:
            raise ValueError('The litho fluid names {} are repeated, give each a different name with "names"'.format(
                ', '.join(repeated)))
        self.litho_fluids = litho_fluids

    def save_rokdoc_output(self,
                           file_name: str,
                           mode: str = 'append',
                           avg_type: str = 'mean'):
        """
        Writes all litho fluids to a RokDoc compatible Sums and Averages excel file, one line per litho fluid, which
        from_RokDoc() can read back.
        Vp, Vs and Rho are written to the 'Mean' columns (G, H & I) by default, and the standard deviations and
        correlation coefficients to their columns. Values that are NaN, and all other columns, get the null
        value -999.25.
        Note that a LithoFluid created without standard deviations or correlation coefficients holds default values
        for these, which are then written too.
        A quasi 2D litho fluid, where Vp, Vs or Rho are functions, is written with the values of its first trace

        :param file_name:
            str
            full pathname of the excel file. A '.xls' file name is changed to '.xlsx'
        :param mode:
            str
            'append' adds the lines to an existing file, or creates it.
            'overwrite' replaces any existing file
        :param avg_type:
            str
            'mean', 'median' or 'mode': the columns that Vp, Vs and Rho are written to
        """
        from blixt_geo_py.io.io import read_sums_and_averages, rokdoc_columns, write_sums_and_averages
        if mode not in ['append', 'overwrite']:
            raise ValueError('mode can be either "append" or "overwrite", not {}'.format(mode))
        postfixes = {'mean': 'Mean', 'median': 'Median', 'mode': 'Mode'}
        if avg_type not in postfixes:
            raise ValueError('avg_type can be either "mean", "median" or "mode", not {}'.format(avg_type))
        postfix = postfixes[avg_type]
        unnamed = [str(_i) for _i, _lf in enumerate(self.litho_fluids) if not _lf.name]
        if len(unnamed) > 0:
            raise ValueError('The litho fluids number {} have no name, which a RokDoc file needs'.format(
                ', '.join(unnamed)))
        # write_sums_and_averages() does the same
        if file_name.split('.')[-1] == 'xls':
            file_name += 'x'

        existing = []
        if os.path.isfile(file_name):
            if mode == 'overwrite':
                os.remove(file_name)
            else:
                existing = [_n.lower() for _n in read_sums_and_averages(file_name)]
        names = [_lf.name.lower() for _lf in self.litho_fluids]
        repeated = sorted({_lf.name for _lf in self.litho_fluids
                           if _lf.name.lower() in existing or names.count(_lf.name.lower()) > 1})
        if len(repeated) > 0:
            # from_RokDoc() only keeps the last line of each name
            print_info('The litho fluids {} occur more than once in {}'.format(', '.join(repeated), file_name),
                       'warning', logger)

        for _lf in self.litho_fluids:
            if _lf.type == 'quasi 2D':
                print_info('{} is a quasi 2D litho fluid, only the values of its first trace are written to {}'.format(
                    _lf.name, file_name), 'warning', logger)
            sums = _lf.to_sums_dict(index=0)
            values = {'Name': _lf.name, 'Well': 'NONE', 'ZType': 'MD', 'PorosityType': 'NONE',
                      'ShaleVolumeInclusionShape': 'None', 'ShaleVolumeAspectRatio': 0.0, 'Classification': 'NONE',
                      'LogsUsed': 'NONE', 'DateAdded': datetime.now()}
            for _x in ['Vp', 'Vs', 'Rho']:
                values['{}{}'.format(_x, postfix)] = sums['{}Mean'.format(_x)]
                values['{}StdDev'.format(_x)] = sums['{}StdDev'.format(_x)]
            for _key in ['VpVsCorrCoef', 'VpRhoCorrCoef', 'VsRhoCorrCoef']:
                values[_key] = sums[_key]
            write_sums_and_averages(file_name, [float(values[_c]) if isinstance(values.get(_c), np.floating)
                                                else values.get(_c, -999.25) for _c in rokdoc_columns])


class LithoFluidsTable:
    """
    Returns a table of "litho-fluids" that are useful for populating a model
    """
    def __init__(self,
                 litho_fluids: LithoFluids | None = None,
                 title: str | None = 'Litho-fluids',
                 advanced: bool = True,
                 width: int | None = None,
                 height: int | None = None):
        """

        :param litho_fluids:
            LithoFluids object
        :param width:
            int
        """
        self.title = title
        if width is None:
            width = 700
        self.width = width
        if height is None:
            height = 135
        self.height = height
        if litho_fluids is None:
            litho_fluids = LithoFluids()
        self.litho_fluids = litho_fluids
        if advanced:
            self.keys = ['name', 'vp', 'vs', 'rho',
                         'vp_std_dev', 'vs_std_dev', 'rho_std_dev',
                         'vp_vs_cc', 'vp_rho_cc', 'vs_rho_cc']
        else:
            self.keys = ['name', 'vp', 'vs', 'rho']
        self.advanced = advanced
        self.extract_index = 0

    @property
    def cds(self) -> ColumnDataSource:
        _dict = {_x:[] for _x in self.keys}
        for _litho_fluid in self.litho_fluids.litho_fluids:
            for _key in self.keys:
                if _key == 'name':
                    _dict['name'].append(_litho_fluid.name)
                else:
                    if isinstance(_litho_fluid.__dict__[_key], Callable):
                        _dict[_key].append(_litho_fluid.__dict__[_key](self.extract_index).magnitude)
                    else:
                        _dict[_key].append(_litho_fluid.__dict__[_key].magnitude)
        return ColumnDataSource(_dict)

    @property
    def litho_fluid_names(self):
        _litho_fluid_names = []
        for _litho_fluid in self.litho_fluids.litho_fluids:
            _this_name = _litho_fluid.name
            if _this_name not in _litho_fluid_names:
                _litho_fluid_names.append(_this_name)
        return _litho_fluid_names

    def table_columns(self):
        from bokeh.models import (NumberEditor, NumberFormatter, StringEditor, TableColumn, StringFormatter)

        # HTML template to mark cells with functions. Uses the color_flag field
        template = """
            <div style="<%= color_flag %>">
                <%= value %>
            </div>
        """

        column_names = [_s.capitalize().replace('_', ' ') for _s in self.keys]
        table_columns = []
        for i, column_key in enumerate(self.keys):
            if column_key == 'name':
                _editor = StringEditor()
                _formatter = StringFormatter(font_style='bold')
            else:
                _editor = NumberEditor()
                _formatter = NumberFormatter(format='0.0[0]')
            table_columns.append(
                TableColumn(
                    field=column_key,
                    title=column_names[i],
                    editor=_editor,
                    formatter=_formatter

                )
            )

        return table_columns

    def draw(self,
             cds: ColumnDataSource):
        from bokeh.models import DataTable, Button, Div
        from blixt_geo_py.analysis.fluid_substitution import InteractiveFluidSub

        def add_row_function():
            if len(cds.selected.indices) > 0:
                _index = max(cds.selected.indices) + 1
            else:
                _index = 0
            lf = LithoFluid(default='brine_sst')
            lf.name = 'brine sst'
            new_data = {_key: list(_column) for _key, _column in cds.data.items()}
            for _key in list(new_data.keys()):
                new_data[_key].insert(_index, lf.name if _key == 'name' else lf.__dict__[_key].magnitude)
            # update_table_function() matches the rows with the litho fluids by their position
            _litho_fluids = list(self.litho_fluids.litho_fluids)
            _litho_fluids.insert(_index, lf)
            self.litho_fluids.litho_fluids = _litho_fluids
            cds.data = new_data

        def delete_row_function():
            selected_index = cds.selected.indices
            new_data = {_x:[] for _x in self.keys}
            for _i in range(len(cds.data['name'])):
                if _i  in selected_index:
                    continue
                for _x in self.keys:
                    new_data[_x].append(cds.data[_x][_i])
            # update_table_function() matches the rows with the litho fluids by their position
            self.litho_fluids.litho_fluids = [_lf for _i, _lf in enumerate(self.litho_fluids.litho_fluids)
                                              if _i not in selected_index]
            cds.selected.indices = []
            cds.data = new_data

        def update_table_function():
            new_data = dict(cds.data)
            _litho_fluids = []
            for _i in range(len(new_data['name'])):
                # print(' - Iteration: {} of {}'.format( _i, len(new_data['name'])))
                _dict = {}
                if self.advanced:
                    keys = ['vp', 'vs', 'rho', 'vp_std_dev', 'vs_std_dev', 'rho_std_dev', 'vp_vs_cc', 'vp_rho_cc', 'vs_rho_cc']
                    units = ['m/s', 'm/s', 'gram/cm^3', 'm/s', 'm/s', 'gram/cm^3', '', '', '']
                else:
                    keys = ['vp', 'vs', 'rho']
                    units = ['m/s', 'm/s', 'gram/cm^3']
                if _i < len(self.litho_fluids): # Within the number of original LFs in self.litho_fluids
                    # Check if there are any parameters that are functions
                    for _key, _unit in zip(keys, units):
                        old_param = self.litho_fluids.litho_fluids[_i].__dict__[_key]
                        if isinstance(old_param, Callable):
                            # When it is a function, don't update the litho-fluid
                            print('Litho-fluid parameter {} on row {} is a function. No update'.format(
                                _key, _i))
                            _dict[_key] = old_param
                            new_data[_key][_i] = old_param(self.extract_index).magnitude
                        else:
                            # When the old_param is a constant, replace it with the value extracted from the table
                            _dict[_key] = Q_(new_data[_key][_i], _unit)
                else:  # Outside the boundary of the original set of lithofluids
                    _dict = {_key: Q_(new_data[_key][_i], _unit) for _key, _unit in zip(keys, units)}

                this_litho_fluid = LithoFluid(name=new_data['name'][_i], **_dict)
                _litho_fluids.append(this_litho_fluid)

            self.litho_fluids.litho_fluids = _litho_fluids

            cds.data = new_data

        def save_function():
            from blixt_geo_py.io.io import write_sums_and_averages

            file_name = save_file()
            # print(list(cds.data.keys()))
            # ['name', 'vp', 'vs', 'rho', 'vp_std_dev', 'vs_std_dev', 'rho_std_dev', 'vp_vs_cc', 'vp_rho_cc', 'vs_rho_cc']
            for _i, _name in enumerate(cds.data['name']):
                write_sums_and_averages(file_name,
                                        [_name,
                                         'Litho-fluids table',
                                         'MD',
                                         -999.25, -999.25, -999.25,
                                         cds.data['vp'][_i],
                                         cds.data['vs'][_i],
                                         cds.data['rho'][_i],
                                         cds.data['vp'][_i],
                                         cds.data['vs'][_i],
                                         cds.data['rho'][_i],
                                         cds.data['vp'][_i],
                                         cds.data['vs'][_i],
                                         cds.data['rho'][_i],
                                         'NONE',
                                         -999.25, -999.25, -999.25, -999.25, -999.25,
                                         -999.25, -999.25, -999.25, -999.25, -999.25,
                                         -999.25, -999.25, -999.25,
                                         cds.data['vp_std_dev'][_i] if 'vp_std_dev' in list(cds.data.keys()) else -999.25,
                                         cds.data['vs_std_dev'][_i] if 'vs_std_dev' in list(cds.data.keys()) else -999.25,
                                         cds.data['rho_std_dev'][_i] if 'rho_std_dev' in list(cds.data.keys()) else -999.25,
                                         -999.25, -999.25, -999.25,
                                         cds.data['vp_vs_cc'][_i] if 'vp_vs_cc' in list(cds.data.keys()) else -999.25,
                                         cds.data['vp_rho_cc'][_i] if 'vp_rho_cc' in list(cds.data.keys()) else -999.25,
                                         cds.data['vs_rho_cc'][_i] if 'vs_rho_cc' in list(cds.data.keys()) else -999.25,
                                         -999.25, -999.25, -999.25, -999.25, -999.25,
                                         -999.25, -999.25, -999.25, -999.25, -999.25,
                                         -999.25, -999.25, -999.25,
                                         'None',
                                         0.0,
                                         '',
                                         '',
                                        datetime.now()]
                                        )

        title = Div(text =
                    """
                    <div style="font-size:12px; font-weight:600; margin-bottom:0px; text-align:center">
                    """ + self.title +  """
                    </div>
               """)

        dt = DataTable(
            source=cds,
            columns=self.table_columns(),
            editable=True,
            width=self.width,
            height=self.height,
            index_position = -1,
            index_header = 'index'
        )

        add_row = Button(label='Add row', button_type='success')
        add_row.on_click(add_row_function)

        delete_row = Button(label='Delete selected rows', button_type='success')
        delete_row.on_click(delete_row_function)

        update_table = Button(label='Update', button_type='success')
        update_table.on_click(update_table_function)

        save = Button(label='Save', button_type='success')
        save.on_click(save_function)

        fluid_sub, fluid_sub_dialog = InteractiveFluidSub(cds, self.litho_fluids, update_table_function).draw()

        controls = row(add_row, delete_row, update_table, save, fluid_sub)
        controls.elements = [fluid_sub_dialog]
        return column(title, dt, sizing_mode='stretch_width'), controls
        # return column(title, dt, sizing_mode='stretch_width'), add_row, delete_row, update_table


def cutoffs_string(cutoffs_list):
    msk_str = ''
    for key in cutoffs_list:
        msk_str += '{}: {} [{}]'.format(
            key.param, key.operator, ', '.join([str(m) for m in key.limit])) if \
            isinstance(key.limit, list) else \
            '{}: {} {}, '.format(
                key.param, key.operator, key.limit)
    if (len(msk_str) > 2) and (msk_str[-2:] == ', '):
        msk_str = msk_str.rstrip(', ')
    return msk_str


def templates_from_table(table: pd.DataFrame | dict, well_style=False) -> dict:
    """
    Returns a dictionary of logtype: template_dict
    :param table:
        pandas.DataFrame
        E.G.
            table = pd.read_excel(filename, header=1, sheet_name='Templates', engine='openpyxl')
    :param well_style:
        bool
        If true, read the style settings for the wells, and not for the logs
    :return:
        dict
    """
    return_dict = {}
    if well_style:
        for i, ans in enumerate(table['Given well name']):
            if not isinstance(ans, str):
                continue
            _ans = ans.upper().strip()
            return_dict[_ans] = {}
            return_dict[_ans]['full_name'] = _ans
            return_dict[_ans]['name'] = _ans
            return_dict[_ans]['well'] = _ans
            return_dict[_ans]['fill_color'] = None if isnan(table['Color'][i]) else table['Color'][i]
            return_dict[_ans]['marker'] = None if isnan(table['Symbol'][i]) else table['Symbol'][i]
        return return_dict

    for i, ans in enumerate(table['Log type']):
        if not isinstance(ans, str):
            continue
        return_dict[ans] = {}
        return_dict[ans]['full_name'] = ans
        return_dict[ans]['units'] = None if isnan(table['unit'][i]) else table['unit'][i]
        return_dict[ans]['min'] = None if isnan(table['min'][i]) else table['min'][i]
        return_dict[ans]['max'] = None if isnan(table['max'][i]) else table['max'][i]
        return_dict[ans]['center'] = None if isnan(table['center'][i]) else table['center'][i]
        return_dict[ans]['colormap'] = None if isnan(table['colormap'][i]) else table['colormap'][i]
        return_dict[ans]['bounds'] = None if isnan(table['bounds'][i]) else table['bounds'][i]
        if 'scale' in table:
            return_dict[ans]['scale'] = None if isnan(table['scale'][i]) else table['scale'][i]
        return_dict[ans]['line_color'] = None if isnan(table['line color'][i]) else table['line color'][i]
        return_dict[ans]['line_style'] = None if isnan(table['line style'][i]) else table['line style'][i]
        return_dict[ans]['line_width'] = None if isnan(table['line width'][i]) else table['line width'][i]
        return_dict[ans]['marker'] = None if isnan(table['marker'][i]) else table['marker'][i]
    return return_dict


def print_function(my_object):
    keys = list(my_object.__dict__.keys())
    try:
        i = max([len(k) for k in keys])
    except ValueError:
        # no keys
        return ''
    pattern = "%%%ds: %%s" % i
    head = [pattern % (k, str(my_object.__dict__[k])) for k in keys]
    return "\n".join(head)


def get_level_from_name(_name: str, source: str | None = None) -> int:
    if source is None:
        source = 'sodir'  # Norwegian "Sokkel direktoratet"
    this_level = 2
    if source == 'sodir':
        # Try to extract level based on name of interval
        if ' gp' in _name.lower():
            this_level = 0
        elif ' fm' in _name.lower():
            this_level = 1
    return this_level


def save_file(filetypes=None):
    from tkinter import Tk
    from tkinter.filedialog import asksaveasfilename

    if filetypes is None:
        filetypes=(("Excel file", "*.xlsx"), ("All files", "*.*"))

    root = Tk()
    root.attributes('-topmost', True)
    root.withdraw()
    file_name = asksaveasfilename(filetypes=filetypes, confirmoverwrite=False)
    return file_name
