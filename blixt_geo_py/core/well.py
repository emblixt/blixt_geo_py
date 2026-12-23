# -*- coding: utf-8 -*-
"""
Module for handling wells
The goal is to have one Well object, which contains "all" the well specific
information (with a minimum required set), and a LogCurve object for each
log.

A well can only have one trajectory

It should be possible to save a Well object as a las or json file.
It should be possible to add and remove logs from a Well object
It should be possible to do fluid replacement etc. on logs
Use inspiration from RokDoc how to classify the different logs
:copyright:
:license:
    GNU Lesser General Public License, Version 3
    (https://www.gnu.org/copyleft/lesser.html)
"""

import logging
import os
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pint
from matplotlib.font_manager import FontProperties
from scipy.constants import degree
from scipy.interpolate import interp1d


from blixt_geo_py.core.core import Cutoffs, LithoFluid, LithoFluids
from blixt_geo_py.core.log_curve import LogCurve, Depth
from blixt_geo_py.utils.utils import print_info
import blixt_geo_py.utils.masks as msks
from blixt_geo_py import ureg, Q_

# global variables
supported_version = {2.0, 3.0}
logger = logging.getLogger(__name__)

# The log types a trajectory built from the logs of a well is made from, besides the 'md' log
_TRAJECTORY_LOG_TYPES = ('MD', 'TVD', 'Inclination', 'INC')


def _is_length_unit(unit: str | None) -> bool:
    """ True if unit (as given in a las file, e.g. 'M' or 'F') is a length unit, like m or ft """
    from blixt_geo_py.core.log_curve import fix_units_for_pint
    if not unit:
        return False
    try:
        return ureg.Unit(fix_units_for_pint(unit)).dimensionality == ureg.Unit('m').dimensionality
    except Exception:  # pint raises several kinds of errors for unknown units
        return False


_JSON_FORMAT = 'blixt_geo_py.Well'
_JSON_VERSION = 1


def _to_json(obj):
    """
    Returns obj in a form that json can write. pint Quantities become {'__quantity__': magnitude, 'units': units},
    numpy arrays become lists, and NaN and infinite values become None (null)
    """
    from blixt_geo_py.core.core import Template
    if isinstance(obj, pint.Quantity):
        return {'__quantity__': _to_json(obj.magnitude), 'units': '{:D}'.format(obj.units)}
    if isinstance(obj, dict):
        return {str(_key): _to_json(_value) for _key, _value in obj.items()}
    if isinstance(obj, Template):
        return _to_json(vars(obj))
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_json(_value) for _value in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _from_json(obj):
    """ The reverse of _to_json(). A list of magnitudes becomes a float array, where None is NaN """
    if isinstance(obj, dict):
        if '__quantity__' in obj:
            magnitude = obj['__quantity__']
            if isinstance(magnitude, list):
                magnitude = np.array(magnitude, dtype=float)
            elif magnitude is None:
                magnitude = np.nan
            return Q_(magnitude, obj['units'])
        return {_key: _from_json(_value) for _key, _value in obj.items()}
    if isinstance(obj, list):
        return [_from_json(_value) for _value in obj]
    return obj


def _header_from_json(header_dict: dict):
    """ Creates a Header, with the modification date as it was saved """
    from blixt_geo_py.core.core import Header
    header = Header(_from_json(header_dict))
    dict.__setitem__(header, 'modification_date', header_dict.get('modification_date'))
    return header


def _merge_md_logs(old: LogCurve, new: LogCurve) -> LogCurve:
    """
    Returns the 'md' log of a well that has the two 'md' logs old and new (e.g. from two las files).
    If the depth range of one contains the other, that one is returned (old if they are equal).
    Otherwise, a new 'md' log is returned that has the depths of both (in m), so that it covers both ranges
    """
    if (old.top <= new.top) and (old.base >= new.base):
        return old
    if (new.top <= old.top) and (new.base >= old.base):
        return new
    _md = np.union1d(old.depth.depth.to('m').magnitude, new.depth.depth.to('m').magnitude)
    _md = _md[~np.isnan(_md)]
    depth = Depth(Q_(_md, 'm'), depth_type='md')
    return LogCurve(
        'md', depth.depth, depth, 'MD', old.well,
        style=dict(full_name='Measured depth', name='md', units='m'),
        header={'orig_filename': old.header.orig_filename,
                'note': 'MD log merged from {} and {}'.format(old.header.orig_filename, new.header.orig_filename)})


def check_depth_type(input_lc: LogCurve, depth_type: str = 'md') -> bool:
    """

    :param input_lc:
    :param depth_type:
        str
        'md', 'tvd', 'owt', or 'twt'

    :return:
        bool
    """
    return input_lc.depth_type == depth_type

class WellTrajectory:
    """
    Handles the trajectory of a well.
    The common, and necessary, dimension is measured depth; MD
    Other dimensions, like true vertical depth (TVD), inclination (INC), burial depth (tvd_ml), will follow
    """
    def __init__(self,
                 md: pint.Quantity,
                 tvd_kb:  LogCurve | None = None,
                 inc: LogCurve | None = None,
                 verbose: bool = False):
        """

        :param md:
            pint.Quantity
            An array of measured depth along the well with units
            TIPS: Use the get_md_log() method of Well which returns the longest md log as a LogCurve.
            E.G.
            > md = well.get_md_log()
            > wt = WellTrajectory(md=md.data, ...)
        :param tvd_kb:
            LogCurve
            LogCurve object with true vertical depth relative to Kelly Bushing TVD data as a function of MD
            So in a vertical well tvd_kb is equal to MD
        :param inc:
            LogCurve
            The inclination of a well trajectory is typically defined as the angle between the wellbore and a
            vertical line (parallel to Earth's gravity) at a specific point along the well path. This angle is
            measured in degrees, with:
                0° meaning the well is vertical (straight down),
                90° meaning the well is horizontal (parallel to the surface),
                Angles greater than 90° indicating "drilling up" rather than down.

        """
        # from blixt_geo_py.core.log_curve_new import _interpolate
        self._md = md.to('meter')
        self.verbose = verbose

        # TVD data are quite safe to extrapolate
        self._tvd_kb = self.set_param(tvd_kb, 'meter', 'extrapolate')

        # Inclination can not be extrapolated
        self._inc = self.set_param(inc, 'degree', None)

    def set_param(self,
                  input_log: LogCurve | None,
                  units: str | None,
                  fill_value: str | None) -> pint.Quantity | None:
        """
        Interpolates the input log to match the MD of the WellTrajectory

        :param input_log:
            LogCurve
            LogCurve with data as a function of MD that should be attached as a property of the WellTrajectory
        :param units:
            str
            Valid Pint name of a unit we want the property to be given in
        :param fill_value:
            str
            Parameter sent further to _interpolate which decides how to handle data outside the bound of the
            input LogCurve
        :return:
        """
        from blixt_geo_py.core.log_curve import _interpolate

        if input_log is None:
            return None

        # The input log must be given as a function of MD
        if input_log.depth_type != 'md':
            print_info('{} is given in {}, not in MD, and can not be added to the well trajectory'.format(
                input_log.name, input_log.depth_type), 'warning', logger)
            return None
        # Convert copies of the data, the input log is not changed
        try:
            old_y = input_log.data.to(units).magnitude
        except pint.DimensionalityError:
            print_info('{} is given in {}, which can not be converted to {}. It is not added to the well '
                       'trajectory'.format(input_log.name, input_log.units, units), 'warning', logger)
            return None
        new_x = self._md.to('m').magnitude
        old_x = input_log.depth.depth.to('m').magnitude
        new_y = _interpolate(old_x, old_y, new_x, fill_value=fill_value)

        if self.verbose:
            fig, ax = plt.subplots()
            ax.plot(old_x, old_y, 'k--')
            ax.plot(new_x, new_y, 'r')
            plt.show()

        return Q_(new_y, units)

    @property
    def md(self):
        return self._md

    @property
    def tvd_kb(self):
        return self._tvd_kb

    @tvd_kb.setter
    def tvd_kb(self, value: LogCurve):
        # TVD data are quite safe to extrapolate
        self._tvd_kb = self.set_param(value, 'meter', 'extrapolate')

    @property
    def inc(self):
        return self._inc

    @inc.setter
    def inc(self, value: LogCurve):
        self._inc = self.set_param(value, 'degree', None)

    def tvd_ml(self, kelly_busing: pint.Quantity, water_depth:pint.Quantity) -> pint.Quantity | None:
        """
        Returns the burial depth (vertical depth below mud line (sea floor)) calculated from the tvd_kb
        :param kelly_busing:
        :param water_depth:
        :return:
        """
        if self.tvd_kb is None:
            return None
        return self.tvd_kb - np.abs(kelly_busing) - np.abs(water_depth)


class Well(object):
    """
    Class handling a well, with LogCurve (from log_curve_new) objects for each curve of well log data.
    Main difference with earlier versions is that each LogCurve object contains its associated depth data, and units,
    so that they don't have to be regularly sampled, or with the same sampling.
    This also means that a LogCurve object can contain other data than typical log data, such as core samples.
    """
    from blixt_geo_py.core.core import Header, LogTable, Template, Intervals
    from blixt_geo_py.core.log_curve import LogCurve
    from typing import List

    def __init__(self,
                 header: Header | None = None,
                 logs: List[LogCurve] | None = None,
                 style: Template | None = None
                 ):
        """

        :param header:
            Header
            dict type which contains
        :param logs:
        :param style:
            Template object or dict
        """
        from blixt_geo_py.core.core import Header, Template
        if header is None:
            self.header = Header({})
        elif isinstance(header, Header):
            self.header = header
        elif isinstance(header, dict):
            self.header = Header(header=header)
        else:
            raise TypeError('header must be either a dict or a Header, not {}'.format(type(header)))
        self.logs = logs
        if self.header.name is None:
            if 'well_info' in self.header:
                self.header.name = self.header.well_info.well.value
        if style is None:
            style = Template()
        elif isinstance(style, dict):
            style = Template(**style)
        elif not isinstance(style, Template):
            raise IOError('Style must be given as a Template, not {}'.format(type(style)))
        self._style = style

        self._trajectory = None
        # True when the trajectory is built from the logs of the well (see create_trajectory()), so that it is
        # rebuilt when those logs change
        self._trajectory_from_logs = False

    @property
    def trajectory(self) -> WellTrajectory | None:
        """
        The one trajectory of the well. The MD of the trajectory is the reference depth of the well, see dict().
        A well without a trajectory gets one built from its MD (the 'md' log), its TVD and inclination logs.
        None when the well has no logs in MD
        """
        if self._trajectory is None and self.logs:
            self._build_trajectory(warn=False)
        return self._trajectory

    @trajectory.setter
    def trajectory(self, value: WellTrajectory | None):
        if value is not None and not isinstance(value, WellTrajectory):
            raise TypeError('The trajectory must be a WellTrajectory, not {}'.format(type(value)))
        if value is not None and self._trajectory is not None and not self._trajectory_from_logs:
            print_info('The trajectory of well {} is replaced. A well has only one trajectory'.format(self.name),
                       'warning', logger)
        self._trajectory = value
        self._trajectory_from_logs = False

    @property
    def name(self):
        return self.header.name

    @name.setter
    def name(self, value):
        self.header.name = value
        self.header.well = value
        if self.logs is not None:
            for _lc in self.logs:
                _lc.well = value

    @property
    def get_log_names(self):
        if self.logs is None:
            return []
        return [_lc.name for _lc in self.logs]

    @property
    def get_log_types(self):
        return list(set([_lc.log_type for _lc in self.logs]))

    @property
    def style(self):
        return self._style

    @style.setter
    def style(self, style_template: Template | dict | None):
        from blixt_geo_py.core.core import Template
        if style_template is None:
            self._style = Template()
        elif isinstance(style_template, dict):
            self._style = Template(**style_template)
        elif isinstance(style_template, Template):
            self._style = style_template
        else:
            raise TypeError('style must be either a dict or a Template, not {}'.format(type(style_template)))

    @property
    def is_evenly_spaced(self) -> bool:
        """
        Tests if the dimension of each LogCurve is evenly spaced

        :return:
            bool
            True if evenly sampled
        """
        return all([_log.is_evenly_spaced for _log in self.logs])

    @property
    def is_of_equal_length(self) -> bool:
        """
        Tests if the length of each LogCurve is the same

        :return:
            bool
            True if all are of the same length
        """
        all_lengths = [len(_log) for _log in self.logs]
        return len(set(all_lengths)) == 1

    def get_log_curve(self, name):
        for _log in self.logs:
            if _log.name == name:
                return _log
        return None

    def get_logs_of_type(self, log_type):
        return [_lc for _lc in self.logs if _lc.log_type == log_type]

    def get_logs_of_depth_type(self, depth_type: str):
        # depth_type = 'md', 'tvd', 'owt', or 'twt'
        return [_lc for _lc in self.logs if _lc.depth.depth_type == depth_type]

    def add_log(self, log_curve: LogCurve, if_log_exists: str = 'overwrite'):
        """
        Adds a LogCurve object to the well
        :param log_curve:
        :param if_log_exists:
            str
            Describes what to do if the log exists from before
            'overwrite': Overwrite old log
            'ask': Ask to overwrite or ignore
            'ignore': new log is ignored if a log of same name exists from before
            A well has only one 'md' log, regardless of if_log_exists: of the old and the new 'md', the one whose
            depth range contains the other is kept. Otherwise they are merged, see _merge_md_logs()
        :return:
        """
        log_name_list = self.get_log_names
        self._logs_changed(log_curve)
        if self.logs is None:
            self.logs = [log_curve]
        elif log_curve.name in log_name_list:
            _index = log_name_list.index(log_curve.name)
            if log_curve.name == 'md':
                self.logs[_index] = _merge_md_logs(self.logs[_index], log_curve)
            elif if_log_exists == 'overwrite':
                self.logs[_index] = log_curve
            elif if_log_exists == 'ask':
                response = input('Log curve ({}) exists! Overwrite? ["No"]:'.format(log_curve.name)) or "No"
                if response != "No":
                    self.logs[_index] = log_curve
            elif if_log_exists == 'ignore':
                pass
            else:
                raise IOError("Unknown value ({}) of 'if_log_exists'".format(if_log_exists))
        else:
            self.logs.append(log_curve)

    def remove_log(self, name: str) -> LogCurve | None:
        """
        Removes the log with the given name from the well
        :return:
            The removed LogCurve, or None (with a warning) if the well has no log of that name
        """
        _log = self.get_log_curve(name) if self.logs is not None else None
        if _log is None:
            print_info('Well {} has no log {} to remove'.format(self.name, name), 'warning', logger)
            return None
        self.logs = [_lc for _lc in self.logs if _lc is not _log]
        self._logs_changed(_log)
        return _log

    def _logs_changed(self, log_curve: LogCurve):
        """ A trajectory built from the logs is rebuilt (when needed) if one of the logs it is built from changes """
        if self._trajectory_from_logs and (
                log_curve.name == 'md' or (log_curve.log_type in _TRAJECTORY_LOG_TYPES and log_curve.name != 'tvd_ml')):
            self._trajectory = None
            self._trajectory_from_logs = False

    def harmonize_logs(self, down_sample: int | None = None, enforce_evenly_spaced: bool = True, step: pint.Quantity = Q_(0.1, 'm')):
        """
        Adjusts all logs of the well to have the same length and sample rate.
        Well.dict(), data_source() and write_las() harmonize copies of the logs, and leave the well as it is
        :param down_sample:
            int
            If set, only every 'down_sample' data item is kept.
        :param enforce_evenly_spaced:
            bool
            If the longest, or none, LogCurve is evenly sampled, then this ensures that the
            data becomes evenly sampled (if set to True)
        :param step:
            pint Quantity
            The step length used in the interpolation when we enforce even sampling
        :return:
            Nothing, the logs of the well are modified
        """
        self.logs = self._harmonized_logs(down_sample=down_sample, enforce_evenly_spaced=enforce_evenly_spaced,
                                          step=step)

    def _harmonized_logs(self, down_sample: int | None = None, enforce_evenly_spaced: bool = True,
                         step: pint.Quantity = Q_(0.1, 'm')) -> list:
        """
        Returns new LogCurves, with the logs of the well resampled to the same depths. The well is not changed.
        See harmonize_logs() for the parameters
        """
        from blixt_geo_py.core.log_curve import _interpolate
        # The reference depth is the MD of the well trajectory (see docs/core_design.md)
        trajectory = self.trajectory
        if trajectory is not None:
            ref_depth = Depth(trajectory.md, depth_type='md')
            ref_name = 'the well trajectory'
        else:
            # A well without logs in MD: use the depth of the log with the largest range
            _longest = max(self.logs, key=lambda _lc: (_lc.base - _lc.top).magnitude)
            ref_depth, ref_name = _longest.depth, _longest.name

        if not ref_depth.is_evenly_spaced:
            if not enforce_evenly_spaced:
                print_info('Can not harmonize logs based on {}, which is unevenly spaced'.format(ref_name),
                           'error', logger, raiser='IOError')
            ref_depth = Depth(Q_(np.arange(ref_depth.values[0], ref_depth.values[-1],
                                           step.to(ref_depth.units).magnitude), ref_depth.units),
                              depth_type=ref_depth.depth_type)

        # Down sample the reference depth, then all logs will be down sampled too
        if down_sample is not None:
            ref_depth = Depth(ref_depth.depth[::down_sample], depth_type=ref_depth.depth_type)

        _harmonized_logs = []
        for _log in self.logs:
            if _log.depth_type == ref_depth.depth_type:
                _source = _log
            elif _log.depth_type == 'tvd' and ref_depth.depth_type == 'md' and trajectory.tvd_kb is not None:
                # Convert the TVD of the log to MD, through the TVD of the trajectory
                _md = _interpolate(trajectory.tvd_kb.to('m').magnitude, trajectory.md.to('m').magnitude,
                                   _log.depth.depth.to('m').magnitude)
                _ok = np.isfinite(_md)
                _source = LogCurve(_log.name, _log.data[_ok], Depth(Q_(_md[_ok], 'm'), depth_type='md'),
                                   _log.log_type, _log.well, style=_log.style, header=deepcopy(_log.header))
            else:
                print_info('{}: {} is given in {}, and can not be harmonized with the {} of {}. Left out'.format(
                    self.name, _log.name, _log.depth_type, ref_depth.depth_type, ref_name), 'warning', logger)
                continue
            _harmonized_logs.append(_source.resample_to(ref_depth, suffix=None,
                                                        info_txt='Resampled to match {}'.format(ref_name)))
        return _harmonized_logs

    def templates(self):
        """
        Returns a dictionary of Templates for each log in this well, as well as the
        Template of the well itself
        :return:
            dict
        """
        _templates = {}
        for _log in self.logs:
            _templates[_log.name] = _log.style
        _templates[self.name.upper()] = self.style
        return _templates

    def read_las(self, file_name: str, verbose: bool = False, encoding: str = 'UTF8',
                 log_table: LogTable | None = None,
                 ignore_header: bool = False,
                 rename_logs: dict | str | None = None,
                 if_log_exists: str = 'overwrite',
                 template_file=None,
                 only_md: bool = True) -> dict:
        """
        Reads a las file, and adds its logs to this well. This is the main entry point for reading las files. The file
        is parsed with lasio, see blixt_geo_py.io.io.read_las_file()

        The depth of the las file is always read, and added as the log 'md' (in m). The depth curve is found by its
        name (any name in blixt_geo_py.utils.definitions.rename_well_logs['depth'], e.g. DEPT), or else it is the first
        curve of the file, if that has a length unit. A well has only one 'md' log: when the well already has one,
        the two are combined so that the 'md' covers the depth ranges of both, see add_log().
        If no depth curve, or no depth unit, is found, a warning is given and no logs are added

        :param file_name:
        :param verbose:
            Not used, kept for backwards compatibility
        :param encoding:
            str
            If reading with this encoding fails, lasio tries to detect the encoding
        :param log_table:
            LogTable
            Object which contains which log types, and associated and which log(s) to use for each log type
            When this is specified, we only load those logs that are listed (plus the 'md')
        :param ignore_header:
        :param rename_logs:
            dict or str
            dict, E.G.
            {'depth': ['DEPT', 'MD']}
            where the key is the wanted well log name, and the value list is a list of well log names to translate from
            str: full filename of the project table .xlsx file. The renaming ('OLD->new') given for this las file in
            the 'Well logs' sheet is used
        :param if_log_exists:
            str
            Describes what to do if the log exists from before ('md' excepted, see above)
            'overwrite': Overwrite old log
            'ask': Ask to overwrite or ignore
            'ignore': new log is ignored if a log of same name exists from before
        :param template_file:
            str or Template
            str: full filename of .xlsx file that contains templates of each log type.
            Of the format used by the project_table.xlsx file
            Kelly bushing, water depth and other information is also extracted from the file
            Template: used as the style of the logs
        :param only_md:
            bool
            If True, only a depth curve in MD is accepted. Files that only have a TVD, TWT or OWT curve are skipped
        :return:
            dict
            the standard info about the well and curves extracted from the las file, see read_las_file()
        """
        log_curves, well_dict = self._las_log_curves(file_name, encoding=encoding, log_table=log_table,
                                                     template=template_file, rename_logs=rename_logs, only_md=only_md)

        if self.header.name is None:
            self.header.name = well_dict['well_info'].get('well', {}).get('value')
        if self.header.orig_filename is None:
            self.header.orig_filename = file_name

        for _value in log_curves.values():
            _value.style.well = self.header.name

        if self.logs is None:
            # Keep logs as None when nothing could be read, so that an empty well isn't added to a project
            self.logs = list(log_curves.values()) or None
        else:
            for _val in log_curves.values():
                self.add_log(_val, if_log_exists=if_log_exists)

        if not ignore_header:
            self.header = add_headers(self.header, well_dict, [], None)

        if isinstance(template_file, str) and self.name is not None:
            self.read_well_settings(template_file)

        return well_dict

    @staticmethod
    def _las_log_curves(file_name: str, encoding: str = 'UTF8', log_table: LogTable | None = None,
                        template=None, rename_logs: dict | str | None = None,
                        only_md: bool = True) -> (dict, dict):
        """
        Reads a las file, and returns a LogCurve for each, or selected, log in it, plus the 'md' log.
        See read_las()

        :return:
            tuple with two dicts
            first dict contains a log_name: LogCurve "key: value" pair for each log, the 'md' log first.
            Empty if no valid depth was found
            second dict contains the standard info about the well and curves extracted from the las file
        """
        import blixt_geo_py.utils.definitions as rud
        from blixt_geo_py.core.core import Template
        from blixt_geo_py.core.log_curve import find_depth_parameter, fix_units_for_pint, _template_dict
        from blixt_geo_py.io.io import read_las_file, rename_logs_from_project_table

        base_name = os.path.basename(file_name)
        if isinstance(rename_logs, str):
            rename_logs = rename_logs_from_project_table(rename_logs, file_name)
        well_dict, data = read_las_file(file_name, encoding=encoding, rename_logs=rename_logs)
        well_name = well_dict['well_info'].get('well', {}).get('value')

        # Find the depth curve, by name, or else the first curve (the index curve) of the file
        depth_key, depth_type = find_depth_parameter(list(data.keys()), only_md=only_md)
        if depth_key is None and len(data) > 0:
            # The first curve is only used as MD when it has a length unit, and isn't a TVD
            _first = list(data.keys())[0]
            if _first not in ('tvd', 'twt', 'owt') and _is_length_unit(well_dict['curve'][_first]['unit']):
                depth_key, depth_type = _first, 'md'
                print_info('{}: No curve has a known depth name ({}). Using the first curve, {}, as MD'.format(
                    base_name, ', '.join(rud.rename_well_logs['depth']), _first), 'warning', logger)
        if depth_key is None:
            print_info('No valid depth parameter was found in {}, which contains: {}. Skipping the file'.format(
                base_name, ', '.join(data.keys())), 'warning', logger)
            return {}, well_dict
        depth_units = well_dict['curve'][depth_key]['unit']
        if depth_units == '':
            # Fall back on the units of the start depth in the well info section
            depth_units = well_dict['well_info'].get('strt', {}).get('unit', '')
            if depth_units == '':
                print_info('No valid depth unit was found in {} for depth {}. Skipping the file'.format(
                    base_name, depth_key), 'warning', logger)
                return {}, well_dict
        depth_units = fix_units_for_pint(depth_units)

        def _depth() -> Depth:
            # Each LogCurve gets its own Depth object
            return Depth(Q_(data[depth_key], depth_units), depth_type=depth_type)

        # The depth is always read, as the 'md' log
        output = {}
        if depth_type == 'md':
            _md = _depth()
            output['md'] = LogCurve(
                'md', _md.depth, _md, 'MD', well_name,
                style=dict(full_name='Measured depth', name='md', units=str(_md.depth.units)),
                header={'orig_filename': file_name, 'note': 'MD log taken from {}'.format(depth_key)})

        # Read all logs, or only those requested in the log_table. Other depth curves are not read as logs
        depth_names = [_x.lower() for _x in rud.rename_well_logs['depth']] + ['md', depth_key]
        if log_table is None:
            log_names = [_key for _key in data if _key not in depth_names]
            log_types = [None] * len(log_names)
        else:
            log_names, log_types = log_table.log_names, log_table.log_types

        template_dict = _template_dict(template)

        for _key, _log_type in zip(log_names, log_types):
            _key = _key.lower()
            if _key in ('md', depth_key):
                continue
            if _key not in data:
                print_info('Log {} is not found in {}'.format(_key, base_name), 'warning', logger)
                continue
            style = None
            if template_dict is not None and _log_type in template_dict:
                style = Template(**template_dict[_log_type])
                style.name = _key

            output[_key] = LogCurve(
                _key,
                Q_(data[_key], fix_units_for_pint(well_dict['curve'][_key]['unit'])),
                _depth(),
                _log_type,
                well_name,
                style=style,
                header={'orig_filename': file_name})

        return output, well_dict

    def read_well_settings(self, template_file: str):
        """
        Sets the well style, and adds kelly bushing, water depth and other well info to the header, from the
        'Well settings' sheet of the template file (project table)

        :param template_file:
            str
            full filename of .xlsx file of the format used by the project_table.xlsx file
        """
        from blixt_geo_py.core.core import templates_from_table
        table = pd.read_excel(template_file, header=1, sheet_name='Well settings', engine='openpyxl')

        # set the style from the template file (project table)
        template_dict = templates_from_table(table, well_style=True)
        if self.name in list(template_dict.keys()):
            self.style = template_dict[self.name]

        # add well info to the header
        for i, ans in enumerate(table['Given well name']):
            if not isinstance(ans, str):
                continue
            if ans.upper() == self.name.upper():
                self.header.kb = Q_(float(table['KB'][i]), 'm')
                self.header.water_depth = Q_(float(table['Water depth'][i]), 'm')
                self.header.note = table['Note'][i] if isinstance(table['Note'][i], str) else None  # avoid NaN
                self.header.content = table['Content'][i]
                self.header.discovery_in = table['Discovery in'][i]

    def read_general_ascii(self,
                           file_name: str,
                           separator: str,
                           data_begins_on_row: int,
                           var_names: int | list | None = None,
                           var_columns: list | None = None,
                           var_units: int | list | None = None,
                           var_types: list | None = None,
                           if_log_exists: str = 'overwrite',
                           verbose: bool = False,
                           encoding: str | None = 'UTF8',
                           template_file: str | None = None):
        """
        :param template_file:
            str
            full filename of .xlsx file of the format used by the project_table.xlsx file.
            Kelly bushing, water depth and other information is extracted from the file.
            Requires that the well name is set beforehand
        """
        from blixt_geo_py.core.log_curve import read_general_ascii as _read_general_ascii
        log_curves = _read_general_ascii(file_name, separator, data_begins_on_row, var_names, var_columns, var_units,
                                         var_types, verbose, encoding)
        if self.logs is None:
            self.logs = list(log_curves.values())
        else:
            for _val in list(log_curves.values()):
                self.add_log(_val, if_log_exists=if_log_exists)

        if template_file is not None:
            self.read_well_settings(template_file)

    def to_json(self, file_name: str, overwrite: bool = False):
        """
        Saves the well, with its header, style, logs and trajectory, as a json file. Read it with Well.from_json().
        The file contains
            {'format': 'blixt_geo_py.Well', 'version': 1, 'header': {...}, 'style': {...},
             'logs': [{'name', 'log_type', 'data', 'depth': {'values', 'units', 'depth_type'}, 'header', 'style'}],
             'trajectory': {'md', 'tvd_kb', 'inc'} or None}
        where the pint Quantities are {'__quantity__': magnitude(s), 'units': units}, and NaN is null.
        The trajectory is only saved when it is set (not when it is built from the logs, see Well.trajectory)
        """
        import json
        if os.path.isfile(file_name) and (not overwrite):
            print_info('File {} already exist. Write cancelled'.format(file_name), 'warning', logger)
            return
        trajectory = None
        if self._trajectory is not None and not self._trajectory_from_logs:
            trajectory = {'md': self._trajectory.md, 'tvd_kb': self._trajectory.tvd_kb,
                          'inc': self._trajectory.inc}
        content = {
            'format': _JSON_FORMAT,
            'version': _JSON_VERSION,
            'header': self.header,
            'style': self.style,
            'logs': [{'name': _lc.name,
                      'log_type': _lc.log_type,
                      'data': _lc.data,
                      'depth': {'values': _lc.depth.values, 'units': '{:D}'.format(_lc.depth_units),
                                'depth_type': _lc.depth_type},
                      'header': _lc.header,
                      'style': _lc.style} for _lc in (self.logs or [])],
            'trajectory': trajectory
        }
        with open(file_name, 'w', encoding='utf8') as f:
            json.dump(_to_json(content), f, allow_nan=False)

    @classmethod
    def from_json(cls, file_name: str) -> 'Well':
        """ Reads a well saved with Well.to_json() """
        import json
        from blixt_geo_py.core.core import Template
        with open(file_name, 'r', encoding='utf8') as f:
            content = json.load(f)
        if content.get('format') != _JSON_FORMAT:
            raise IOError('{} is not a json file of a blixt_geo_py Well'.format(file_name))
        if content.get('version', 0) > _JSON_VERSION:
            raise IOError('{} is of version {}, this version of blixt_geo_py reads version {} and lower'.format(
                file_name, content['version'], _JSON_VERSION))
        logs = []
        for _log in content['logs']:
            _depth = _log['depth']
            _lc = LogCurve(_log['name'], _from_json(_log['data']),
                           Depth(np.array(_depth['values'], dtype=float), _depth['units'], _depth['depth_type']),
                           _log['log_type'], style=Template.from_dict(_from_json(_log['style'])),
                           header=_header_from_json(_log['header']))
            dict.__setitem__(_lc.header, 'modification_date', _log['header'].get('modification_date'))
            logs.append(_lc)
        well = cls(header=_header_from_json(content['header']), logs=logs or None,
                   style=Template.from_dict(_from_json(content['style'])))
        if content.get('trajectory') is not None:
            _traj = _from_json(content['trajectory'])
            trajectory = WellTrajectory(_traj['md'])
            trajectory._tvd_kb, trajectory._inc = _traj['tvd_kb'], _traj['inc']
            well.trajectory = trajectory
        return well

    def write_las(self, file_name, overwrite=False):
        # from blixt_geo_py.utils.utils import print_info
        from datetime import datetime
        if os.path.isfile(file_name) and (not overwrite):
            warn_txt = 'File {} already exist. Write cancelled'.format(file_name)
            print_info(warn_txt, 'warning', logger)
            return

        # The las format requires an equal and uniform sampling of all logs in a las file. Harmonized copies of
        # the logs are written, the logs of the well are not changed
        _logs = self._harmonized_logs()

        out = (
            '#----------------------------------------------------------------------------\n'
            '~VERSION INFORMATION\n'
            'VERS.            2.0                  :CWLS LOG ASCII STANDARD -VERSION 2.0\n'
            'WRAP.            NO                   :ONE LINE PER DEPTH STEP\n'
            '#\n'
        )

        out += '# {}\n'.format(self.header['creation_info'])
        if 'note' in list(self.header.keys()):
            out += '# NOTE: {}\n'.format(self.header['note'])
        out += '# Written to las on: {}\n'.format(datetime.now().isoformat())
        out += '# Modified on: {}\n'.format(self.header['modification_date'])
        if self.header['modification_history'] is not None:
            out += '# History: {}\n'.format(self.header['modification_history'].replace('\n', '\n#   '))
        for _log in _logs:
            if _log.header['modification_history'] is not None:
                out += '#  Modification of log: {}: {}\n'.format(_log.name,
                                                          _log.header['modification_history'].replace('\n', '\n#   '))

        # WELL INFO
        out += (
            '#--------------------------------------------------------------------\n'
            '~WELL INFORMATION\n'
            '#MNEM .UNIT      DATA                 :DESCRIPTION OF MNEMONIC\n'
            '#----------      ------------         -------------------------------\n'
        )
        if 'well_info' not in list(self.header.keys()):
            print_info('Well info is lacking in {}'.format(self.name), 'error', logger, raiser='IOError')
        ref_depth = _logs[0].depth
        ref_step = ref_depth.step()  # Calculated once, as step() is slow
        # The start, stop and step of the well info are those of the written depths
        _depth_info = {'strt': ref_depth.values[0], 'stop': ref_depth.values[-1],
                       'step': None if ref_step is None else ref_step.to(ref_depth.units).magnitude}
        for _key in list(self.header['well_info'].keys()):
            _item = self.header['well_info'][_key]
            _unit, _value = _item.unit, _item.value
            if _depth_info.get(_key.lower()) is not None:
                _unit, _value = '{:~}'.format(ref_depth.units), _depth_info[_key.lower()]
            out += '{0: <7}.{1: <9}{2: <21}:{3:}\n'.format(
                _key.upper(),
                _unit,
                str(_value) if _value is not None else '',
                (_item.desc or '').upper()
            )

        # CURVE INFO
        out += (
            '#\n'
            '# ----------------------------------------------------------------------------\n'
            '~CURVE INFORMATION\n'
            '# MNEM.UNIT                                         : CURVE DESCRIPTION\n'
            '# ----------                                        -------------------------------\n'
        )
        # The logs with the same step as the reference depth, the other logs can not be written to the las file.
        # The 'md' log is the DEPTH column
        las_logs = []
        for _lc in _logs:
            if _lc.name == 'md':
                continue
            if _lc.step() != ref_step:
                print_info('Not using the same step, {} can not be added to .las file. Skipping'.format(_lc.name),
                           'warning', logger)
            else:
                las_logs.append(_lc)
        i = 1
        out += '{0: <20}.{1: <33}: {2: <9}{3:}\n'.format(
            'DEPTH',
            '{:~}'.format(ref_depth.units),
            i,
            ''
        )
        for _lc in las_logs:
            i += 1
            out += '{0: <20}.{1: <33}: {2: <9}{3:}\n'.format(
                _lc.name.upper(),
                '{:~}'.format(_lc.units).replace(' ', ''),
                i,
                ', '.join(str(_x) for _x in (_lc.header.log_type, _lc.header.note) if _x)
            )
        out += (
            '#\n'
            '# ----------------------------------------------------------------------------\n'
            '~A                  '
        )

        # write data column headers
        for _lc in las_logs:
            out += '{0: <20}'.format(_lc.name.upper())
        out += '\n'

        # start writing data
        null_value = self.header['well_info']['null'].value
        values = [np.asarray(_lc.values) for _lc in las_logs]
        lines = []
        for i, md in enumerate(ref_depth.values):
            lines.append('{0: <20}'.format(md) + ''.join(
                '{:<20.8f}'.format(null_value if np.isnan(_v[i]) else _v[i]) for _v in values) + '\n')

        with open(file_name, 'w+') as f:
            f.write(out + ''.join(lines))

    def dict(self, harmonize: bool = True, down_sample: int | None = None, cutoffs: Cutoffs | None = None,
             use_cutoffs: bool = True) -> dict:
        """

        Returns a dictionary with log_name: log_data as key: value pairs, where the data are pint Quantities
        (except from the mask)

        :param harmonize:
             When True all logs are made equal in length and with the same sample rate. Necessary for a ColumnDataSource
        :param down_sample:
            If down_sample = N, then it takes only every Nth sample of the logs
        :param cutoffs:
            Use the cutoffs to calculate a mask
            NOTE that the mask is the only variable that is dimensionless
        :param use_cutoffs:
            If True, the mask calculated by the cutoffs is applied.
        :return:
            dictionary with log name: log values as key: value pairs
            When harmonize is True, and the logs are in MD, 'md' is the common MD (in m) of the harmonized logs
        """
        _dict = {}
        # Harmonized copies of the logs, the logs of the well are not changed
        _logs = self._harmonized_logs(down_sample=down_sample) if harmonize else self.logs
        for _log in _logs:
            _dict[_log.name] = _log.data  # Keep the units!

        # The reference depth: after harmonizing, all logs have the same depth. Set 'md' to it, so that it also
        # covers depths outside the range of an 'md' log (and wells without one)
        if harmonize and len(_logs) > 0 and _logs[0].depth.depth_type == 'md':
            _dict['md'] = _logs[0].depth.depth.to('m')

        if cutoffs is not None:
            masks = []
            if not harmonize:
                raise IOError('The cutoffs can only be calculated when the harmonize parameter is True')
            for _rule in cutoffs.cutoffs:
                if _rule.param.lower() not in [_x.lower() for _x in list(_dict.keys())]:
                    warn_txt = 'Log {} to calculate mask from is not present in well {}'.format(
                        _rule.param.lower(), self.name)
                    print_info(warn_txt, 'warning', logger)
                else:
                    masks.append(
                        msks.create_mask(
                            _dict[_rule.param.lower()], _rule.operator, _rule.limit
                        )
                    )
            if len(masks) > 0:
                mask = msks.combine_masks(masks)
            else:
                mask = np.ones(len(_dict[list(_dict.keys())[0]]), dtype=bool)
            _dict['mask'] = mask

            if use_cutoffs:
                for _key in list(_dict.keys()):
                    _dict[_key] = _dict[_key][mask]

        return _dict

    def data_source(self,
                    down_sample: int | None = None,
                    log_table: LogTable | None = None,
                    verbose: bool = False
                    ):
        """
        Returns a DataSource object based on the well content
        :param down_sample:
            int
        :param log_table:
            LogTable
            Object which contains which log types, and associated and which log(s) to use for each log type
            When this is specified, we only keep those logs that are listed in the resulting DataSource, plus the
            MD ('md')
        :return:
            DataSource
            Its well_name is the name of this well, also when the LogTable name is added to its name
        """
        from blixt_geo_py.plotting.cross_plotter import DataSource

        _data = self.dict(down_sample=down_sample)  # includes the MD, 'md'
        _templates = {}
        _name=self.name

        # Remove the logs from the dictionary that are not listed in the LogTable
        if log_table is not None:
            if verbose:
                print('Prior to applying LogTable:')
                print(' Variables: ', len(_data.keys()), list(_data.keys()))
                print(' Templates: ', len(self.templates().keys()), list(self.templates().keys()))
                print(' Units: {}'.format(
                    ', '.join(
                        [self.templates()[_k].units  for _k in self.templates() if self.templates()[_k].units is not None])))
            for _log in list(_data.keys()):
                # Always keep the MD, used e.g. by the LogPlotter and the working intervals mask in the CrossPlotter
                if _log not in log_table.log_names + ['md']:
                    try:
                        _data.pop(_log)
                    except KeyError:
                        continue
                elif _log in self.templates():
                    _templates[_log] = self.templates()[_log]
            if log_table.name is not None:
                _name += ' {}'.format(log_table.name)
            if verbose:
                print('After applying LogTable:')
                print(' Variables: ', len(_data.keys()), list(_data.keys()))
                print(' Templates: ', len(_templates.keys()), list(_templates.keys()))
                print(' Units: {}'.format(
                    ', '.join(
                        [_templates[_k].units  for _k in _templates if _templates[_k].units is not None])))
        else:
            _templates = self.templates()


        return DataSource(
            name=_name,
            data=_data,
            templates=_templates,
            well_name=self.name
        )

    def calc_press_ref(self, rho_sea: pint.Quantity):
        """
        Calculates the reference pressure in MPa (pressure at mudline (seafloor)) based on the water depth and
        sea water density.

        :param rho_sea:
            float
            Density of sea water
        """

        if not 'water_depth' in list(self.header.keys()):
            return None

        if rho_sea is None:
            rho_sea = Q_(1.025,  'gram / cm^3')

        return (rho_sea * self.header.water_depth * Q_(9.81, 'meter / s^2')).to('MPa')

    def calc_temp_ref(self):
        """
        Calculates the reference temperature in degC (pressure at mudline (seafloor))
        """
        return Q_(4.0, 'degC')

    # def get_tvd_log(self) -> LogCurve | None:
    #     from blixt_geo_py.utils.utils import print_info
    #     tvd_logs = self.get_logs_of_type('TVD')
    #     if len(tvd_logs) == 0:
    #         warn_txt = 'No True Vertical Depth log in {}, using MD'.format(self.name)
    #         print_info(warn_txt, 'warning', logger)
    #         return None
    #     return tvd_logs[0]

    def get_md_log(self) -> LogCurve | None:
        """
        Creates a new LogCurve object with MD data, and MD depth, taken from the LogCurve that has the largest
        depth span
        :return:
        """
        logs_with_md = self.get_logs_of_depth_type('md')
        _last_range = Q_(-1000., 'm')
        selected_log = None
        for _lc in logs_with_md:
            _range = _lc.base - _lc.top
            # print(_lc.name, _range)
            if _range > _last_range:
                selected_log = _lc
                _last_range = _range
        if selected_log is None:
            return None

        return LogCurve(
            name='md',
            log_data=selected_log.depth.depth,
            depth=selected_log.depth,
            log_type = 'MD',
            well=selected_log.well,
            style=dict(full_name='Measured depth',
                       name='md',
                       units=str(selected_log.depth_units)),
            header=dict(name='md',
                        well=selected_log.well,
                        log_type='MD',
                        note='MD log taken from {}'.format(selected_log.name),
                        orig_filename=selected_log.header.orig_filename)
        )

    def create_md_log(self):
        """ Adds the 'md' log from get_md_log(). An existing 'md' log is merged with it, see add_log() """
        _md = self.get_md_log()
        if _md is None:
            print_info('Well {} has no logs in MD, so no md log can be created'.format(self.name), 'warning', logger)
            return
        self.add_log(_md)

    def create_trajectory(self) -> WellTrajectory | None:
        """
        Creates the trajectory of the well from its MD (see get_md_log()), the first TVD (relative to KB) log, and
        the first inclination log. It replaces the trajectory of the well, and is rebuilt when those logs change.
        :return:
            The WellTrajectory, or None (with a warning) when the well has no logs in MD
        """
        return self._build_trajectory(warn=True)

    def _build_trajectory(self, warn: bool) -> WellTrajectory | None:
        _md = self.get_md_log()
        if _md is None:
            if warn:
                print_info('Well {} has no logs in MD, so no well trajectory can be created'.format(self.name),
                           'warning', logger)
            return None
        # tvd_ml is the burial depth, not the TVD relative to KB
        _tvd_logs = [_lc for _lc in self.get_logs_of_type('TVD') if _lc.name != 'tvd_ml']
        _inc_logs = self.get_logs_of_type('Inclination') + self.get_logs_of_type('INC')
        self._trajectory = WellTrajectory(
            _md.data,
            tvd_kb=_tvd_logs[0] if len(_tvd_logs) > 0 else None,
            inc=_inc_logs[0] if len(_inc_logs) > 0 else None
        )
        self._trajectory_from_logs = True
        return self._trajectory

    def create_tvd_ml_log(self):
        if self.trajectory is None:
            print_info('Well {} has no logs in MD. Can not calculate TVD_ML (Burial depth)'.format(self.name),
                       'warning', logger)
        elif not 'water_depth' in list(self.header.keys()):
            print_info('No water depth provided. Can not calculate TVD_ML (Burial depth)', 'warning', logger)
        elif not 'kb' in list(self.header.keys()):
            print_info('No Kelly Bushing provided. Can not calculate TVD_ML (Burial depth)', 'warning', logger)
        elif self.trajectory.tvd_kb is None:
            print_info('No TVD (relative to Kelly Bushing) provided. Can not calculate TVD_ML (Burial depth)', 'warning', logger)
        else:
            info_str = 'TVD_ML calculated in well {} using KB: {} and water depth {}'.format(self.name,
                                                                                             self.header.kb,
                                                                                  self.header.water_depth)
            self.add_log(
                LogCurve(
                    name='tvd_ml',
                    log_data=self.trajectory.tvd_ml(self.header.kb, self.header.water_depth),
                    depth=Depth(self.trajectory.md),
                    log_type='TVD',
                    well=self.name,
                    style = dict(full_name='TVD ml',
                                 name='tvd_ml',
                                 units=str(self.trajectory.tvd_kb.units)),
                    header = dict(name='tvd_ml',
                                  well=self.name,
                                  log_type='TVD',
                                  note=info_str)
            ) )
            print_info(info_str, 'info', logger)

    def calc_blocked_litho_fluids(self,
                                  log_table: LogTable,
                                  wis: Intervals,
                                  down_weight_outliers: bool = False,
                                  verbose: bool = False
                                  ) -> LithoFluids:
        """
        Calculates a litho fluid for each working interval in the well

        :param log_table:
            A LogTable which contains the Vp, Vs and Rho logs

        :param wis:
            Intervals object with all working intervals

        :param down_weight_outliers:
        :param verbose:
        :return:
        """
        from blixt_geo_py.utils.curve_fitting import calculate_one_block

        # Check that the log table contains the necessary log types
        # And that the necessary logs are in the well
        necessary_log_types = ['P velocity', 'S velocity', 'Density']
        log_table = log_table.single_log(necessary_log_types)
        for nlt in necessary_log_types:
            if nlt not in log_table.log_types:
                print_info('Log type {} is missing'.format(nlt), 'error', logger, raiser='IOError')
            if log_table[nlt] not in self.get_log_names:
                print_info('Log {} is missing'.format(log_table[nlt]), 'error', logger, raiser='IOError')

        # Check that the well is represented in the working intervals
        if not self.name in wis.well_names():
            print_info('Well {} is missing in the working intervals'.format(self.name), 'error', logger, raiser='IOError')

        litho_fluid_list = []
        vp = self.get_log_curve(log_table['P velocity'])
        vs = self.get_log_curve(log_table['S velocity'])
        rho = self.get_log_curve(log_table['Density'])

        ax = None
        if verbose:
            print('Calculating LithoFluids for {}'.format( self.name ))
            if ax is None:
                fig, ax = plt.subplots(nrows=1, ncols=3, sharey=True, figsize=(8, 10))
            for i, nlt in enumerate(necessary_log_types):
                _log = self.get_log_curve(log_table[nlt])
                ax[i].scatter(_log.values, _log.depth.values, c='grey', alpha=0.1)
                ax[i].set_title('{}: {}'.format(nlt, log_table[nlt]))


        # One LithoFluid per working interval. An interval that occurs more than once in the well, e.g. repeated by
        # a fault, is blocked over all its occurrences together, and gets one shared LithoFluid
        interval_names = []
        for interval in wis.get_well_intervals(self.name, sorted_by_top=True):
            if interval.name not in interval_names:
                interval_names.append(interval.name)

        for interval_name in interval_names:
            occurrences = wis.get_intervals(interval_name, self.name)
            tops = [_int.top.to('m').magnitude for _int in occurrences]
            bases = [_int.base.to('m').magnitude for _int in occurrences]
            if verbose:
                print(' - Working on interval {}, spanning from {}'.format(
                    interval_name, ', '.join(['{} to {}'.format(_int.top, _int.base) for _int in occurrences])))
                for i, nlt in enumerate(necessary_log_types):
                    for _top, _base in zip(tops, bases):
                        ax[i].axhline(_top, 0, 1, ls='--')
                        ax[i].axhline(_base, 0, 1, ls='--')

            if False:
                print('  Vp: {} : {} : {}'.format(len(vp), np.nanmin(vp.values), np.nanmax(vp.values)))
            if False:
                print('  Vs: {} : {} : {}'.format(len(vs), np.nanmin(vs.values), np.nanmax(vs.values)))
                _mask = np.isnan(vs.values)
                print('  Vs covers a z range from {} to {}'.format(np.nanmin(vs.depth.values[~_mask]),
                                                                         np.nanmax(vs.depth.values[~_mask])))
            if False:
                print('  Rho: {} : {} : {}'.format(len(rho), np.nanmin(rho.values), np.nanmax(rho.values)))
            vp_block, vs_block, rho_block = [
                calculate_one_block(
                    _log.values,
                    _log.depth.depth.to('m').magnitude,
                    tops,
                    bases,
                    down_weight_outliers,
                    verbose
                ) for _log in (vp, vs, rho)]

            # Skip this LithoFluid if not all values are calculated
            if vp_block['median'] is None or vs_block['median'] is None or rho_block['median'] is None:
                print_info('Skip {} {} because failed block calculation'.format(interval_name, self.name),
                           'warning', logger)
                continue

            if verbose:
                for i, block in enumerate([vp_block, vs_block, rho_block]):
                    for _top, _base in zip(tops, bases):
                        ax[i].plot([block['median'], block['median']], [_top, _base], c='r')
                        ax[i].plot([block['mean'], block['mean']], [_top, _base], c='b')
                        ax[i].plot([block['mean'] + block['std'], block['mean'] + block['std']], [_top, _base],
                                   c='b', ls='--')
                        ax[i].plot([block['mean'] - block['std'], block['mean'] - block['std']], [_top, _base],
                                   c='b', ls='--')

            _this_litho_fluid = LithoFluid(
                name = '{} {}'.format(interval_name, self.name),
                vp = vp_block['median'],
                vs = vs_block['median'],
                rho = rho_block['median'],
                vp_std_dev = vp_block['std'],
                vs_std_dev = vs_block['std'],
                rho_std_dev = rho_block['std']
            )

            litho_fluid_list.append(_this_litho_fluid)

        return LithoFluids(litho_fluid_list)

    def one_d_model(
            self,
            log_table: LogTable,
            wis: Intervals,
            down_weight_outliers: bool = False,
            verbose: bool = False):
        """
        Builds a model based on the well and the provided working intervals
        NOTE:
            Try to avoid working intervals that are overlapping, e.g. VIKING_GP and DRAUPNE_FM, because it
            breaks the basic principle of Model, which consists of a set of unique layers that doesn't overlap in
            depth (unless they represent a different case, eg. oil vs. brine)
        :param log_table:
            A LogTable which contains the Vp, Vs and Rho logs
        :param wis:
            An Intervals object with the intervals that defines the model
        :param down_weight_outliers:
        :param verbose:
        :return:
        """
        from blixt_geo_py.core.models import Model
        from blixt_geo_py.core.models import Layer
        _tolerance = Q_(1., 'm')
        overlaps = wis.check_for_overlapping_intervals(self.name, _tolerance)
        if len(overlaps) > 0:
            err_txt = 'Model building failed because of overlapping (within {}) intervals: {}'.format(
                _tolerance, ', '.join(overlaps)
            )
            print_info(err_txt, 'error', logger, raiser='IOError')
            return None

        # Calculate the litho fluids over these intervals
        lfs = self.calc_blocked_litho_fluids(log_table, wis, down_weight_outliers, verbose)

        well_intervals = wis.get_well_intervals(self.name, sorted_by_top=True)

        # Start creating model
        top = well_intervals[0].top
        layers = []
        for _interval in well_intervals:
            layers.append(
                Layer(name=_interval.name, thickness=_interval.thickness, litho_fluid=lfs['{} {}'.format(_interval.name, self.name)])
            )

        return lfs, Model(depth_to_top=top, layers=layers)

    def plot(self, log_columns: list, output_filename: str, wis: Intervals | None = None):
        """
        Plots the selected logs in a Bokeh plot
        :param log_columns:
        list
        List  of lists that contain the names of the logs to plot in each column
        E.G.
            [['rhob', 'neu'], ['vp', 'vs']]
        :param output_filename:
            str
            Full path name of a html file in which the plot is drawn
        :param wis:
            Intervals
        :return:
        """
        from bokeh.plotting import show, column, row
        from bokeh.io import output_file
        from blixt_geo_py.plotting.log_plotter import WellPlotter, add_strat_table
        output_file(output_filename, title=self.name)
        rel_widths = [1.] * len(log_columns)
        if wis is not None:
            # add an extra column to hold the intervals
            # strati_col = LogColumn('strati', rel_width=0.3)
            # log_columns.insert(0, strati_col)
            log_columns.insert(0, [])
            rel_widths.insert(0, 0.3)

        well_plot = WellPlotter(self, log_columns, rel_widths=rel_widths)
        p = well_plot.draw()
        settings = well_plot.add_settings(p)


        if wis is not None:
            strat_table = add_strat_table(
                p,
                wis.get_intervals_dict(well_name=self.name),
                column_index=0
            )
            show(column(p, row(settings, strat_table)))
        else:
            show(column(p, settings))

def add_headers(_header, _well_info, _ignore_keys, _note):
    """
    Helper function that add keys to header.
    :param _header:
    :param _well_info:
    :param _ignore_keys:
    :param _note:
        str
        String with notes for the specific well
    :return:
        modified header
    """
    for _key in list(_well_info.keys()):
        if _key in _ignore_keys:
            continue
        _header.__setitem__(_key, _well_info[_key])
    if _note is not None:
        if not isinstance(_note, str):
            raise IOError('Notes has to be of string format, not {}'.format(type(_note)))
        if 'note' in list(_header.keys()):
            _note = '{}\n{}'.format(_header.note.value, _note)
        _header.__setitem__('note', _note)

    return _header


def test():
    las_file = os.path.dirname(__file__).replace('blixt_geo_py\\core', 'test_data\\Well A.las')
    print(las_file)
    w = Well()
    w.read_las(las_file)
    return w


if __name__ == '__main__':
    test()
