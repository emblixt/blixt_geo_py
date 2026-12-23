"""
Outline:
    This is to be a new home for fluid substitution, but with all the "new" functions and methods that allows
    pint Quantities

    It should have two main functionalities:
    1. One 'advanced' function
        Copy and rewrite the run_fluid_sub() from rp_core.py (removed, see commit 35b133f or earlier),
        AND run_fluid_substitution.py,
        OR, at least use them as inspiration

    2. One 'naiv' method that is interactive and uses bokeh as front-end
           InteractiveFluidSub, which works on the selected LithoFluid in a LithoFluidsTable
"""
import logging
import os
from collections.abc import Callable
from copy import deepcopy
from math import isfinite
from pathlib import Path

from bokeh.models import Button, ColumnDataSource, Dialog, Div, Select, Spinner, TextInput
from bokeh.plotting import column, row
import numpy as np
import pint

from blixt_geo_py import Q_
from blixt_geo_py.core.well import Well
from blixt_geo_py.utils.definitions import default_fluids, default_minerals
from blixt_geo_py.utils.utils import isnan, print_info
from blixt_geo_py.core.core import Intervals, LithoFluid, LithoFluids, LogTable, Cutoffs
from blixt_geo_py.rp.rp_core import gassmann_vel
from blixt_geo_py.core.fluids_and_minerals import load_substitution_cases

logger = logging.getLogger(__name__)

def run_fluid_substitution(
        wells: dict,
        project_table: str | Path,
        log_table: LogTable,
        lithology_cutoffs: Cutoffs | None,
        working_intervals: Intervals,
        pvt_table: dict | None = None,
        save_result_folder: Path | str | None = None,
        result_file_postfix: str | None = 'FS',
        verbose: bool = False,
        fluid_cases: list | None = None,
        mineral_cases: list | None = None,
        overwrite: bool = False,
        cutoffs: list | dict | None = None
) -> dict[str, list[str]]:

    """

    This 'advanced' option takes the fluid, and mineral, properties and their respective mixtures, from the
    'project table' Excel file.
    It describes a Gassmann fluid substitution in multiple intervals for multiple wells, where the fluid properties
    are given in the sheet "Fluids" of the 'project table' Excel file, and the initial and final mixtures
    (for each well and each interval) of the fluids are given in the "Fluid mixtures" sheet:

    -The column 'Use' of the "Fluid mixtures" sheet is either 'Yes' or 'No'. If not 'Yes', the given well and interval
     combination is ignored.

    -The column 'Substitution order' of the "Fluid mixtures" sheet is either 'Initial' or 'Final'. Which describes the
     substitution order that goes from initial to final.

    -The column 'Well name' of the "Fluid mixtures" sheet contains the name of the well for which the fluid substitution
    is to be done

    -The column 'Interval name' of the "Fluid mixtures" sheet contains the name of the interval (specified elsewhere as
    top and bottom measured depth) for which the fluid substitution is to be done

    -The 'Tag' column makes it possible to run different fluid sub. scenarios in the same well & interval, e.g.
    'fs_oil_08' and 'fs_gas_09'

    A *fluid substitution case* is defined by a unique combination of Well name, Interval name and Tag

    -The column 'Fluid name' of the "Fluid mixtures" sheet determines which of the fluids in the "Fluids" sheet to use

    -The "Fluid type" column determines which fluid ('Brine', 'Oil' or 'Gas') the Batzle and Wang method should calculate.
    Or it can be 'User specified', which means that no calculation is needed - it just takes the given Bulk, Shear moduli
    and density.

    -The column "Volume fraction" of the "Fluid mixtures" sheet, which determines the fraction of each fluid type,
    is either the name of a specific well log curve (e.g. SW = water saturation), a constant (e.g. 0,2),
    or "complement" (meaning that it occupies the rest of the pore volume. The total pore volume is of course 1.

    For the "Fluids" sheet of the 'project table' Excel file, we have the following columns:

    -'Name': a unique name of this specific fluid

    -'Bulk moduli', 'Shear moduli' and 'Density' can be given as fixed values in these columns when the column
      'Calculation method' is set to 'User specified'

   -'Calculation method' is either 'User specified' or 'Batzle and Wang'

   - The other columns are parameters that are used by the Batzle and Wang calculation

    :param wells:
        dict
        Dictionary with well name: Well object as key: value pairs
    :param project_table:
        str | Path
        file path to the project table .xlsx file that contains the Fluid and Mineral specifications
    :param log_table:
        LogTable
        LogTable object contain the mapping between a log type (e.g. 'P velocity') and a specific log (e.g. 'vp_oil')
    :param lithology_cutoffs:
        Cutoffs | None
        The default lithology of the substitution cases that have no Cutoffs name (see the 'Cutoffs' column of the
        'Fluid mixtures' sheet, and the cutoffs parameter). If None, these cases are fluid substituted in the whole
        interval.
        The Cutoffs object contains a list of cut-off rules which are used to define the lithology the
        fluid substitution should be applied to (that is, preferably sands)

        Some mineral properties are calculated using cutoffs too (e.g. Shale), but those cutoffs are specified
        in the project_table.
        Because of these mineral-specific cutoffs, it is important to NOT apply the lithology_cutoffs of the fluid-substitution
        before we start with the calculations.
    :param working_intervals:
        Intervals
        Holds the information about the working intervals that are defined for the wells
    :param pvt_table:
        dict
        Dictionary that contains pressure, density and bulk modulus values from typically a PVT simulation.
        It can be used to calculate the elastic properties as a function of pressure for fluids (e.g. gas condensates)
        which can't be modelled accurately from Batzle & Wang
        E.G.
            pvt_table = dict(
                pressure = Q_([10., 15., 20., 25., 30., 35., 40., 45., 50.], 'MPa'),
                rho = Q_([0.12, 0.18, 0.25, 0.31, 0.38, 0.45, 0.52, 0.58, 0.64], 'g/cc'),
                k = Q_([0.020, 0.035, 0.055, 0.080, 0.110, 0.145, 0.185, 0.230, 0.28], 'GPa')
            )
    :param save_result_folder:
        Path | str | None
        If None, the results are not saved
        Else each well is saved as a las file in the specified folder, with the name:
            <WELL NAME>_<result_file_postfix>.las
    :param result_file_postfix:
        str | None
        default 'FS'
        Postfix added to the resulting las file,
    :param verbose:
    :param fluid_cases:
        list | None
        List of SubstitutionCase's of the fluid mixtures. If given, they are used instead of the
        'Fluid mixtures' (and 'Fluids') sheet of the project_table. See substitution_cases_from_frame()
    :param mineral_cases:
        list | None
        As fluid_cases, but for the 'Mineral mixtures' (and 'Minerals') sheet
    :param overwrite:
        bool
        If False, an IOError is raised when a fluid substituted log already exists in a well.
        If True, the existing fluid substituted logs are replaced (which allows re-running the fluid substitution
        on the same wells), and existing las files are overwritten.
    :param cutoffs:
        list | dict | None
        The Cutoffs (with log names, see Cutoffs.use_log_table()) that the substitution cases refer to by name,
        in the optional 'Cutoffs' column of the 'Fluid mixtures' sheet. A list of Cutoffs is looked up by Cutoffs.name
    :return:
        dict
        {well name: [names of the fluid substituted logs]} for each well that was fluid substituted.
        The fluid substituted logs are named <log>_fs when the Tag is empty, else <log>_<tag>
    """
    log_table = log_table.single_log(['P velocity', 'S velocity', 'Density', 'Porosity'])
    table_name = os.path.basename(project_table) if project_table is not None else 'the mineral cases'
    if cutoffs is None:
        cutoffs = {}
    elif not isinstance(cutoffs, dict):
        cutoffs = {_c.name: _c for _c in cutoffs}

    # Load all fluid substitution cases:
    fluid_subst_cases = fluid_cases if fluid_cases is not None else load_substitution_cases(project_table)

    # Load all mineral mixtures
    mineral_subst_cases = mineral_cases if mineral_cases is not None else \
        load_substitution_cases(project_table, from_fluid_mixture=False)

    # The fluid substituted logs, and the modification history, of each well
    results: dict[str, list[str]] = {}
    mod_histories: dict[str, str] = {}
    # Iterate over all fluid substitution cases:
    for fsc in fluid_subst_cases:
        print('\n-----------------------------------------------------------------------------' )
        mod_history = f'\nRunning fluid substitution in well {fsc.well}, in interval {fsc.interval}, with tag={fsc.tag}\n'
        if verbose:
            print(mod_history)

        # Check if this well | interval pair is among the mineral cases
        msc = None
        for _msc in mineral_subst_cases:
            if _msc.well == fsc.well and _msc.interval == fsc.interval:
                msc = _msc
        if msc is None:
            err_txt = f'There is no mineral case listed in {table_name} that matches well {fsc.well} and interval {fsc.interval}'
            print_info(err_txt, 'error', logger, raiser='IOError')

        # Check if the well exist
        if fsc.well.upper() not in list(wells.keys()):
            err_txt = f'There is no well {fsc.well} among the input wells'
            print_info(err_txt, 'error', logger, raiser='IOError')

        # Extract current well from the input
        well = wells[fsc.well.upper()]
        well_logs = results.setdefault(fsc.well.upper(), [])

        # Prepare the well to be used as input for the fluid and mineral elastics calculation.
        # The fluid substituted logs are copies of the logs of the well, masked with the arrays of well.dict(), so
        # the logs of the well itself must be harmonized (well.dict() harmonizes copies only)
        well.harmonize_logs()
        well_dict = well.dict()

        # Add the necessary keys needed to calculate the mineral properties
        for _new_key, _log_type in zip(['vp', 'vs', 'rho'], ['P velocity', 'S velocity', 'Density']):
            well_dict[_new_key] = well_dict[log_table[_log_type]]

        # Get the cut-off rule that corresponds to this specific well and interval pair
        interval_rule = working_intervals.get_cutoff_rule(fsc.interval, fsc.well)

        # The lithology of this case: its named cutoffs, else the default lithology_cutoffs, else the whole interval
        if fsc.cutoffs is not None:
            if fsc.cutoffs not in cutoffs:
                err_txt = 'The cutoffs {} of well {}, interval {} and tag {} is not among the given cutoffs: {}'.format(
                    fsc.cutoffs, fsc.well, fsc.interval, fsc.tag, ', '.join(cutoffs) or 'None')
                print_info(err_txt, 'error', logger, raiser='IOError')
            case_cutoffs = cutoffs[fsc.cutoffs]
        else:
            case_cutoffs = lithology_cutoffs

        # Calculate the interval mask given the interval rules and input data
        interval_cutoffs = Cutoffs([interval_rule])
        interval_mask = interval_cutoffs.create_mask(well_dict)

        if case_cutoffs is None:
            local_mask = interval_mask
        else:
            # Make a copy of the case_cutoffs so that you can modify this local version of it
            local_cutoffs = deepcopy(case_cutoffs)
            # Add the interval_rule to these cutoffs
            local_cutoffs.append([interval_rule])
            # And calculate the mask. This mask identifies the lithology defined by the case_cutoffs (hopefully sands)
            # within this interval
            local_mask = local_cutoffs.create_mask(well_dict)

        # In the unit-ignorant version of the dictionary, used by the mineral elastic calculation,
        # apply the interval mask
        # (Remember that we cant apply the input lithology_cutoffs, as we then typically only keep sands and remove the shale)
        well_dict_wo_units = {_key: _value.magnitude[interval_mask] if isinstance(_value, Q_) else _value[interval_mask] for _key, _value in well_dict.items()}

        # Print the log parameters and their length before and after applying the mask
        if verbose:
            print(list(well_dict_wo_units.keys()))
        mod_history += ' -Interval rule: {}\n'.format(interval_rule)
        for _key in list(well_dict_wo_units.keys()):
            if _key == 'md':
                mod_history += ' -{}: length before & after mask; {} & {}\n'.format(_key,
                    len(well_dict[_key]), len(well_dict_wo_units[_key]))
                mod_history += ' -MD data now covers: {} to  {}\n'.format(well_dict_wo_units[_key][0], well_dict_wo_units[_key][-1])

        # Extract the burial depth to this specific substitution case
        # When the interval occurs more than once in the well, it is the thickness weighted mean of their mid depths
        bd = working_intervals.get_mid(fsc.interval, fsc.well)

        # Calculate the fluid elastic properties ('well_dict_wo_units' is not used in this calculation)
        mod_history += fsc.calc_elastics(well_dict_wo_units, bd, pvt_table=pvt_table, verbose=verbose)

        # Calculate the mineral elastic properties ('bd' is not used in this calculation)
        mod_history += msc.calc_elastics(well_dict_wo_units, bd, verbose=verbose)

        # Now that we have calculated the fluid and mineral elastics, we can apply the initial cutoff on these
        # results.
        # Because we previously masked out everything outside our interval, we now identify the lithology within
        # this interval that matches the initial cutoff (hopefully sands)
        # To do that, we first create a data set that just contain the data needed by the cutoff rule
        if case_cutoffs is None:
            lithology_mask = np.ones(len(well_dict_wo_units['vp']), dtype=bool)
        else:
            _data = {_param.lower(): well_dict_wo_units[_param.lower()] for _param in case_cutoffs.cutoff_params}
            # Then we calculate the mask
            lithology_mask = case_cutoffs.create_mask(_data)
        mod_history += ' -Cutoffs: {}\n'.format('None (whole interval)' if case_cutoffs is None else
                                                (case_cutoffs.name or str(case_cutoffs)))


        # check consistency of input data
        # if verbose:
        if False:
            print('INPUT:')
            print('  Vp: ', type(well_dict['vp']), len(well_dict['vp'][local_mask]))
            print('  Vs: ', type(well_dict['vs']), len(well_dict['vs'][local_mask]))
            print('  Rho: ', type(well_dict['rho']), len(well_dict['rho'][local_mask]))
            print('  Porosity: ', type(well_dict[log_table['Porosity']]), len(well_dict[log_table['Porosity']][local_mask]))
            print('  Initial bulk: ', type(fsc.initial_bulk_gpa), len(fsc.initial_bulk_gpa[lithology_mask]))
            print('  Initial density: ', type(fsc.initial_density_gcc), len(fsc.initial_density_gcc[lithology_mask]))
            print('  Final bulk: ', type(fsc.final_bulk_gpa), len(fsc.final_bulk_gpa[lithology_mask]))
            print('  Final density: ', type(fsc.final_density_gcc), len(fsc.final_density_gcc[lithology_mask]))
            print('  Mineral bulk: ', type(msc.final_bulk_gpa), len(msc.final_bulk_gpa[lithology_mask]))

        if verbose:
            print(mod_history)

        # Notice the use of the 'local_mask' on the well logs, while the 'lithology_mask' is used on the calculated
        # elastic properties
        # Double check that their length matches
        n_1 = len(well_dict['vp'][local_mask])
        n_2 = len(fsc.initial_bulk_gpa[lithology_mask])
        if n_1 != n_2:
            err_txt = 'Length of the masks does not match: {} vs. {}'.format(n_1, n_2)
            print_info(err_txt, 'error', logger, raiser='IOError')

        # Now run the fluid substitution
        _vp_2, _vs_2, _rho_2, _k_2 = gassmann_vel(
            well_dict['vp'][local_mask].to('m/s').magnitude,
            well_dict['vs'][local_mask].to('m/s').magnitude,
            well_dict['rho'][local_mask].to('g/cc').magnitude,
            fsc.initial_bulk_gpa[lithology_mask],
            fsc.initial_density_gcc[lithology_mask],
            fsc.final_bulk_gpa[lithology_mask],
            fsc.final_density_gcc[lithology_mask],
            msc.final_bulk_gpa[lithology_mask],
            well_dict[log_table['Porosity']][local_mask].magnitude
        )

        # Create new vp, vs and rho logs based on copies of the input logs, and replace the original
        # values with the fluid substituted values only where the combined mask of interval and cutoffs are True
        for _type, _result, _result_units in zip(['P velocity', 'S velocity', 'Density'], [_vp_2, _vs_2, _rho_2], ['m/s', 'm/s', 'g/cc']):
            _log = well.get_log_curve(log_table[_type])
            _units = _log.units

            # Create a new name for the fluid substituted log, <log>_fs, or <log>_<tag>
            _suffix = fs_suffix(fsc.tag)
            _name = '{}_{}'.format(_log.name, _suffix)

            if _name not in well_logs:
                # The first case of this run that creates this log in this well.
                # It should not exist from before, unless we're allowed to overwrite it
                if _name in well.get_log_names and not overwrite:
                    err_txt = 'The log {} already exists in well {}'.format(_name, well.name)
                    print_info(err_txt, 'error', logger, raiser='IOError')
                # Start from a fresh copy of the input log
                fs_log = _log.copy(_suffix)
                well.add_log(fs_log, if_log_exists='overwrite')
                well_logs.append(_name)
            else:
                # Another interval of the same well and tag, modify the fluid substituted log
                fs_log = well.get_log_curve(_name)

            # Now replace the original with the fluid substituted results
            fs_log.data[local_mask] = Q_(_result, _result_units).to(_units)

        mod_histories[fsc.well.upper()] = mod_histories.get(fsc.well.upper(), '') + mod_history

    # Save the wells if we have asked for it
    if save_result_folder is not None:
        for _well_name in results:
            write_fs_las(wells[_well_name], save_result_folder, result_file_postfix, overwrite=overwrite,
                         mod_history=mod_histories[_well_name])

    return results


def fs_suffix(tag: str | None) -> str:
    """
    Returns the suffix added to the log names of the fluid substituted logs. 'fs' when there is no tag, else the tag
    """
    return 'fs' if tag is None or str(tag).strip() == '' else str(tag).strip()


def write_fs_las(well: Well, folder: Path | str, postfix: str | None = 'FS', overwrite: bool = False,
                 mod_history: str = '') -> str:
    """
    Writes the well to <folder>/<WELL NAME>_<postfix>.las, and returns the file name
    """
    _tag = '' if postfix is None or postfix == '' else '_{}'.format(postfix)
    _file_name = os.path.join(folder, '{}{}.las'.format(well.name, _tag))
    print('Saving to {}'.format(_file_name))
    well.header.modification_history += mod_history
    well.write_las(_file_name, overwrite=overwrite)
    return _file_name

class InteractiveFluidSub:
    """
    A button, and a dialog, for a 'naiv' fluid substitution of the selected LithoFluid in a LithoFluidsTable.
    A new row is added below the selected row, with the name given in the dialog (by default <OLD_NAME>_hc), and the
    Vp, Vs and Rho from LithoFluid.fluid_sub(). The rest of the new row, e.g. the standard deviations, is copied from
    the selected row, which is left as it is.
    Nothing happens unless exactly one row is selected.
    """
    def __init__(self,
                 cds: ColumnDataSource,
                 litho_fluids: LithoFluids | None = None,
                 update_table: Callable | None = None):
        """
        :param cds:
            ColumnDataSource of the LithoFluidsTable
        :param litho_fluids:
            The LithoFluids of the LithoFluidsTable, used for finding the quasi 2D litho fluids, which can't be fluid
            substituted. The new litho fluid is added to it
        :param update_table:
            Called after a row has been added
        """
        self.cds = cds
        self.litho_fluids = litho_fluids
        self.update_table = update_table
        self.new_name = TextInput(title='Name of the new litho fluid')
        # The default values of LithoFluid.fluid_sub()
        self.s_w1 = Spinner(title='Initial water saturation', value=1., low=0., high=1., step=0.05)
        self.s_w2 = Spinner(title='Final water saturation', value=0.2, low=0., high=1., step=0.05)
        self.hc = Select(title='Hydrocarbon', value='oil', options=[_x for _x in default_fluids if _x != 'brine'])
        self.mineral = Select(title='Mineral', value='quartz', options=list(default_minerals))
        self.selected = Div()
        self.message = Div(styles={'color': 'red'})
        self.dialog = None

    @property
    def selected_row(self) -> int | None:
        indices = self.cds.selected.indices
        return indices[0] if len(indices) == 1 else None

    def _is_quasi_2d(self, row: int) -> bool:
        if self.litho_fluids is None or row >= len(self.litho_fluids):
            return False
        _lf = self.litho_fluids.litho_fluids[row]
        return any(isinstance(_x, Callable) for _x in [_lf.vp, _lf.vs, _lf.rho])

    def substitute(self, s_w1: pint.Quantity, s_w2: pint.Quantity, hc: dict, mineral: dict, name: str) -> str | None:
        """
        Adds a new row, below the selected row, with the results of the fluid substitution of the selected row.
        The table is left as it is if it fails

        :param s_w1:
        :param s_w2:
        :param hc:
        :param mineral:
            See LithoFluid.fluid_sub()
        :param name:
            Name of the new litho fluid
        :return:
            None, or a description of why it failed
        """
        row = self.selected_row
        if row is None:
            return 'Select one litho fluid in the table'
        if self._is_quasi_2d(row):
            return 'Litho fluid {} is quasi 2D, and can not be fluid substituted'.format(self.cds.data['name'][row])

        data = self.cds.data
        name = name.strip()
        if len(name) == 0:
            return 'The new litho fluid must have a name'
        # The model table finds its litho fluids by name, so the name must be unique
        if name.lower() in [str(_x).lower() for _x in data['name']]:
            return 'There is already a litho fluid named {}'.format(name)

        litho_fluid = LithoFluid(name=data['name'][row], vp=Q_(data['vp'][row], 'm/s'), vs=Q_(data['vs'][row], 'm/s'),
                                 rho=Q_(data['rho'][row], 'g/cm**3'))
        fail_txt = 'The fluid substitution of {} failed, its porosity is zero or undefined. Is its density the same ' \
                   'as the mineral density?'.format(litho_fluid.name)
        try:
            result = litho_fluid.fluid_sub(s_w1, s_w2, hc, mineral)
        except ZeroDivisionError:
            return fail_txt
        if result.name == litho_fluid.name:  # fluid_sub() has given a warning, and done nothing
            return 'No fluid substitution of {} is done, as it is denser than the mineral, which gives a negative ' \
                   'porosity. A negative porosity gives wrong results, which can still look believable, e.g. a ' \
                   'density that increases when brine is replaced by gas.'.format(litho_fluid.name)
        values = {'vp': float(result.vp.to('m/s').magnitude), 'vs': float(result.vs.to('m/s').magnitude),
                  'rho': float(result.rho.to('g/cm**3').magnitude)}
        if not all(isfinite(_x) for _x in values.values()):
            return fail_txt

        values['name'] = name
        new_data = {_key: list(_column) for _key, _column in data.items()}
        for _key, _column in new_data.items():
            _column.insert(row + 1, values.get(_key, _column[row]))
        # update_table() matches the rows with the litho fluids by their position
        if self.litho_fluids is not None:
            result.name = name
            _litho_fluids = list(self.litho_fluids.litho_fluids)
            _litho_fluids.insert(row + 1, result)
            self.litho_fluids.litho_fluids = _litho_fluids
        self.cds.data = new_data
        if self.update_table is not None:
            self.update_table()
        return None

    def _show_selected(self):
        row = self.selected_row
        if row is None:
            self.selected.text = 'Select one litho fluid in the table'
            return
        self.selected.text = 'Litho fluid: <b>{}</b>'.format(self.cds.data['name'][row])
        self.new_name.value = '{}_hc'.format(self.cds.data['name'][row])

    def _open_dialog(self):
        if self.selected_row is None:
            print_info('Fluid substitution needs exactly one selected litho fluid', 'warning', logger)
            return
        self._show_selected()
        self.message.text = ''
        self.dialog.visible = True

    def _apply(self):
        if self.s_w1.value is None or self.s_w2.value is None:
            self.message.text = 'All values must be given'
            return
        error = self.substitute(
            Q_(self.s_w1.value, ''),
            Q_(self.s_w2.value, ''),
            default_fluids[self.hc.value],
            default_minerals[self.mineral.value],
            self.new_name.value)
        self.message.text = '' if error is None else error
        self.dialog.visible = error is not None

    def _close_dialog(self):
        self.dialog.visible = False

    def draw(self) -> tuple:
        """
        :return:
            The button that opens the dialog, and the dialog, which must be added to a layout to be available
        """
        self.cds.selected.on_change('indices', lambda attr, old, new: self._show_selected())

        apply = Button(label='Apply', button_type='success')
        apply.on_click(self._apply)
        cancel = Button(label='Cancel')
        cancel.on_click(self._close_dialog)
        self.dialog = Dialog(
            title='Fluid substitution',
            content=column(self.selected, self.new_name, row(self.s_w1, self.s_w2), row(self.hc, self.mineral),
                           self.message, row(apply, cancel)),
            visible=False,
            close_action='hide')

        button = Button(label='Fluid sub', button_type='success')
        button.on_click(self._open_dialog)
        return button, self.dialog
