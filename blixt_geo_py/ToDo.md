**ToDo**

###### 2022-10-10

Add the following usages to the different introduction notebooks
 - Depth trends, and how to use them
 - Checkshots
 - well paths
 - EEI
 - models

##### 2022-12-15

~~Modify and generalize the import of data to a Block and to a Well so that we don't need to have both read_las() and read_log_data()~~ 


##### 2023-03-15
~~Modify the Param data class rp_core, so that it follows the "standard" used in the LogCurve object (e.g. "data" vs, "value").~~

~~We could think about adding a "style" element to both LogCurve, Well & Param classes, so that we are less dependent on using the "template" dictionary everywhere.~~

~~Look into the possibility of using calculated masks, using calc_mask(), and their name & description, instead of sending around cutoffs and cutoff strings. 
Many functions could use a mask, and its description, as input. See blixt_rp.rp_utils.calc_toc.calc_toc() as example~~

##### 2023-03-20
~~Move LogCurve class in to well.py~~

~~Get rid of the "AttribDict" thing~~

~~Make "start", "stop", and "step" mandatory items of the LogCurve object too~~

~~Add a "write_las" function to both LogCurves, Blocks, and Wells (one lasfile per block)~~

#### 2025-11-10 
~~Move rp_core.py functions to rp_core_new and let them use Pint instead of params~~ The fix is now in rp_core.py

Figure out why the LithoFluidsTable doesnt work in avo_chi_plotter.py

~~Merge the WorkingIntervalsTable of core.py into the add_strat_table() in log_plotter.py~~ (add_strat_table() takes a dict, as before, an Intervals or a WorkingIntervalsTable, the last two with well_name=. With a WorkingIntervalsTable, e.g. CrossPlotter.interval_table, the Show checkboxes are linked both ways in the browser, see link_shown_intervals(). The table columns and the color formatter come from WorkingIntervalsTable.strat_table_columns() and color_formatter(). Test in test_log_plotter.test_strat_table_from_working_intervals)

~~Try to replace the python callback that is used for line adding / removal in the different Tables to a CustomJS callback~~

### 2025-12-30
~~Update models.py so that we don't need both the older Model and Layer class AND the newer ModelTable and ModelLayer
(Merge)~~

### 2026-02-03
Use the lasio package to deal with reading and writing .las files instead of self-built programs. It can read wrapped 
files and will be updated to deal with las 3 format that is coming.
~~Use the Agile Geoscience bruges library for wavelets, filters and rock physics instead of self-built programs. It is no
longer developed from Agile Geoscience, but it is maintained by volunteers (seldomly). Write a wrapper so that it takes 
pint units into use.~~ 

### 2026-10-29
- ~~Clean up / Remove all the unused "calc_stats" functionality - it is only obstructing~~
- ~~Make Project to ignore the "Use well" (Yes/No) column in the project_table.xlsx, and instead specify in the call which wells to use~~ (Project.load_wells())
  - ~~Make this optional, so that the old method still works~~
- ~~Take use of the new environmental variable "show_plots" in all unit tests that creates plots~~ (unit_tests/plot_settings.py)
- ~~Figure out how to use the de_trend functionality in calc_statistics, and apply it~~ 
- ~~Remove the dependency of the old "convert_data" function~~ (replaced by pint)
- Put pint into proper use throughout the code
- In rp_core.py and rp_wrapper.py clarify which type of pressure the functions depend on, effective or pore pressure. And CORRECT any mistakes
- ~~Let Claude have a look at project.py, fix weak code and suggest that Project also should set up a results folder ("results_folder")~~
- ~~Port plot_rp and test_rp to the current Well API~~
- ~~Move handle_template, default_templates and get_from_template into the Template class~~ (Template.from_dict(), 
  Template.plot_settings() and Template.default_templates())
- ~~Fix the "Models must be owned by only a single document" error when making several bokeh plots~~ (default_tools())
- ~~Remove fluids.py, minerals.py and rp_core.run_fluid_sub()~~ (replaced by fluids_and_minerals.py and 
  fluid_substitution.py)
- calc_elastics.calc_ai_around_top() fails without templates, as the default templates lack 'Impedance', 
  'P velocity' and 'Density'
- ~~StatsCalculation.well_style() reads line_color, but the well colour from the project table is in fill_color~~
- ~~Port test_masking to the current Well API~~
- ~~Let masks.create_mask() accept limits without units, and stop its false warning for lists of pint Quantities~~
- ~~Remove the pre-pint Param class (param.py)~~
- ~~Fix the creation_date and modification_date of Header~~ (part of replacing AttribDict)
- ~~Port, or mark as old, the code that uses the old Well API (Well.block)~~ (test_io, test_plots and 
  helpers.plot_one_column() are ported)
  - ~~Delete, or port, the code that is marked "OLD Well API": io.write_las(), calc_elastics.test_calc_elastics(), and
    the commented out code in well.py~~ (deleted)
- ~~Let LogTable handle mixed single log names and lists of log names, so that read_las() can read them~~
- ~~Cutoffs.use_log_table() does not support multi log LogTables~~
- test_well and test_plot_logs read las files from T:\ and OneDrive, and one test waits for input()
- ~~LogPlotter.add_cutoffs_table() is called with a 'rules' argument it does not have (test_plot_logs)~~
- ~~unit_tests/main.py imports test_models, which it can't find~~ (unit_tests/main.py is deleted, its tests are moved to core/main.py)

### 2026-11-02
- ~~Add a new Bokeh interactive tool that can do a "naiv" fluid substitution  on a selected LithoFLuid in a LithoFluidTable. It is actually initiated in InteractiveFluidSub in fluid_substitution.py~~ (the "Fluid sub" button of LithoFluidsTable)
- ~~Add an option to not display the well synthetics in the compare_synth_with_seismic~~ (already there, ignore_well_synth)
- ~~Allow StatsCalculation to be run without cutoffs, so that it simply calculates the statistics of a whole interval, regardless of lithology~~ (cutoffs is now optional, and comes after log_table)
- ~~Make a fix so that everywhere a Multi log LogTable is used where it is not supported, we raise a warning and just take the first of the given logs~~ (asks the user for the index of the log to use instead, LogTable.select_log() and LogTable.single_log())
- ~~If there are more than 5 intervals in plot_logs_vs_burial_depth(), split the plot into one figure per 5 intervals~~ (max_intervals)
- ~~StatsCalculation() doesn't handle the case where one interval is repeated but with different cutoffs (e.g. one for sand, and one for shale), or maybe the case I was testing didn't have any data for one of the cutoffs?~~ (each needs its own suffix)
- ~~Calibrate the Gardner equation (rho = a * Vp^b), within each interval and cutoff range (do it by taking the natural logarithm, then you get a linear regression problem)~~ (StatsCalculation.gardner(), save_gardner(), plot_gardner() and read_gardner())

### Collected in-code ToDo's
Collected on 2026-11-03. Each item gives the file (relative to this folder), the line, and the class / function it belongs to. The line numbers will drift as the code changes, so trust the class / function name over the line number. The original comments are still visible in commit 8f67956.

- `analysis/calc_elastics.py:121`, calc_ai_around_top(): Check that axes never are used as input. The commented out check of the axes is still in the code here
- `core/core.py:2219`, LithoFluid.fluid_sub(): Insert a test of k_dry
- `core/core.py:2539`, LithoFluidsTable.draw.update_table_function(): I suspect this doesn't work correctly when adding a new row when we're having a Quasi 2D litho fluid
- `core/log_curve.py:638`, LogCurve.take_sampling_from(): Make sure this works correctly for log curves of different sampling and start and stop!
- `core/log_curve.py:1259`, LogCurve.de_trend(): Here the self.min & max function have lost their units?!
- `core/models.py:152`, plot_1d(): We have said that the realize function need resolution in time domain - but it is not fully consistent. See the two items marked REALIZATION below
- `core/models.py:231`, plot_1d(): The realization returns the twt, but the y axis is labelled 'Z [m]'. A commented out 'TWT [s]' label is still in the code here
- `core/models.py:293`, plot_wiggles(): We can make the 'distance between min & max' more robust, so that it works more correctly for "non-symmetric" wedge models
- `core/models.py:469`, plot_wiggles(): The Z position of the annotation is not entirely correct, as we have hard-coded it to use the first vector of the Z array
- `core/models.py:1244`, Model.realize_model(): REALIZATION: What about models in TWT?
- `core/models.py:1256`, Model.realize_model(): REALIZATION: Calculation of this_z. A commented out alternative is still in the code here
- `core/models.py:1469`, ModelTable.realize(): Sometimes I get a "TypeError: float() argument must be a string or a real number, not 'datetime.datetime'" when using this_rho.magnitude here. But when I first write it out, it doesn't occur??!!
- `core/models.py:1548`, ModelTable.draw.update_table_function(): It doesn't seem to catch if I change name of a layer correctly. The names are updated in the table, but if I by mistake had several layers with the same name and case, I can't fix that interactively
- `core/models.py:1601`, ModelTable.draw.update_table_function(): Unsure if the name of the lithofluid will update correctly
- ~~`core/models.py:1948`, LaminarModel.draw_2d(): The lateral resolution selector (dx_selector) was just inserted. Needs work to be put in use~~
- ~~`core/models.py:2021`, LaminarModel.draw_2d(): Tried to plot the physical x axis range when dx is given. It works (the commented out code is still here), but adds two follow-up problems: 1. The x-axis range does not update when we change dx interactively. 2. The trace-index selector needs to be updated too~~
- ~~`core/models.py:2453`, FaultModel.__init__(): We are moving the parameters dx and n_traces to the mother LaminarModel object~~ (dx is moved; n_traces is still in FaultModel)
  draw_2d() has a dX selector (None, 5, 12.5, 25, 50, 100 m) that sets the lateral distance between the traces. With None the lateral axis is the trace index, as before. Otherwise the traces are centered at trace_index * dX, and the x-axis range, the vertical trace line and the labels of the trace selector follow the selected dX. FaultModel uses the same selector (without None) and re-builds the fault when dX changes
- `core/models.py:2782`, tuning_wedge_analysis(): Double check that it should be domain='TWT' in the call to build_wedge()
- `core/models.py:2870`, laminar_model_analysis(): Try using a shared y axis for the wiggle and model axes
- `core/models.py:3245`, update_1d_model_function(): Handle the situation when a case is removed. Only adding a new case is handled, for now
- `core/models.py:3314`, update_2d_model_function(): Handle the situation when a case is removed. Only adding a new case is handled, for now
- `core/seismic.py:104`, SeismicTraces: Suggested major re-write: Rename this to something like "SeismicSection", and make StochasticSyntheticTraces and AvoAmplitudes methods of this class. Add more attributes, e.g. "incident_angle", "chi_angle" which can be used for near, mid and far-stacks and so on. Also add a model as a non-mandatory attribute, so that the seismic section can be calculated from this model. Also, make the output seismic sections from models.py of this type
- `core/seismic.py:303`, AvoAmplitudes.calc_eei(): The model parameter: Maybe we should restrict ourselves to LaminarModel and WedgeModel only
- `core/seismic.py:413`, AvoAmplitudes.calc_amplitudes(): The model parameter: Maybe we should restrict ourselves to LaminarModel and WedgeModel only
- `core/seismic.py:751`, AvoAnalyzer.cds(): At present, the AvoAnalyzer cant handle name changes of the points
- `core/seismic.py:1824`, seismic_data_plot(): The seismic seems upside down! (the p.image() call)
- `core/well.py:647`, Well.dict(): Is the depth (= md) log needed in the dictionary? It is commented out, and marked as "TESTING WITHOUT IT"
- `core/well.py:960`, Well.calc_blocked_litho_fluids(): The order of vp, vs, and rho must match the columns of the plot!
- `core/well.py:987`, Well.calc_blocked_litho_fluids(): Seems like the litho_fluids doesn't pick up the STD when running the one_d_model() method
- `io/io.py:1053`, read_sums_and_averages(): Make it skip empty rows
- `io/io.py:1684`, read_petrel_checkshots(): Build in a check to see what the time units are! Now we assume it is in ms. If we correct this, then make sure every usage of read_petrel_checkshots is updated
- `io/io.py:1764`, read_well_headers(): Handle the replaced xml code too (the '<key AAAA> BBBB </key>' sections are now replaced and ignored)
- `io/io.py:1768`, read_well_headers(): Find any strings specifying a lat / lon (e.g 65°55'1.6900"N) and replace with deg, min, sec. A commented out regular expression is still in the code here
- ~~`io/io.py:2225`, well_reader(): well_dict.add_section() will probably fail. Test and compare with 'original' converter~~ well_reader() is replaced by read_las_file(), which uses lasio
- ~~`io/io.py:2295`, well_reader(): Some las files contain names enclosed in " ", and these names can contain spaces (see S:\Well\Wells_Norway\QUAD_35\35_4-3\Petrophysics\Interpretation\35_4-3_CPI_OUT_2022-11-06.las). And we need to be smart to separate out these somehow. It is done in not-so-smart way in read_petrel_checkshots()~~ well_reader() is replaced by read_las_file(), which uses lasio
- `io/io.py:2375`, well_excel_reader(): Make it possible to add units and description to data read from Excel files too
- `io/io.py:2433`, interpret_cutoffs_string(): This function can be *REMOVED* because the new CutoffRule and Cutoffs can be generated directly from a string
- `plotting/avo_chi_plotter.py:246`, create_mc_avo_plot(): Do a complete re-write of this function utilizing a 2 layer LaminarModel instead. And after AvoAnalyzer is ready, use that functionality to plot the AVO curves
- `plotting/avo_chi_plotter.py:264`, create_mc_avo_plot(): Try using the new LithoFluidsTable object in core.py instead of create_litho_fluids_table(). It doesn't interact well with the other objects. Needs to be checked. The commented out attempt is still in the code here (see also 2025-11-10)
- ~~`plotting/cross_plotter.py:226`, DataSource.units(): Maybe we should remove '_value is not None', all our data should have units?~~ No, the 'mask' column has no units
- `plotting/cross_plotter.py:288`, DataSource.calc_mask(): Implement calc_mask(), it is only an empty stub
- `plotting/cross_plotter.py:971`, CrossPlotter.drop_down_menus(): The selectors for color axis, marker and legend needs fixing before they can be used properly
- ~~`plotting/cross_plotter.py:1044`, CrossPlotter.add_data_source_style(): Make the 'order' function work~~ Done, each data source now has its own renderer, and the Order column of the style table reorders them. The old attempt failed because of a bug in its sort, and because reordering the rows makes the swatches of a `legend_group` legend stale, not because of how Bokeh draws
- `plotting/helpers.py:105`, plot_one_column(): fill_between only work when the templates of the data to plot contain min and max value limits
- `plotting/helpers.py:128`, plot_one_column(): Now we take the first log of each log type, generalize this so that it by default takes the first, but can plot all or one specific
- `plotting/helpers.py:664`, annotate_plot(): Remove the hardcoded cyclic coloring of intervals when needed
- ~~`plotting/log_plotter.py:884`, add_strat_table(): Rewrite to reuse the WorkingIntervalsTable class (see also 2025-11-10)~~ Done, see 2025-11-10
- `plotting/plot_logs.py:174`, plot_chi_rotation(): 1. Check that the logs have the same length and step. 2. The center of the Chi line must update after changing zoom or recalculating the EEI. 3. Create a Class for this. 4. Plot the uncertainty in log AI vs. log GI plot
- `plotting/plot_logs.py:1295`, plot_trends(): We need a x0 for each log type
- `rp/rp_core.py:17`, module level: Make sure that we are certain about the usage of confining and effective pressure, in the whole of rp_core.py (see also 2026-10-29)
- `rp/rp_core.py:1103`, gassmann_vel(): Allow a mask to only do the fluid substitution where the mask is True
- `rp/rp_wrapper.py:387`, rpt_phi_sw(): Insert a test so that 'float' isn't used on the input variables that are arrays or lists
- `unit_tests/test_models.py:133`, TestCase.test_plot(): There is a collision between the "old" and "new" model layers, and the sample_rate
- `unit_tests/test_models.py:143`, TestCase.test_ntg(): This raises an AttributeError. 'Layer' object has no attribute 'ntg'. It is because the Layer has no attribute 'target' on initialization now. To create a 'target' layer we need to have two layers, one base case and one perturbed case, for the same layer. The "old" model interface and plotting will not be able to handle this right now
- `unit_tests/test_models.py:207`, TestCase.test_quasi2d(): At the moment, quasi2d models will likely fail when combining a varying thickness with NTG separate from 1 when Voigt Reuss Hill average is set to False
- `unit_tests/test_plot_logs.py:388`, TestPlot.test_plot_wiggles(): This needs to be rewritten to fulfill the requirement that the CDS is mandatory (the Line() call)
- `unit_tests/test_well.py:387`, WellTestCase.test_one_d_model(): CONTINUE HERE, make sure we actually get a working model out from one_d_model()
- `utils/curve_fitting.py:457`, outlier_weights(): Maybe this method (method=None) removes to much data?? Try using the std
- `utils/masks.py:41`, create_mask(): Force data and limits to be pint Quantities
- `utils/masks.py:61`, create_mask(): The special handling of data in units of 'fract' is a work around, which I hopefully can avoid in the future
- `utils/masks.py:65`, create_mask(): But what if the data is not a pint.Quantity? How do we deal with that? Need to strengthen this. Maybe require that both data and limits are pint.Quantities?
- ~~`utils/signal_analysis.py:71`, smooth(): The window parameter could be the window itself if an array instead of a string~~ Not necessary now
- ~~`utils/utils.py:32`, find_value(): The docstring ended in "But can return the nearest min or max, ... or TODO". Finish the description, or add further 'snap_to' options~~

### 2026-11-03
- ~~I'm a bit suspicious that the plot_logs_vs_burial_depth() isn't using the correct burial depth. The error could be in the calculation of the burial depth, or in the handling of it in this plot function~~  Looks correct after an extra indepth look
- ~~In LaminarModel, the name of the model should be displayed on the top of the Bokeh plot~~ (draw() and draw_2d() return it as a Div, which the calling layout must place above the grid)
- ~~"Add row" function in LithoFluidsTable should not add a new LithoFluid with the same name as an already existing LithoFluid in the table. If it creates a duplicate, add a number to its name~~ Not important
- ~~Modify the "Fluid sub" button of the LithoFluidsTable so that it instead creates a new LithoFluid based on the selected one, and give the user the possibility to set its name (default: <OLD_NAME>_hc)~~ (the new row is added below the selected one)
- ~~Make the Gardner calibration plots behave the same way as the plot_logs_vs_burial_depth()~~
- ~~Create a similar plot as plot_gardner() but which plots acoustic impedance (Vp*Rho) against Vp/Vs. No regression is needed, only plot the data~~ (StatsCalculation.plot_elastics())
- ~~Is the "Update" button in the LithoFluidsTable really necessary?~~  Edited cell values still need "Update"
- ~~The title of the 1D model synthetic in compare_synth_with_seismic() doesn't update when shifting the model Case~~ (the synthetic now also follows the Case, without pressing "Update")

### 2026-11-05
- ~~When plotting rdep & rmed in PL1294S.py (plot_well_logs()), they don't show up! Could it be a weakness in WellPlotter?~~ (unit_tests/test_log_plotter.py, test_well_plotter_resistivity_log_scale() plots den & neu, and rdep, rmed & rsha on a log scale, from Well D)
- ~~In WellPlotter, add the title centered over all columns, instead of one at each column~~ (LogPlotter.draw(title=...) returns the title as a Div above the gridplot. add_strat_table(), add_settings() and select_line() find the gridplot below it with get_grid_plot())
- ~~Plot model layer names (f.ex. in compare_synth_with_seismic() and LaminarModel) in separate plot column just like the working intervals are plottet~~
  Show the base case layers of a model as colored boxes with their names, in a narrow 'LAYERS' column next to the model synthetic, in LaminarModel.draw(), LaminarModel.draw_2d() and compare_synth_with_seismic(). The boxes follow the model when it is updated from the model table, and the selected trace in a quasi 2D model. As in the working intervals table, editing a layer's color or name in the model table changes its box directly (models.layer_names_data(), models.add_layer_names() and models.link_layer_names())

### 2026-11-11
- ~~I need a 'compare_model_with_well()' plot, which is similar to the 'compare_synth_with_seismic()', but it has no seismic plot columns. It should plot one column for the working intervals, one plot column per selected variable (Vp, Vs, Rho, AI or Vp/Vs, user selects) in the middle where the well log data is plotted together with the model data using the same scale, and then the model layers on the far right~~ (plot_logs.compare_model_with_well(), the variables are selected with its 'variables' argument)
- ~~Rewrite Intervals object so that it can contain multiple intervals with the same name. Need to add test data for it. Also make sure that to fix the code that uses Intervals if there are changes in the API.~~ An interval can occur more than once in a well: Intervals.get_intervals() returns all occurrences, and get_cutoff_rule(), get_mid() and distance_to_top() cover all of them. The blocked 1D model gives them one shared LithoFluid. Test data in test_data/RepeatedIntervals.xlsx, tests in test_core.RepeatedIntervalsTests
- ~~Move all the bokeh tests in unit_tests/main.py to the main.py in the folder of the function being tested. Just like plotting/main.py. It tests the functionality in the plotting folder using the unit tests in unit_tests~~ (all tested functionality in core, so they are moved to core/main.py, and unit_tests/main.py is deleted)
- ~~When a las file has one log (at least the DEPTH log) occurring twice in a file, my las reader misinterprets it. Either raise an Error when this happens, or make it work for that case too~~ read_las_file() keeps the first, and warns (test_io.LasTestCase.test_two_depth_curves)
- ~~In StatsCalculation, add a new input 'exclude' so that the user can exclude a specific combination of well, interval and log type. So that for example the S velocity in interval Sand E in Well_F is not included~~ (exclude=[('WELL_F', 'Sand E', 'S velocity')]. None matches any well, interval or log type, tests in test_calc_statistics.test_exclude*)
- ~~In calc_statistics, also calculate the cross correlation between the pairs: P velocity & S velocity, P velocity & Density and S velocity & Density. No need to plot it.~~ (StatsCalculation.correlations(), also written to the 'correlations' sheet by save_summary(). The RokDoc output now uses them too, instead of cutting the logs to the shortest)
- ~~Rename LithoFluid and LithoFluids 'from_excel' methods to 'from_RokDoc'~~ (from_excel() still works, but warns that it is renamed)
- ~~Add a new method to LithoFluids (and consequently to LithoFluid) that can read the StatsCalculation save_summary() output, and create LithoFluids based a given list of interval, suffix and well tuples. It should use the correlations from step above, if they exists~~ (LithoFluids.from_summary(file_name, [('Sand F', 'sand', 'All'), ...]) and LithoFluid.from_summary(). Lacking correlations get the default values, with a warning)

### 2026-11-12
- In test_laminar_q2d_model() I notice that the model isn't updating when I change LithoFluid for any of the model layers. Why is that? It needs to be fixed
- ~~I keep getting this warning when load wells using Project().load_all_wells(): WARNING: <FILE NAME>.las: Curve <CURVE NAME> occurs more than once (after any renaming). Only the first is kept~~ It is because it is a RokDoc exported las file that contains "." in the curve name, which is not LAS compatible
- ~~In plot_logs_vs_burial_depth, when there is only one well with data in an interval, don't plot the "All" wells symbol, as it hides the well symbol of the single well~~ (the "All wells" star is only plotted when more than one well has valid data of the log in the interval)

### 2026-11-16
- ~~I would like to have an interactive version of the Templates sheet of the project table. It should also include the wells with their color and symbol given in the Well settings sheet. I'd like interactive version to open in a new dialog, and be able to update other bokeh plots (the LogPlotter and the CrossPlotter) using a ColumnDataSource of plot settings. I also would like the template dialog to be able to overwrite the current settings in the project table through a save button~~ (core/templates_table.py ProjectTemplatesTable, or Project.templates_table(). widget() gives the button that opens the dialog. Link the plots with WellPlotter.link_templates(grid, table.log_cds) and CrossPlotter.link_templates(cds, table.log_cds, table.well_cds, log_types=log_types_of(wells)). allow_save=False for a static html page. Tests in test_templates_table, demo in plotting/main.py)
- ~~Next would be an interactive interface to Fluid substitution, which would take the values from Fluids, Fluid mixtures, Minerals and Mineral mixtures into one dialog, and then let you run the fluid substitution from there (using the function run_fluid_substitution() in fluid_substitution.py). The dialog should spawn a WellPlotter with Vp, Vs and Density (before and after fluid substitution), for each well. The Fluids and Minerals should be exposed in a "one-row" editable table each, whith a dropdown which selects which fluid or mineral is being shown. When happy, the user can select to export the results to one LAS file per well~~ (analysis/fluid_substitution_dialog.py FluidSubstitutionDialog, or Project.fluid_substitution_dialog(log_table, cutoffs=[sand, ...]). Needs bokeh serve. The mixture tables show only the Use = Yes rows (the others are kept on Save), with Well and Interval first as drop downs, rows colored per Well & Interval, a Cutoffs column (empty = the whole interval), and fluid mixtures without a mineral mixture in red. The mineral table follows the fluid table. Each well plot has a settings table for the line colors, and a strat table. Run uses the unsaved edits, Save writes them to the project table (with a .bak.xlsx backup), and Export writes <WELL>_<postfix>.las. run_fluid_substitution() takes fluid_cases, mineral_cases and overwrite, and returns the new log names, which are now <log>_fs without a Tag and <log>_<tag> with one. Well.write_las() is ~100 times faster. Tests in test_fluid_substitution_dialog, demo in plotting/main.py)

### 2026-12-18
- ~~Setting the well style and working intervals is not working properly in CrossPlotter. Test it first to diagnose the problem, then we can try to fix it~~ (working intervals: Well.data_source() with a LogTable dropped the MD, and the mask compared the data source names, '<well> <LogTable name>', with the well names. Now the MD is kept as 'depth', DataSource has a well_name, and CrossPlotter.depth_in_m() and point_well_names() feed the mask. Without MD the 'Apply masks' button says so. WorkingIntervalsTable.create_mask() is vectorized. Well style: the style table worked, but the Polly notebook didn't use the project's well settings, and lacked the Apply / Reset mask buttons. Tests in test_cross_plotter.test_working_intervals_mask_*)
- The model synthetics doesn't update in compare_synth_with_seismic() when updating the wavelet central frequency 
- Make sure all functions that display a bokeh DataTable can have a title. Then make that these titles are displayed wherever they are used. 
- Colouring by class: the CrossPlotter has a "Classification" colour option, but colouring the data by class isn't implemented.

### ~~Add AvoAnalyzer to compare_synth_with_seismic~~ (compare_synth_with_seismic(..., avo_analysis=True, extraction_points=None) returns (points_table, avo_figure) as two extra elements. Uses AvoAnalyzer.draw_sections() and extract_avo_from_figure() in core/seismic.py. Test in test_plot_logs.test_compare_seismic_avo_analysis)
- ~~I would like to add AVO "extraction points" to the well synthetics column (well_synth_idx) of compare_synth_with_seis(), similar to how it is done in laminar_model() in PL1294S.py~~ (the grid is then drawn with draw_ext_toolbar(), and returned as Row(gridplot, toolbar))
- ~~The extraction points should only be visible, and controllable, in the well synthetics column, but AVO curves should be extracted also from the Model synthetic and real seismic columns too, if they are present.~~ (the points can be dragged, not added. A point outside the depth range of a column gives no curve from that column. The curves follow the Backus, frequency and shift sliders and the model updates)
- ~~The extracted AVO curves should be plotted with different markers for the different columns, and with legend telling the user where it is extracted from.~~ (circle: Well synth, triangle: Model synth, diamond: Seismic. The color is the color of the point. Click a legend item to hide it)
- ~~By default we should start with two extraction points, one blue and one red.~~ (at 1/3 and 2/3 of the depth range of the model, or of the well synthetics)
- ~~We need to normalize the AVO curves, because the amplitudes are so different between the synthetic and seismic. Run a RMS normalization: A_{\mathrm{norm}}(\theta) = \frac{A(\theta)}{\sqrt{\frac{1}{N}\sum_{i=1}^{N}A(\theta_i)^2}}. Change plot title to "Normalized AVO ..."~~ (each curve, i.e. one point in one column, is divided by its own RMS over its angles, see rms_normalize() in core/seismic.py. Title "Normalized AVO at the extraction points", y-axis "Normalized amplitude (RMS)". The hover also shows the raw amplitude. AvoAnalyzer.draw_sections(normalize=False) gives the raw amplitudes)

### ~~Improve cutoffs~~
- ~~A Cutoffs object should be able to initate from a dictionary of the following format: {<Parameter>: [<Operator>, <Limit>]}, where Limit can be a list for Operators that requires that.  e.g. {'Volume': ['<', 0.5], 'Porosity': ['><', [0.1, 0.2]]}, and given an automatic, numbered, name.~~ (Cutoffs.from_dict(d, name=...) or Cutoffs(from_dict=d). Rules are named 'Cutoff 1', ... A plain limit is dimensionless; units as a third item, ['>', 3000, 'm/s'], or as a pint Quantity. Test in test_core.test_cutoffs_from_dict)
- ~~The ClassificationTable needs to be split into to two different tables (objects):~~
  - ~~One Cutoff rules table (CutoffRulesTable), initated from a list of CutoffRule's, that has the following columns: Name, Parameter, Units, Operator, Limits. The user should be able to add/remove lines~~ (core.py CutoffRulesTable: rule names are made unique, to_rules(), rule_masks(), and Add / Delete buttons that work in the browser. Test in test_core.test_cutoff_rules_table)
  - ~~One ClassificationTable that listens to the content of the CutoffRulesTable, and works like the ClassificationTable does today, but has the following columns: Name, Cutoff rules, Class, "Use as cutoff", where the Cutoff rules column allows the user to select which cutoff rules to use (multiple selection)~~ (the columns are 'Use as cutoff', Class and Cutoff rules: Name and Class are the same. The rules of a class are chosen in a multiple choice menu below the table for the selected class, and the classes follow renamed and deleted rules, in the browser. A class is the AND of its rules, and the ticked classes are combined with OR. A Cutoffs object is one class, a list of Cutoffs one class each. Used by CrossPlotter (ct_guis = rules table, classes table) and add_classification_table() in log_plotter.py. Test in test_core.test_classification_table)

### Improve the reading of LAS files:
- ~~All LAS file imports should be done through blixt_geo_py.io.io.read_las_file(), other LAS file reading methods should be removed~~ (already the case: read_las_file() is the only place lasio is used)
- ~~The main entry point for reading a LAS file should be through the Well object, and its method read_las().~~ (Well.read_las() does the reading, and returns the well_dict of read_las_file())
- ~~Currently, the Well uses the LogCurve's read_las() method, but it should be done in reverse~~
  - ~~The read_las() of LogCurve should create a new Well, use Well.read_las(), take the values of the desired LogCurve object and throw away the Well object~~ (log_curve.read_las() is now a thin wrapper, with the same signature and output)
- ~~The 'rename_logs' should also accept the project_table file (str) as input, and read the renaming conventions there~~ (io.rename_logs_from_project_table(): the 'OLD->new' entries in the 'Well logs' row(s) of that las file. The same rule is used by project_wells_new(), via _rename_string_of_row())
- ~~All LAS files should have a depth parameter, typically called 'dept', which should be measured depth ('md'). This depth parameter should always be read.~~ (The depth is always added as the log 'md', in m, also with a LogTable. It is found by name (definitions.rename_well_logs['depth']), or else it is the first curve if that has a length unit. A well has one 'md': Well.add_log() keeps the one whose depth range contains the other, or else merges them. Tests in test_io.LasTestCase)