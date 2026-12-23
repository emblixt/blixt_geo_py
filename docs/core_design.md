# Design document for the Core functionality

## Core folder 
Folder that should contain the core functionality, the basic building blocks which the rest is depending
on.

### log_curve.py
This file contains two of the most fundamental building blocks
- LogCurve
- Depth

#### Depth
A Class handling depth or time data (array like, or a pint.Quantity that holds array like data), that holds the "depth" of something along a well path
It can either be 'md' (measured depth) or 'tvd' (true vertical depth) in depth domain, and 'twt' (two-way time) or 
'owt' (one-way time) in time domain.
Depth is counted positive downwards.

Units are necessary

#### LogCurve
This log curve object contains a log data & depth pair
It uses pint to take care of units

The units of the depth will be automatically converted to m or ms, depending on if the log is in
depth or time

If units are specified in the style, the LogCurve will automatically try to convert the log data units
to this unit.
So by specifying the style to:
> style = {'units': 'km/s'} 
> 
when the log data is given in 'm/s', it will be automatically converted to 'km/s'

The depth must have the same length as the log_data.

A possible trap in the current design is that the name, well and log_type can be set in both the initialization and in 
the header. And i'm not sure that contradictory settings will be handled correctly. But the values set in the initialization
should win over the header.

Likewise, the style can contain name, well and units. If name and well is given in intialization, these wins over the 
ones given in style. BUT, if style contain units, the log_data should be converted to those units.

I notice that get_dataframe changes the name of the log_data to 'data', while cds() keeps the original log_data name.
This is a bit inconsistent.

### well.py
Module for handling wells
The goal is to have one Well object, which contains "all" the well specific
information (with a minimum required set), and a LogCurve object for each
log.
The individual LogCurves does not need to have the same sampling nor length

A well can only have one trajectory (WellTrajectory)

It should be possible to save a Well object as a las or json file.
(Well.write_las() and Well.to_json() / Well.from_json(). The json file holds the header, style, logs and a set
trajectory; pint Quantities are stored as {'__quantity__': magnitude, 'units': units}, and NaN as null)
It should be possible to add and remove logs from a Well object
It should be possible to do fluid replacement etc. on logs

The reference depth type for all wells is 'md' (measured depth), with default units 'meter'.

#### WellTrajectory
The WellTrajectory class is supposed to handle the depth and trajectory data in a well, and other trajectory related data can be added or calculated to the trajectory
at a later stage.
Currently I don't think it is fully incorporated, most likely because the LogCurves in a well can have different length
and sampling. 

#### Well
Class handling a well, with LogCurve (from log_curve_new) objects for each curve of well log data.
Main difference with earlier versions is that each LogCurve object contains its associated depth data, and units,
so that they don't have to be regularly sampled, or with the same sampling.
This also means that a LogCurve object can contain other data than typical log data, such as core samples.

As soon as a well is converted to a DataSource or CDS, the LogCurve objects needs to be harmonized, and the reference
depth should be the md of the WellTrajectory

A well without a trajectory gets one built from its 'md' log (and its TVD and inclination logs, when present).
Logs in TVD are converted to MD through the TVD of the trajectory; logs in TWT or OWT are left out, with a warning.
Well.dict(), Well.data_source() and Well.write_las() harmonize copies of the logs, the Well itself is not changed.
