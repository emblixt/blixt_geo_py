# blixt_geo_py

Python library for well log, rock physics and seismic analysis. The Python package is in `blixt_geo_py/`.

## Design
The intended design of the core building blocks (`blixt_geo_py/core/`) is described in the design doc below. Follow it
when changing anything in `core/`, or anything that handles depth logs, log names or units. Where the code differs
from the doc, report it rather than silently picking one.

@docs/core_design.md

## Running tests
From the repo root:

    PYTHONPATH=/t/Python/EMB/blixt_geo_py MPLBACKEND=Agg /t/Python/EMB/apps/python/python.exe -m unittest blixt_geo_py.unit_tests.<module>
