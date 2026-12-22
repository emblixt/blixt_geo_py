# -*- coding: utf-8 -*-
"""
Functions for writing edited values back to the sheets of the project table, used by the interactive dialogs,
ProjectTemplatesTable (core/templates_table.py) and FluidSubstitutionDialog (analysis/fluid_substitution_dialog.py).

They work on an openpyxl Workbook, so only the cells that are written change, and the rest of the project table
(notes, formatting, data validation drop downs, other sheets) is kept as it is.
"""
import logging
import os
import shutil
from copy import copy

import numpy as np

from blixt_geo_py.utils.utils import print_info

logger = logging.getLogger(__name__)


def normalize(value, numeric: bool = False):
    """
    Returns the value in the form it is compared and written to the project table with: None for empty cells,
    a float for numbers and a stripped string for text
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == '':
            return None
        if not numeric:
            return value
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    if np.isnan(value):
        return None
    return value


def to_cell(value):
    """
    Returns the value as written to a cell, with whole numbers as int, e.g. 200 and not 200.0
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def backup(file_name: str) -> str:
    """
    Copies the file to <name>.bak.xlsx, and returns the name of the copy
    """
    backup_file = '{}.bak.xlsx'.format(os.path.splitext(file_name)[0])
    shutil.copy2(file_name, backup_file)
    print_info('Backup of {} is saved to {}'.format(file_name, backup_file), 'info', logger)
    return backup_file


def headers_of(ws, header_row: int) -> dict:
    """
    Returns {header: column number} of the header row of the worksheet
    """
    return {str(_c.value).strip(): _c.column for _c in ws[header_row] if _c.value is not None}


def find_header_row(ws, required: set, max_rows: int = 20) -> int:
    """
    Returns the number of the first row of the worksheet that contains all the required headers.
    Works as read_sheet_table() in core/fluids_and_minerals.py
    """
    for _row in range(1, min(ws.max_row, max_rows) + 1):
        if required.issubset(set(headers_of(ws, _row))):
            return _row
    raise ValueError('Could not find a header row with {} in sheet {!r}'.format(sorted(required), ws.title))


def write_cells(wb, sheet: str, header_row: int, key_header: str, cells: list[tuple]) -> list[tuple]:
    """
    Writes the cells to the rows of the sheet that have the given key in the key column

    :param wb:
        openpyxl Workbook
    :param sheet:
        str
        Name of the sheet
    :param header_row:
        int
        Row number of the headers, starting at 1
    :param key_header:
        str
        Header of the column that holds the keys, e.g. 'Name'
    :param cells:
        list of (key, header, value)
    :return:
        list of (key, header, value) of the cells that were written
    """
    ws = wb[sheet]
    headers = headers_of(ws, header_row)
    written = []
    for key, header, value in cells:
        if header not in headers or key_header not in headers:
            print_info('Column {} or {} is missing in the {} sheet'.format(header, key_header, sheet),
                       'warning', logger)
            continue
        for _row in range(header_row + 1, ws.max_row + 1):
            if normalize(ws.cell(_row, headers[key_header]).value) == key:
                ws.cell(_row, headers[header]).value = to_cell(value)
                written.append((key, header, value))
    return written


def write_rows(wb, sheet: str, header_row: int, rows: list[dict], add_missing_headers: bool = False) -> int:
    """
    Replaces all the rows below the header row of the sheet with the given rows. The cells of the columns that are not
    given in the rows are left empty.
    The styles of the cells (and the data validation drop downs of the sheet) are kept.
    With add_missing_headers, the headers of the rows that the sheet lacks are added after the last header, else
    their values are skipped with a warning

    :param wb:
        openpyxl Workbook
    :param sheet:
        str
    :param header_row:
        int
        Row number of the headers, starting at 1
    :param rows:
        list of {header: value}
    :return:
        The number of rows written
    """
    ws = wb[sheet]
    headers = headers_of(ws, header_row)
    if add_missing_headers:
        for _values in rows:
            for _header in _values:
                if _header not in headers:
                    _column = max(list(headers.values()) + [0]) + 1
                    ws.cell(header_row, _column).value = _header
                    if _column > 1:
                        # With the same style as the header to the left
                        ws.cell(header_row, _column)._style = copy(ws.cell(header_row, _column - 1)._style)
                    headers[_header] = _column
    for _row in range(header_row + 1, ws.max_row + 1):
        for _column in headers.values():
            ws.cell(_row, _column).value = None
    for _i, _values in enumerate(rows):
        for _header, _value in _values.items():
            if _header not in headers:
                print_info('Column {} is missing in the {} sheet'.format(_header, sheet), 'warning', logger)
                continue
            ws.cell(header_row + 1 + _i, headers[_header]).value = to_cell(normalize(_value))
    return len(rows)
