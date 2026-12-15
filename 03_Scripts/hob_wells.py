"""
Head observation well positions read directly from the HOB file (Dataset 3 of each well), shared by 03_A and
Build_Localization_Matrix. Much faster than loading the HOB through flopy since the observations are skipped.
    x = cell centre x + COFF * delr
    y = cell centre y - ROFF * delc
"""
import pandas as pd
import project_paths as paths

HOB_FILE = paths.MF_DIR / 'SVIHM.hob'

# Grid (lower left corner, 100 m cells)
XOFF = 499977.0
YOFF = 4571330.0
DELR = 100.0
NROW = 440

#----------------------------------------------------------------------------------------------------------------------#

def _data_lines(hob_file):
    """Non-comment lines, trailing comments removed"""
    with open(hob_file) as f:
        for line in f:
            line = line.split('#')[0].strip()
            if line:
                yield line.split()

#----------------------------------------------------------------------------------------------------------------------#

def read_hob_wells(hob_file=HOB_FILE, xoff=XOFF, yoff=YOFF, delr=DELR, nrow=NROW):
    """
    One row per well: well_id, layer, row, col, roff, coff, x, y
    Walks the HOB structure: Dataset 3, Dataset 4 if multilayer, Dataset 5 + |IREFSP| Dataset 6 lines if IREFSP < 0
    """
    lines = _data_lines(hob_file)
    nh = int(next(lines)[0])            # Dataset 1
    next(lines)                         # Dataset 2 (TOMULTH)
    wells, nobs = [], 0
    while nobs < nh:
        obsnam, layer, row, col, irefsp, _, roff, coff = next(lines)[:8]
        layer, irefsp = int(layer), int(irefsp)
        if layer < 0:
            next(lines)                 # Dataset 4
        if irefsp < 0:
            next(lines)                 # Dataset 5
            for _ in range(-irefsp):
                next(lines)             # Dataset 6
            nobs += -irefsp
        else:
            nobs += 1
        wells.append((obsnam, layer, int(row), int(col), float(roff), float(coff)))

    df = pd.DataFrame(wells, columns=['well_id', 'layer', 'row', 'col', 'roff', 'coff'])
    df['x'] = xoff + (df.col - 0.5 + df.coff) * delr
    df['y'] = yoff + (nrow - df.row + 0.5 - df.roff) * delr
    return df
