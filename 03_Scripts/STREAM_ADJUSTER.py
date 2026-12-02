"""
SWBM Streamflow File Pre-processor

Inflow multiplier = global seasonal multiplier x stream multiplier
    Nov-Apr g_wet, Jul-Oct g_dry, May-Jun log-linear transition between them
MFR catchment multiplier = domain multiplier x catchment multiplier
    Domains (east, west, quartz, north) by catchment location in mfr_domains.csv
"""
import numpy as np
import pandas as pd

#----------------------------------------------------------------------------------------------------------------------#
# Settings
#----------------------------------------------------------------------------------------------------------------------#

multiplier_file = 'streamflow_multipliers.txt'
global_file = 'inflow_global.txt'
streamflow_files = ['subwatershed_nonirrigation_inflows_raw.txt', 'subwatershed_irrigation_inflows_raw.txt']
out_files = ['subwatershed_nonirrigation_inflows.txt', 'subwatershed_irrigation_inflows.txt']
catch_file = 'catchment_mult_raw.txt'
catch_out = 'catchment_mult.txt'
domain_file = 'mfr_domains.csv'

# Weight on g_wet by month (log space), g_dry gets 1 - weight
wet_weight = {11: 1, 12: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2/3, 6: 1/3, 7: 0, 8: 0, 9: 0, 10: 0}

#----------------------------------------------------------------------------------------------------------------------#
# Main
#----------------------------------------------------------------------------------------------------------------------#

print('STREAM_ADJUSTER.py')

multipliers = pd.read_table(multiplier_file, sep=r'\s+', index_col=0)
glob_mult = pd.read_table(global_file, sep=r'\s+', index_col=0)['value']

mfr_dom = glob_mult[glob_mult.index.str.startswith('mfr_')]
print(f'Multipliers read for {multipliers.shape[0]} streams, g_wet {glob_mult["g_wet"]:.4f}, '
      f'g_dry {glob_mult["g_dry"]:.4f}, ' + ', '.join(f'{k} {v:.4f}' for k, v in mfr_dom.items()))

for i, f in enumerate(streamflow_files):
    str_ts = pd.read_table(f, sep=r'\s+')

    # Seasonal multiplier for each day
    w = pd.to_datetime(str_ts['Day']).dt.month.map(wet_weight).to_numpy()
    g = np.exp(w * np.log(glob_mult['g_wet']) + (1 - w) * np.log(glob_mult['g_dry']))

    # Identify all columns that have corresponding multipliers
    cols_to_scale = [c for c in str_ts.columns if c in multipliers.index]
    missing = [c for c in str_ts.columns if c != 'Day' and c not in multipliers.index]
    if missing:
        raise ValueError(f'No multiplier for streams in {f}: {missing}')

    # Multiply each column by its multiplier and the seasonal multiplier
    m = multipliers.loc[cols_to_scale, 'multiplier'].to_numpy()
    str_ts[cols_to_scale] = str_ts[cols_to_scale].to_numpy() * m[np.newaxis, :] * g[:, np.newaxis]

    # Write to output file
    str_ts.to_csv(out_files[i], sep='\t', index=False)

    print(f'Wrote {out_files[i]}.')

# MFR catchment multipliers
catch = pd.read_table(catch_file, sep=r'\s+')
domains = pd.read_csv(domain_file).set_index('Catchment')['domain']
missing = catch.iloc[:, 0][~catch.iloc[:, 0].isin(domains.index)]
if len(missing) > 0:
    raise ValueError(f'No MFR domain for catchments: {missing.tolist()}')
catch.iloc[:, 1] = catch.iloc[:, 1] * mfr_dom.loc['mfr_' + domains.loc[catch.iloc[:, 0]]].to_numpy()
catch.to_csv(catch_out, sep='\t', index=False)
print(f'Wrote {catch_out}.')

print('Done - Streamflow Adjusted.')
