"""
Localizer for PEST++ IES. Rows are the nonzero-weight obs and columns the adjustable pars of the pst 06 builds, so 06
calls build_localizer() after the weights are set and before the manifest is written.

Run on its own to check an existing build (writes the matrix only if an output file is given):
    pixi run python 03_Scripts/Build_Localization_Matrix.py [build dir] [localizer.jcb]

Rules
  - Quartz heads (ppzones zone 4) and all SCK rows update only Quartz parameters: Quartz ersd_mult and scale_shift
    PPs, zkq, Quartz sbcm, Quartz catch_mult and mfr_quartz. str_mult_mill/shackleford are updated only by SCK
    Nov-Jun and FJ rows.
  - Other point obs (heads, pumping reduction cells, TCOL) update ersd_mult PPs within R_ERSD, scale_shift PPs within
    R_SCALE, lshift within R_LSHIFT, the K chains whose zone is within R_CHAIN, the catch_mult and mfr of their own
    MFR domain, and the remaining non-Quartz globals.
  - BY and AS update the K chains, the globals, scale_shift and the inflow/streambed/MFR parameters upstream of the
    gauge. FJ updates everything except ersd_mult and lshift. No BY/AS/FJ row updates ersd_mult.
  - tex_dip updates the ladder only. Dummies are open to every row.
  - eshift (east zone scale shift) is localized like the east K chain.
  - CONTAIN_WELLS rows (M2/P18) update only nearby ersd_mult/scale_shift/lshift PPs and their MFR domain's catch_mult
    and mfr: no globals, chains or eshift, so wells the model cannot yet represent don't steer basin-wide parameters.
"""
import re
import sys
import numpy as np
import pandas as pd
import pyemu
import flopy
from scipy.spatial import cKDTree
from pathlib import Path
import project_paths as paths
import pp_geostats


#----------------------------------------------------------------------------------------------------------------------#
# Settings
#----------------------------------------------------------------------------------------------------------------------#

# For various reasons, I'm not allowed to share this file with the well locations
# Please contact me if you have any questions!
hob_key_file = paths.SVIHM_REPO / 'SVIHM_Input_Files' / 'reference_data_for_plots' / '_hob_key.csv'

# Grid (lower left corner, 100 m cells)
xoff = 499977.0
yoff = 4571330.0
delr = 100.0

# Localization distances (m). Mask only (ones), autoadaloc works inside it
R_ERSD   = 2000.0                                   # ersd_mult field correlation is ~0 beyond 1.1 km
R_SCALE  = 2.0 * pp_geostats.PP_GS['scale']['ah']
R_LSHIFT = 1000.0 + R_ERSD                          # lshift taper radius in RES2PAR_preproc.py + R_ERSD
R_CHAIN  = 2000.0                                   # K chain -> point obs within this distance of the chain's zone

# K chain -> ppzones zones it sets (1 R, 2 E, 3 W, 4 Q; Q is chain 1 x zkq)
ZONE_CHAIN = {'1': [1, 4], 'e': [2], 'w': [3]}
QUARTZ_ZONE = 4

# Head wells whose rows are limited to local parameters (council 2026-12-05)
CONTAIN_WELLS = ['M2', 'P18']

# Streamflow gauges (SFR segment, reach), see SVIHM.gag
GAUGES = {'by': (10, 1), 'as': (12, 153), 'fj': (30, 29), 'sck': (29, 47)}
SCK_SUMMER = [7, 8, 9, 10]   # SCK Jul-Oct rows don't update str_mult_mill/shackleford
QUARTZ_SEGS = [27, 28, 29]   # Mill and Shackleford: their sbcm and inflow multipliers are Quartz parameters

# Streamflow multiplier TPL column -> SFR_inflow_segments.txt stream name, where they differ
STREAM_ALIAS = {'Scott_River': 'East_Fork'}

GLOBAL_RE = re.compile(r'^(aniso|ss|sy)[a-z]{2}1(_m)?$|^k[hv]p1$|^kcm_|^rdm_|^ie_')
CHAIN_RE  = re.compile(r'^kmin(ff|sc|mf|mc|vc)([1ew])(_m)?$')

#----------------------------------------------------------------------------------------------------------------------#
# Functions
#----------------------------------------------------------------------------------------------------------------------#

def cell_xy(row, col, nrow):
    """Cell centre of 1-based row/col"""
    row, col = np.asarray(row), np.asarray(col)
    return xoff + (col - 0.5) * delr, yoff + (nrow - row + 0.5) * delr

#----------------------------------------------------------------------------------------------------------------------#

def xy_cell(x, y, nrow):
    """1-based row/col of a point"""
    col = np.floor((np.asarray(x) - xoff) / delr).astype(int) + 1
    row = nrow - np.floor((np.asarray(y) - yoff) / delr).astype(int)
    return row, col

#----------------------------------------------------------------------------------------------------------------------#

def read_tpl_pars(tpl, ncol):
    """First ncol columns + parameter name of each line of a TPL (one parameter per line)"""
    rows = []
    for line in open(tpl).readlines()[1:]:
        if '$' not in line:
            continue
        rows.append(line.split()[:ncol] + [line.split('$')[1].strip().lower()])
    return rows

#----------------------------------------------------------------------------------------------------------------------#

def upstream_reaches(sfr, rout, seg, reach):
    """Reaches upstream of (and including) a gauge"""
    up = set()
    for s in rout.index:
        t = s
        while t not in (0, seg):
            t = rout.get(t, 0)
        if t == seg and s != seg:
            up.add(s)
    return sfr.seg.isin(up) | ((sfr.seg == seg) & (sfr.reach <= reach)), up | {seg}

#----------------------------------------------------------------------------------------------------------------------#

def build_localizer(pst, build_dir):
    build_dir = Path(build_dir)
    sv = build_dir / 'SVIHM'
    obs_names = list(pst.nnz_obs_names)
    par_names = list(pst.adj_par_names)

    #-- Grid, active cells, zones
    mf = flopy.modflow.Modflow.load('SVIHM.nam', model_ws=sv / 'MODFLOW', load_only=['dis', 'bas6'], check=False,
                                    verbose=False, forgive=True)
    nrow, ncol = mf.dis.nrow, mf.dis.ncol
    active = (mf.bas6.ibound.array != 0).any(axis=0)
    with open(sv / 'preproc' / 'ppzones.dat') as f:
        vals = [int(v) for line in f if not line.startswith('#') for v in line.split()]
    zone = np.array(vals[-nrow * ncol:]).reshape(nrow, ncol)
    rr, cc = np.nonzero(active)
    cx, cy = cell_xy(rr + 1, cc + 1, nrow)
    zone_trees = {ch: cKDTree(np.c_[cx, cy][np.isin(zone[rr, cc], zs)]) for ch, zs in ZONE_CHAIN.items()}

    #-- SFR reaches, routing, inflow streams, streambed multipliers
    sfr_file = sv / 'SWBM' / 'SFR_network.txt'
    nreach = abs(int(open(sfr_file).readlines()[2].split()[0]))
    sfr = pd.read_csv(sfr_file, sep=r'\s+', skiprows=3, nrows=nreach, header=None, usecols=range(5),
                      names=['lay', 'row', 'col', 'seg', 'reach'])
    sfr['x'], sfr['y'] = cell_xy(sfr.row, sfr.col, nrow)
    routing = pd.read_csv(sv / 'SWBM' / 'SFR_routing.txt', sep='\t', index_col=0)
    rout = routing['OUTSEG']
    sfr = sfr[~sfr.seg.isin(routing.index[routing.IUPSEG > 0])].reset_index(drop=True)  # no diversions
    inseg = pd.read_csv(sv / 'SWBM' / 'SFR_inflow_segments.txt', sep='\t').set_index('stream_name')['ISEG']

    stream_par = {}
    for col, p in read_tpl_pars(build_dir / 'streamflow_multipliers.txt.tpl', 1):
        name = col.replace('_Avg_Flow_m3day', '')
        name = STREAM_ALIAS.get(name, name)
        if name not in inseg.index:
            raise ValueError(f'Stream {name} not in SFR_inflow_segments.txt')
        stream_par.setdefault(p, set()).add(int(inseg[name]))
    sbcm_seg = {p: int(s) for s, p in read_tpl_pars(build_dir / 'sfr2par.in.tpl', 1)}

    #-- MFR catchments: domain, cells, nearest reach
    dom = pd.read_csv(sv / 'SWBM' / 'mfr_domains.csv')
    catch_dom = dict(zip(dom.catch_par, dom.domain))
    c2c = pd.read_csv(sv / 'SWBM' / 'modflow_cell_to_catchment.txt', sep=r'\s+')
    c2c = c2c.merge(dom, left_on='SubId', right_on='Catchment')
    c2c['x'], c2c['y'] = cell_xy(c2c.row, c2c.column, nrow)
    _, i = cKDTree(sfr[['x', 'y']].values).query(c2c[['x', 'y']].values)
    c2c['reach_i'] = i
    nq = c2c[c2c.domain != 'quartz']
    dom_tree, dom_name = cKDTree(nq[['x', 'y']].values), nq.domain.values

    #-- Gauges: parameters upstream
    gauge_up = {}
    for g, (seg, reach) in GAUGES.items():
        up_reach, up_seg = upstream_reaches(sfr, rout, seg, reach)
        frac = c2c.assign(up=up_reach.values[c2c.reach_i]).groupby('catch_par').up.mean()
        catch_in = set(frac.index[frac > 0.5])
        gauge_up[g] = (catch_in | {p for p, s in stream_par.items() if s & up_seg}
                       | {p for p, s in sbcm_seg.items() if s in up_seg}
                       | {f'mfr_{catch_dom[c]}' for c in catch_in})

    #-- Pilot points
    pp = []
    for tpl in sorted(build_dir.glob('pp_ersd_mult_L*.dat.tpl')) + sorted(build_dir.glob('scale_pp_shift_L*.dat.tpl')):
        pp += [[float(r[2]), float(r[3]), r[4]] for r in read_tpl_pars(tpl, 4)]
    for tpl in sorted(build_dir.glob('lshift_L*.dat.tpl')):
        pp += [[float(r[1]), float(r[2]), r[3]] for r in read_tpl_pars(tpl, 3)]
    pp = pd.DataFrame(pp, columns=['x', 'y', 'parnme']).set_index('parnme')
    r_pp, c_pp = xy_cell(pp.x, pp.y, nrow)
    pp['quartz'] = zone[r_pp - 1, c_pp - 1] == QUARTZ_ZONE

    #-- Parameter families
    fam = pd.Series('', index=par_names)
    chain = pd.Series('', index=par_names)
    for p in par_names:
        m = CHAIN_RE.match(p)
        if p.startswith('ersd_mult_'):         fam[p] = 'ersd'
        elif p.startswith('scale_shift_'):     fam[p] = 'scale'
        elif p.startswith('lshift_'):          fam[p] = 'lshift'
        elif m:                                fam[p], chain[p] = 'chain', m.group(2)
        elif p.startswith('eshift_'):          fam[p], chain[p] = 'chain', 'e'
        elif p == 'zkq':                       fam[p] = 'zkq'
        elif p.startswith('mfr_'):             fam[p] = 'mfr'
        elif p in catch_dom:                   fam[p] = 'catch'
        elif p in sbcm_seg:                    fam[p] = 'sbcm'
        elif p in stream_par:                  fam[p] = 'str_mult'
        elif p.startswith('str_g_'):           fam[p] = 'str_g'
        elif p.startswith('ladder_'):          fam[p] = 'ladder'
        elif p.startswith('dummy'):            fam[p] = 'dummy'
        elif GLOBAL_RE.match(p):               fam[p] = 'global'
        else:
            raise ValueError(f'No localizer rule for parameter {p}')
    missing = [p for p in par_names if fam[p] in ('ersd', 'scale', 'lshift') and p not in pp.index]
    if missing:
        raise ValueError(f'No location for {len(missing)} pilot points, e.g. {missing[:3]}')

    is_pp = fam.isin(['ersd', 'scale', 'lshift']).values
    pp_q = np.zeros(len(par_names), bool)
    pp_q[is_pp] = pp.loc[fam.index[is_pp], 'quartz'].values
    f = {k: (fam == k).values for k in fam.unique()}
    q_mill = np.array([p in stream_par and bool(stream_par[p] & set(QUARTZ_SEGS)) for p in par_names])
    q_par = ((f['ersd'] | f['scale']) & pp_q) | f['zkq'] | np.isin(par_names, ['mfr_quartz']) \
            | np.array([sbcm_seg.get(p) in QUARTZ_SEGS for p in par_names]) \
            | np.array([catch_dom.get(p) == 'quartz' for p in par_names])
    open_glob = f['global'] | f['ladder'] | f['str_g'] | f['chain'] | f['dummy']
    open_nq = open_glob | ((f['sbcm'] | f['str_mult']) & ~q_par & ~q_mill)
    pp_xy = pp.reindex(par_names)[['x', 'y']].values
    par_dom = np.array([catch_dom.get(p, p[4:] if p.startswith('mfr_') else '') for p in par_names])

    #-- Observations: point locations, gauges
    hob = pd.read_csv(paths.DERIVED_DIR / 'head_obs_master.csv', usecols=['obsnme', 'wellid'])
    hob = hob.dropna().assign(obsnme=lambda d: d.obsnme.str.lower()).set_index('obsnme')['wellid']
    key = pd.read_csv(paths.private_file(hob_key_file))[['well_id', 'x_proj', 'y_proj']]
    key = key.drop_duplicates('well_id').set_index('well_id')
    tcol = pd.read_csv(sv / 'preproc' / 'tcol_targets.csv').set_index('obsnme')

    kind, loc = {}, {}
    for o in obs_names:
        m_pm = re.match(r'^pmpr_l\d_r(\d+)_c(\d+)$', o)
        m_g = re.match(r'^(by|as|fj|sck)_w(\d{4})(\d{2})\d{2}$', o)
        if o in hob.index:
            kind[o], loc[o] = 'point', tuple(key.loc[hob[o], ['x_proj', 'y_proj']])
        elif m_pm:
            kind[o], loc[o] = 'point', tuple(v.item() for v in cell_xy(int(m_pm.group(1)), int(m_pm.group(2)), nrow))
        elif o in tcol.index:
            kind[o], loc[o] = 'point', tuple(v.item() for v in cell_xy(tcol.loc[o, 'row'], tcol.loc[o, 'col'], nrow))
        elif m_g:
            g = m_g.group(1)
            kind[o] = g if g != 'sck' else ('sck_summer' if int(m_g.group(3)) in SCK_SUMMER else 'sck_winter')
        elif o == 'tex_dip':
            kind[o] = 'tex_dip'
        else:
            raise ValueError(f'No localizer rule for observation {o}')

    #-- Columns open to each kind of row
    def point_cols(x, y):
        r, c = xy_cell(x, y, nrow)
        d = np.hypot(pp_xy[:, 0] - x, pp_xy[:, 1] - y)
        near = (f['ersd'] & (d <= R_ERSD)) | (f['scale'] & (d <= R_SCALE)) | (f['lshift'] & (d <= R_LSHIFT))
        if zone[r - 1, c - 1] == QUARTZ_ZONE:
            return f['dummy'] | (near & q_par) | (q_par & ~f['ersd'] & ~f['scale'])
        dom_pt = dom_name[dom_tree.query([x, y])[1]]
        chains = [ch for ch, t in zone_trees.items() if t.query([x, y])[0] <= R_CHAIN]
        return ((open_nq & ~f['chain']) | (f['chain'] & chain.isin(chains).values) | (near & ~q_par)
                | ((f['catch'] | f['mfr']) & (par_dom == dom_pt)))

    def gauge_cols(g):
        up = np.isin(par_names, list(gauge_up[g]))
        return open_glob | (f['scale'] & ~pp_q) | ((f['sbcm'] | f['str_mult'] | f['catch'] | f['mfr']) & up)

    cols = {'fj': ~f['ersd'] & ~f['lshift'],
            'by': gauge_cols('by'),
            'as': gauge_cols('as'),
            'sck_summer': q_par | f['dummy'],
            'sck_winter': q_par | q_mill | f['dummy'],
            'tex_dip': f['ladder'] | f['dummy']}

    #-- Fill
    M = np.zeros((len(obs_names), len(par_names)), dtype=bool)
    oi = pd.Series(np.arange(len(obs_names)), index=obs_names)
    kinds = pd.Series(kind)
    for k, idx in kinds.groupby(kinds).groups.items():
        if k != 'point':
            M[oi[idx].values] = cols[k]
    pts = pd.DataFrame([loc[o] for o in kinds.index[kinds == 'point']], columns=['x', 'y'],
                       index=kinds.index[kinds == 'point'])
    for (x, y), idx in pts.groupby(['x', 'y']).groups.items():
        M[oi[idx].values] = point_cols(x, y)
    contain = [o for o in obs_names if o in hob.index and hob[o].upper() in CONTAIN_WELLS]
    M[oi[contain].values] &= (f['ersd'] | f['scale'] | f['lshift'] | f['catch'] | f['mfr'] | f['dummy'])
    print(f'Contained rows ({", ".join(CONTAIN_WELLS)}): {len(contain)}')

    #-- Checks
    is_q_pt = pd.Series(False, index=obs_names)
    r, c = xy_cell(pts.x, pts.y, nrow)
    is_q_pt[pts.index] = zone[r - 1, c - 1] == QUARTZ_ZONE
    q_rows = (is_q_pt | kinds.str.startswith('sck')).values
    flow_rows = kinds.isin(['by', 'as', 'fj']).values
    pt_nq = (kinds == 'point').values & ~is_q_pt.values
    assert not M[np.ix_(q_rows, ~(q_par | q_mill | f['dummy']))].any(), 'Quartz/SCK rows update non-Quartz pars'
    assert not M[np.ix_(is_q_pt.values, q_mill)].any(), 'Quartz heads update Mill/Shackleford inflow'
    assert not M[np.ix_(pt_nq, q_par | q_mill)].any(), 'Non-Quartz point obs update Quartz pars'
    assert not M[np.ix_(flow_rows, f['ersd'] | f['lshift'])].any(), 'BY/AS/FJ rows update ersd_mult/lshift'
    assert set(np.array(obs_names)[M[:, q_mill].any(axis=1)]) <= set(kinds.index[kinds.isin(['sck_winter', 'fj'])])
    assert set(np.array(obs_names)[M[:, f['zkq']].any(axis=1)]) <= \
        set(is_q_pt.index[is_q_pt]) | set(kinds.index[kinds.isin(['sck_winter', 'sck_summer', 'fj'])])

    #-- Summary
    grp = pst.observation_data.loc[obs_names, 'obgnme'].values
    summ = pd.DataFrame({k: M[:, v].sum(axis=1) for k, v in f.items()}, index=obs_names)
    summ.insert(0, 'kind', np.where(q_rows, 'quartz/sck', np.where(kinds.values == 'point', 'point', kinds.values)))
    summ.insert(0, 'group', grp)
    print('Mean number of parameters per row, by obs group and family:')
    print(summ.groupby(['group', 'kind']).mean().round(1).to_string())
    print('Parameters per family:', {k: int(v.sum()) for k, v in f.items()})
    print('Upstream of BY:', sorted(p for p in gauge_up['by'] if not p.startswith('sbcm')))
    print('Upstream of AS:', sorted(p for p in gauge_up['as'] if not p.startswith('sbcm')))
    print('Rows with no non-dummy parameter:', int((M[:, ~f['dummy']].sum(axis=1) == 0).sum()))
    dis = fam[M.sum(axis=0) == 0]
    print(f'Parameters no row updates: {len(dis)}', dis.value_counts().to_dict())
    print(f'Localizer {M.shape[0]} x {M.shape[1]}, {M.sum():,} nonzero ({M.mean():.1%})')

    return pyemu.Matrix(x=M.astype(float), row_names=obs_names, col_names=par_names)

#----------------------------------------------------------------------------------------------------------------------#
# Main (check an existing build)
#----------------------------------------------------------------------------------------------------------------------#

if __name__ == '__main__':
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RUNS_DIR / '2025_R2P_PEST_Calib'
    pst = pyemu.Pst(str(build / 'svihm_ies.pst'))
    loc = build_localizer(pst, build)
    if len(sys.argv) > 2:
        loc.to_coo(sys.argv[2])
        print(f'Wrote {sys.argv[2]}')
