"""
Pilot point variograms by family, shared by 04 (kriging factors, 2D per layer) and 06 (3D prior covariance)
    type 'sph': ah, av are ranges (m)
    type 'exp': ah, av are exponential scale parameters (m), practical range ~3x
    av only enters the prior covariance between layers
"""
import numpy as np
import pyemu

PP_GS = {
    # ER kriging sd multiplier: same form and range as the ER variogram (Sph 670 / 984 m -> 800 m, vertical 78.4 m)
    "ersd_mult": dict(type='sph', ah=800.0,    av=78.4,  sill=1.0, nugget=0.0),
    # ER-texture scale shift: long range, layers strongly tied
    "scale":     dict(type='exp', ah=2317*2.0, av=300.0, sill=1.0, nugget=0.0),
    # KVME only (off). Ranges came from a stacked L1+L2 spacing, re-derive per layer if used again
    "aem_var":   dict(type='exp', ah=40*2.0,   av=78.4,  sill=1.0, nugget=0.0),
    "lth_var":   dict(type='exp', ah=259*1.0,  av=78.4,  sill=1.0, nugget=0.0),
}

#----------------------------------------------------------------------------------------------------------------------#

def geostruct(fam):
    """pyemu GeoStruct (2D) for kriging factors"""
    cfg = PP_GS[fam]
    vario = pyemu.geostats.SphVario if cfg['type'] == 'sph' else pyemu.geostats.ExpVario
    return pyemu.geostats.GeoStruct(variograms=[vario(contribution=cfg['sill'], a=cfg['ah'])], nugget=cfg['nugget'])

#----------------------------------------------------------------------------------------------------------------------#

def cov3d(names, x, y, z, fam):
    """
    3D anisotropic covariance (pyemu can't do 3D). d = sqrt((dx/ah)^2 + (dy/ah)^2 + (dz/av)^2)
        exp: sill * exp(-d)
        sph: sill * (1 - 1.5 d + 0.5 d^3) for d < 1, else 0
    """
    cfg = PP_GS[fam]
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    dx = (x[:, None] - x[None, :]) / cfg['ah']
    dy = (y[:, None] - y[None, :]) / cfg['ah']
    dz = (z[:, None] - z[None, :]) / cfg['av']
    d = np.sqrt(dx * dx + dy * dy + dz * dz)
    if cfg['type'] == 'sph':
        C = cfg['sill'] * np.where(d < 1.0, 1.0 - 1.5 * d + 0.5 * d ** 3, 0.0)
    else:
        C = cfg['sill'] * np.exp(-d)
    np.fill_diagonal(C, cfg['sill'] + cfg['nugget'])
    return pyemu.Cov(x=C, names=list(names))
