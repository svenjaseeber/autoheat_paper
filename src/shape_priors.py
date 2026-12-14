"""
shape_priors.py
───────────────
Single source of truth for the soft Gaussian priors on the shape parameters of
the skew-normal and power-normal fits. Imported by temporal_pooling_scalable.py
(point estimates), bootstrap_permodel_ci.py (bootstrap refits) and
build_gof_lookup_tables.py (PIT-MAE critical values), so the SAME estimator is
used everywhere.  GEV keeps its own existing prior (GEV_CONSTRAIN = 0.4 ->
SD 0.2) and is not touched.

  skew-normal : alpha          ~ N(0, SN_PRIOR_SD^2)
  power-normal: log(c)         ~ N(0, PN_LOGC_PRIOR_SD^2)   (c = 1 is the normal)

The penalty is added to the negative log-likelihood (penalised ML / MAP).
Setting a SD to None or np.inf switches that prior off.
"""
import numpy as np

SN_PRIOR_SD = 2.0
PN_LOGC_PRIOR_SD = 1.5


def sn_penalty(alpha, sd=None):
    sd = SN_PRIOR_SD if sd is None else sd
    return 0.0 if (sd is None or not np.isfinite(sd)) else 0.5 * (alpha / sd) ** 2


def pn_penalty(lc, sd=None):
    sd = PN_LOGC_PRIOR_SD if sd is None else sd
    return 0.0 if (sd is None or not np.isfinite(sd)) else 0.5 * (lc / sd) ** 2


# Soft bounds used ONLY by the diagnostic `frac_shape_near_bound` in bootstrap_permodel_ci.py
# (share of bootstrap resamples whose fitted shape lies OUTSIDE these). They are not constraints.
#   skew-normal : |alpha| > SN_SOFT_BOUND
#   power-normal: c < PN_SOFT_BOUNDS[0] or c > PN_SOFT_BOUNDS[1]
#   GEV         : |xi| > GEV_NEAR_BOUND  (unchanged: close to the +-0.49 optimiser bound)
SN_SOFT_BOUND = 4.0
PN_SOFT_BOUNDS = (0.1, 30.0)
GEV_NEAR_BOUND = 0.45
