"""
season_window_helpers.py
Year-boundary-safe seasonal windows + "is the event the annual max?" check
for the temporal pooling scripts.

Conventions (same as the existing scripts): day-of-year runs 1..365, days with
doy == 366 (Dec 31 of leap years) are not used; daily series are chronological.
"""
import numpy as np

SEASON_NONE = -9999   # label for days outside the event's window


def window_bounds(event_doy, D, buf):
    """Window in 'extended doy' coordinates; lo may be < 1, hi may be > 365."""
    return event_doy - buf, event_doy + D + buf     # same convention as the old doy_e = event_doy + buf + D


def window_doy_mask(start_doys, durations, buf):
    """
    Boolean array of length 366 (index = doy-1; doy 366 is always False): union of
    the circular seasonal windows of many events. Used to decide which days of
    the daily cubes have to be loaded for a batch of events.
    """
    m = np.zeros(366, dtype=bool)
    for e, D in zip(np.asarray(start_doys).astype(int), np.asarray(durations).astype(int)):
        lo, hi = window_bounds(int(e), int(D), buf)
        if hi - lo + 1 >= 365:
            m[:365] = True
            break
        m[(np.arange(lo, hi + 1) - 1) % 365] = True
    return m


def clipped_by_year_boundary(event_doy, D, buf):
    """True if the old [max(1,.), min(365,.)] window would have been cut."""
    lo, hi = window_bounds(event_doy, D, buf)
    return bool(lo < 1 or hi > 365)


def season_labels(yr, doy, event_doy, D, buf):
    """
    Season-year label per day (SEASON_NONE outside the window), allowing the
    window to run across 31 Dec / 1 Jan. The label is the calendar year in
    which the window's *event-doy anchor* lies, i.e. for an event on 26 Dec 2018
    the days 1-25 Jan 2019 get label 2018; for an event on 5 Jan 2019 the days
    of Dec 2018 (inside the window) get label 2019.
    """
    yr = np.asarray(yr); doy = np.asarray(doy)
    lo, hi = window_bounds(event_doy, D, buf)
    lab = np.full(yr.shape, SEASON_NONE, dtype=np.int64)
    for off, dS in ((0, 0), (365, -1), (-365, +1)):
        ext = doy + off
        m = (ext >= lo) & (ext <= hi)
        lab[m] = yr[m] + dS
    return lab


def drop_out_of_record(lab, yr):
    """
    Remove season-year labels whose ANCHOR year lies outside the data record
    (e.g. label 1979 for the Jan-1980 tail of a Dec-event window, or label 2026
    for Dec-2025 days of an early-January window). Season-years whose anchor year
    is inside the record are kept even if the window is cut off at the record
    end (Jan 2026 missing for season-year 2025): same as the old clipped
    behaviour. Use drop_incomplete_seasons() instead to also drop those.
    """
    lab = np.array(lab, copy=True)
    yr = np.asarray(yr)
    if yr.size == 0:
        return lab
    bad = (lab != SEASON_NONE) & ((lab < yr.min()) | (lab > yr.max()))
    lab[bad] = SEASON_NONE
    return lab


def drop_incomplete_seasons(lab, event_doy, D, buf, max_missing=2):
    """Season-years at the ends of the record lack part of their window (e.g.
    Jan 2026 for season-year 2025). Mark those SEASON_NONE so their annual max is
    not biased low. `max_missing` tolerates dropped leap days / Feb-29 shifts."""
    lo, hi = window_bounds(event_doy, D, buf)
    expected = hi - lo + 1
    lab = lab.copy()
    valid = lab != SEASON_NONE
    ys, counts = np.unique(lab[valid], return_counts=True)
    for y, c in zip(ys, counts):
        if c < expected - max_missing:
            lab[lab == y] = SEASON_NONE
    return lab


def event_annual_max_check(daily, lab, doy, event_year, event_doy, D, slide=0, shift=None):
    """
    Is the event's own D-day window the maximum of the rolling-D-day series of
    its season-year?  (`daily`, `lab`, `doy`: already restricted to the window
    rows, chronological.)

    slide : the event's own window may be moved by up to +-`slide` days (same D)
            to the best-scoring position (ties -> the catalogued position, then
            the smaller shift). Rationale: the catalogue window comes from an
            eroded majority-filter object, while the annual maxima it is compared
            with are position-optimised; a 1-2 day shift is the same heat wave.
            slide=0 reproduces the previous behaviour exactly.
    shift : if not None, use exactly this shift (days, relative to the catalogued
            start) instead of searching -- used for the model-resolution series so
            that ERA5 and model evaluate the SAME window.

    Returns dict:
      chk_event_window_complete : all D event days (at the used position) are in the series
      chk_ratio                 : rolling value over the event's own days / season max
      chk_offset_days           : (start of the season-max window) - (start of the event's own window), days
      chk_overlap               : season-max window overlaps the event's own days
      chk_max_value / chk_event_value
      chk_own_shift_days        : shift applied to the catalogued start (0 if slide=0)
      chk_offset_days_raw       : offset w.r.t. the UNSHIFTED catalogued window
      chk_event_value_unshifted : rolling value over the catalogued window
    """
    out = dict(chk_event_window_complete=False, chk_ratio=np.nan,
               chk_offset_days=np.nan, chk_overlap=False,
               chk_max_value=np.nan, chk_event_value=np.nan,
               chk_own_shift_days=np.nan, chk_offset_days_raw=np.nan,
               chk_event_value_unshifted=np.nan)
    g = np.where(lab == event_year)[0]
    if len(g) < D:
        return out
    d, dg = np.asarray(daily)[g], np.asarray(doy)[g]
    roll = np.convolve(d, np.ones(D), mode="valid")
    k = int(np.argmax(roll))
    out["chk_max_value"] = float(roll[k])
    i0s = np.where(dg == event_doy)[0]
    if len(i0s) == 0 or i0s[0] + D > len(d):
        return out
    i0 = int(i0s[0])
    # event days must be consecutive (a dropped leap day may add one day)
    if np.any(np.diff(dg[i0:i0 + D]) % 365 > 2):
        return out

    def _ok(j):          # window at j inside the series and made of consecutive days
        return 0 <= j <= len(roll) - 1 and not np.any(np.diff(dg[j:j + D]) % 365 > 2)

    if shift is not None:
        j = i0 + int(shift)
        if not _ok(j):
            return out
    else:
        j = i0
        best = roll[i0]
        for s in sorted(range(-int(slide), int(slide) + 1), key=abs):
            if s == 0 or not _ok(i0 + s):
                continue
            if roll[i0 + s] > best + 1e-12 * max(1.0, abs(best)):
                best, j = roll[i0 + s], i0 + s
    out["chk_event_window_complete"] = True
    out["chk_event_value"] = float(roll[j])
    out["chk_event_value_unshifted"] = float(roll[i0])
    out["chk_ratio"] = (float(roll[j] / roll[k]) if roll[k] > 0 else np.nan)
    out["chk_offset_days"] = int(k - j)
    out["chk_offset_days_raw"] = int(k - i0)
    out["chk_overlap"] = bool(abs(k - j) < D)
    out["chk_own_shift_days"] = int(j - i0)
    return out
