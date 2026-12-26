"""Multipole bin endpoints."""


def make_bins(ell_min, ell_max):
    """One bin per ell below 30, then width 15; the last bin may be short."""
    edges = [(l, l) for l in range(ell_min, min(30, ell_max + 1))]
    lo = max(30, ell_min)
    while lo <= ell_max:
        edges.append((lo, min(lo + 14, ell_max)))
        lo += 15
    return edges
