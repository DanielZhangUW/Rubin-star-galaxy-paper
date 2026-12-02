"""
Six-band ugrizy Student-t-copula star/galaxy classifier
========================================================

This is the all-band version of the earlier Gaussian-copula code.

Input
-----
For each Rubin band (u,g,r,i,z,y), provide:

    dm[b]          : array of N observed morphology values
    dm_grid[b]     : grid on which fS[b] and fG[b] are defined
    fS[b]          : stellar PDF on dm_grid[b]
    fG[b]          : galaxy PDF on dm_grid[b]
    NGS[b]         : galaxy/star count ratio for that band

The final galaxy/star prior is selected using `fiducial_band`:

    fiducial_band = 'r'
        -> final_NGS = NGS['r']

    fiducial_band = 'none'
        -> final_NGS = geometric mean of all supplied NGS[b]

The classifier can use all six bands or any subset, e.g.

    bands=['r', 'i']
    bands=['g', 'r', 'i']
    bands=['u', 'g', 'r', 'i', 'z', 'y']

Output
------
The main function returns:

    pS_band[b]       one-band pS for every requested band
    pS_final         final multiband Student-t-copula pS

The multiband likelihood is

    L_S = prod_b fS_b(dm_b) * c_S(u_1,...,u_K)

    L_G = prod_b fG_b(dm_b) * c_G(u_1,...,u_K)

where

    u_b = F_C,b(dm_b)

and c_S, c_G are multivariate Student-t copula densities.

The final posterior is

    pS = L_S / (L_S + NGS_final L_G).

Student-t copula
----------------
For class C, the copula is specified by:

    R_C   : K x K correlation matrix
    nu_C  : degrees of freedom

The code accepts a separate R and nu for stars and galaxies.

For your current two-band calibration, the approximate values found
from the clean HST sample were

    rho_S ~ 0.895, nu_S ~ 2.01
    rho_G ~ 0.982, nu_G ~ 2.81

For six bands, however, you should provide/f it six-dimensional
correlation matrices rather than using these two-band values.

Important
---------
The marginal PDFs fS and fG are normalized internally to integrate
to one. Therefore they are conditional densities for the morphology
measurement given the class. The NGS prior supplies the class-count
ratio.

The per-band NGS values are NOT multiplied together. Only one final
NGS prior is used, selected from the fiducial band (or geometric mean
when fiducial_band='none').
"""

import numpy as np
from scipy.special import gammaln
from scipy.stats import t, multivariate_t


DEFAULT_BANDS = ('u', 'g', 'r', 'i', 'z', 'y')


# ============================================================
# Basic PDF/CDF utilities
# ============================================================

def normalize_pdf(x, f):
    """Normalize a tabulated density to unit integral."""
    x = np.asarray(x, dtype=float)
    f = np.maximum(np.asarray(f, dtype=float), 0.0)

    area = np.trapezoid(f, x)

    if not np.isfinite(area) or area <= 0:
        raise ValueError("PDF has non-positive or invalid integral.")

    return f / area


def cdf_from_pdf(x, f):
    """Construct a normalized CDF from a tabulated PDF."""
    x = np.asarray(x, dtype=float)
    f = normalize_pdf(x, f)

    cdf = np.zeros_like(f)
    cdf[1:] = np.cumsum(
        0.5 * (f[1:] + f[:-1]) * np.diff(x)
    )

    cdf /= cdf[-1]

    return np.clip(cdf, 0.0, 1.0)


def interpolate_pdf(xgrid, pdf, x, floor=1e-300):
    """Interpolate a PDF and impose a small positive floor."""
    return np.maximum(
        np.interp(
            x,
            xgrid,
            pdf,
            left=floor,
            right=floor,
        ),
        floor,
    )


def interpolate_cdf(xgrid, cdf, x, eps=1e-8):
    """
    Interpolate a CDF and clip away from exactly 0 and 1.

    This prevents t.ppf() from returning infinities.
    """
    return np.clip(
        np.interp(
            x,
            xgrid,
            cdf,
            left=eps,
            right=1.0 - eps,
        ),
        eps,
        1.0 - eps,
    )


# ============================================================
# Fiducial N_GS prior
# ============================================================

def choose_final_NGS(NGS, fiducial_band='r', bands=None):
    """
    Select the final galaxy/star prior.

    Parameters
    ----------
    NGS : dict
        NGS[b] = N_G/N_S for each band.

    fiducial_band : str
        Band whose NGS is used for the final multiband prior.

        Example:
            fiducial_band='r'

        Special case:
            fiducial_band='none'

        In that case the geometric mean of the supplied NGS values
        for the requested bands is used.

    bands : list or tuple
        Bands used in the final classifier.

    Returns
    -------
    final_NGS : float
    """
    if bands is None:
        bands = list(NGS.keys())

    if fiducial_band == 'none':
        values = [float(NGS[b]) for b in bands]

        if any(v <= 0 for v in values):
            raise ValueError("All NGS values must be positive.")

        return float(np.exp(np.mean(np.log(values))))

    if fiducial_band not in NGS:
        raise ValueError(
            f"fiducial_band='{fiducial_band}' is not present in NGS."
        )

    if NGS[fiducial_band] <= 0:
        raise ValueError("NGS must be positive.")

    return float(NGS[fiducial_band])


# ============================================================
# Correlation matrix validation
# ============================================================

def validate_correlation_matrix(R, bands, name='R'):
    """
    Validate a correlation matrix and return it as a float ndarray.
    """
    R = np.asarray(R, dtype=float)
    K = len(bands)

    if R.shape != (K, K):
        raise ValueError(
            f"{name} must have shape ({K},{K}), got {R.shape}."
        )

    if not np.allclose(R, R.T, atol=1e-10):
        raise ValueError(f"{name} must be symmetric.")

    if not np.allclose(np.diag(R), 1.0, atol=1e-10):
        raise ValueError(f"Diagonal of {name} must be unity.")

    eig = np.linalg.eigvalsh(R)

    if np.min(eig) <= 0:
        raise ValueError(
            f"{name} must be positive definite. "
            f"Smallest eigenvalue = {np.min(eig):.4g}"
        )

    return R


# ============================================================
# Multivariate Student-t copula
# ============================================================

def log_student_t_copula_density(U, R, nu):
    """
    Log density of a K-dimensional Student-t copula.

    Parameters
    ----------
    U : ndarray, shape (N,K)
        Marginal CDF values.

    R : ndarray, shape (K,K)
        Correlation matrix.

    nu : float
        Degrees of freedom.

    Returns
    -------
    logc : ndarray, shape (N,)
        Log copula density for each object.

    Notes
    -----
    The copula density is

        c(u) = t_K(x; R, nu) / prod_j t_1(x_j; nu)

    where

        x_j = t_nu^{-1}(u_j).
    """
    U = np.asarray(U, dtype=float)

    if U.ndim != 2:
        raise ValueError("U must have shape (N,K).")

    K = U.shape[1]

    if nu <= 0:
        raise ValueError("nu must be positive.")

    U = np.clip(U, 1e-10, 1.0 - 1e-10)

    X = t.ppf(U, df=nu)

    # scipy's multivariate_t accepts an array of observations.
    log_joint = multivariate_t.logpdf(
        X,
        loc=np.zeros(K),
        shape=R,
        df=nu,
    )

    log_marginal = np.sum(
        t.logpdf(X, df=nu),
        axis=1,
    )

    return log_joint - log_marginal


# ============================================================
# Prepare marginal PDFs and CDFs
# ============================================================

def prepare_marginals(dm_grid, fS, fG, bands):
    """
    Normalize PDFs and construct their CDFs.
    """
    FS = {}
    FG = {}
    fS_norm = {}
    fG_norm = {}

    for b in bands:
        fS_norm[b] = normalize_pdf(dm_grid[b], fS[b])
        fG_norm[b] = normalize_pdf(dm_grid[b], fG[b])

        FS[b] = cdf_from_pdf(dm_grid[b], fS_norm[b])
        FG[b] = cdf_from_pdf(dm_grid[b], fG_norm[b])

    return fS_norm, fG_norm, FS, FG


# ============================================================
# Main six-band classifier
# ============================================================

def student_t_copula_multiband(
    dm,
    dm_grid,
    fS,
    fG,
    NGS,
    R_S,
    R_G,
    nu_S,
    nu_G,
    fiducial_band='r',
    bands=None,
):
    """
    Compute per-band and final multiband stellar probabilities.

    Parameters
    ----------
    dm : dict
        dm[b] is an array of length N for each band.

    dm_grid : dict
        dm_grid[b] is the grid corresponding to fS[b] and fG[b].

    fS : dict
        Stellar morphology PDF for each band.

    fG : dict
        Galaxy morphology PDF for each band.

    NGS : dict
        Galaxy/star count ratio for each band.

    R_S : ndarray
        Student-t copula correlation matrix for stars.

    R_G : ndarray
        Student-t copula correlation matrix for galaxies.

    nu_S : float
        Student-t degrees of freedom for stars.

    nu_G : float
        Student-t degrees of freedom for galaxies.

    fiducial_band : str
        Band used to select final NGS.

        Example:
            fiducial_band='r'

        If:
            fiducial_band='none'

        the geometric mean of NGS[b] over the requested bands
        is used.

    bands : list or tuple, optional
        Bands used in the final classifier.

        Examples:
            bands=['r','i']
            bands=['g','r','i']
            bands=['u','g','r','i','z','y']

        If None, all six DEFAULT_BANDS are used.

    Returns
    -------
    result : dict
        Contains:

            result['pS_band'][b]
                one-band pS array for band b

            result['pS_final']
                final multiband Student-t-copula pS

            result['final_NGS']
                actual prior used

            result['bands']
                requested bands

            result['logLS']
                final stellar log likelihood

            result['logLG']
                final galaxy log likelihood

            result['logcS']
                stellar copula log density

            result['logcG']
                galaxy copula log density
    """
    if bands is None:
        bands = list(DEFAULT_BANDS)
    else:
        bands = list(bands)

    K = len(bands)

    if K < 1:
        raise ValueError("At least one band must be requested.")

    # --------------------------------------------------------
    # Check all required inputs.
    # --------------------------------------------------------

    for b in bands:
        for dictionary, name in [
            (dm, 'dm'),
            (dm_grid, 'dm_grid'),
            (fS, 'fS'),
            (fG, 'fG'),
            (NGS, 'NGS'),
        ]:
            if b not in dictionary:
                raise KeyError(
                    f"Band '{b}' is missing from {name}."
                )

    N = len(np.asarray(dm[bands[0]]))

    for b in bands:
        if len(np.asarray(dm[b])) != N:
            raise ValueError(
                "All dm[b] arrays must have the same length."
            )

    # --------------------------------------------------------
    # Correlation matrices.
    # --------------------------------------------------------

    R_S = validate_correlation_matrix(
        R_S, bands, name='R_S'
    )

    R_G = validate_correlation_matrix(
        R_G, bands, name='R_G'
    )

    # --------------------------------------------------------
    # Final NGS prior.
    # --------------------------------------------------------

    final_NGS = choose_final_NGS(
        NGS,
        fiducial_band=fiducial_band,
        bands=bands,
    )

    # --------------------------------------------------------
    # Marginal PDFs and CDFs.
    # --------------------------------------------------------

    fS_norm, fG_norm, FS, FG = prepare_marginals(
        dm_grid,
        fS,
        fG,
        bands,
    )

    # --------------------------------------------------------
    # Per-band probabilities.
    #
    # pS_b = fS_b /
    #        [fS_b + NGS_final fG_b]
    #
    # Note that the SAME final_NGS prior is used for every
    # one-band probability. This makes the output consistent
    # with the fiducial-prior convention.
    # --------------------------------------------------------

    pS_band = {}

    logLS_band = {}
    logLG_band = {}

    US = np.empty((N, K), dtype=float)
    UG = np.empty((N, K), dtype=float)

    for j, b in enumerate(bands):

        x = np.asarray(dm[b], dtype=float)

        fs = interpolate_pdf(
            dm_grid[b],
            fS_norm[b],
            x,
        )

        fg = interpolate_pdf(
            dm_grid[b],
            fG_norm[b],
            x,
        )

        logfs = np.log(fs)
        logfg = np.log(fg)

        logLS_band[b] = logfs
        logLG_band[b] = logfg

        # One-band posterior.
        logodds = (
            logfs
            - np.log(final_NGS)
            - logfg
        )

        pS_band[b] = 1.0 / (
            1.0 + np.exp(
                -np.clip(logodds, -745, 745)
            )
        )

        # Marginal CDF values for the copula.
        US[:, j] = interpolate_cdf(
            dm_grid[b],
            FS[b],
            x,
        )

        UG[:, j] = interpolate_cdf(
            dm_grid[b],
            FG[b],
            x,
        )

    # --------------------------------------------------------
    # Student-t copula terms.
    # --------------------------------------------------------

    if K == 1:
        # A one-dimensional copula is identically 1.
        logcS = np.zeros(N)
        logcG = np.zeros(N)
    else:
        logcS = log_student_t_copula_density(
            US,
            R_S,
            nu_S,
        )

        logcG = log_student_t_copula_density(
            UG,
            R_G,
            nu_G,
        )

    # --------------------------------------------------------
    # Multiband likelihoods.
    #
    # L_S = product fS_b * c_S
    # L_G = product fG_b * c_G
    # --------------------------------------------------------

    logLS = logcS.copy()
    logLG = logcG.copy()

    for b in bands:
        logLS += logLS_band[b]
        logLG += logLG_band[b]

    # --------------------------------------------------------
    # Final posterior.
    # --------------------------------------------------------

    logodds_final = (
        logLS
        - np.log(final_NGS)
        - logLG
    )

    pS_final = 1.0 / (
        1.0 + np.exp(
            -np.clip(logodds_final, -745, 745)
        )
    )

    return {
        'pS_band': pS_band,
        'pS_final': pS_final,
        'final_NGS': final_NGS,
        'bands': bands,
        'logLS': logLS,
        'logLG': logLG,
        'logcS': logcS,
        'logcG': logcG,
    }


# ============================================================
# Example usage
# ============================================================
#
# Suppose you have:
#
# dm['u'], dm['g'], ..., dm['y']
#
# dm_grid['u'], ..., dm_grid['y']
#
# fS['u'], ..., fS['y']
# fG['u'], ..., fG['y']
#
# NGS['u'], ..., NGS['y']
#
# and six-dimensional Student-t correlation matrices:
#
# R_S = ...
# R_G = ...
#
# with degrees of freedom:
#
# nu_S = ...
# nu_G = ...
#
# Then use all six bands:
#
# result = student_t_copula_multiband(
#     dm=dm,
#     dm_grid=dm_grid,
#     fS=fS,
#     fG=fG,
#     NGS=NGS,
#     R_S=R_S,
#     R_G=R_G,
#     nu_S=nu_S,
#     nu_G=nu_G,
#     fiducial_band='r',
#     bands=['u','g','r','i','z','y'],
# )
#
# pS_u = result['pS_band']['u']
# pS_g = result['pS_band']['g']
# pS_r = result['pS_band']['r']
# pS_i = result['pS_band']['i']
# pS_z = result['pS_band']['z']
# pS_y = result['pS_band']['y']
#
# pS_final = result['pS_final']
#
# With fiducial_band='r':
#
#     final_NGS = NGS['r']
#
# If instead:
#
#     fiducial_band='none'
#
# then:
#
#     final_NGS = geometric mean of the NGS values for the
#                 requested bands.
#
# For example, using only g,r,i:
#
# result_gri = student_t_copula_multiband(
#     dm=dm,
#     dm_grid=dm_grid,
#     fS=fS,
#     fG=fG,
#     NGS=NGS,
#     R_S=R_S[np.ix_([1,2,3],[1,2,3])],
#     R_G=R_G[np.ix_([1,2,3],[1,2,3])],
#     nu_S=nu_S,
#     nu_G=nu_G,
#     fiducial_band='r',
#     bands=['g','r','i'],
# )
#
# ------------------------------------------------------------
# Current two-band calibration
# ------------------------------------------------------------
#
# The two-band HST analysis gave approximately:
#
#     rho_S = 0.895
#     nu_S  = 2.01
#
#     rho_G = 0.982
#     nu_G  = 2.81
#
# These are NOT six-band correlation matrices. Do not simply
# insert these numbers into a six-dimensional matrix. For the
# six-band classifier, R_S and R_G need to be estimated for
# ugrizy.
#
# ------------------------------------------------------------
# Important conceptual point
# ------------------------------------------------------------
#
# The code does NOT multiply the six NGS values.
#
# For example, if
#
#     NGS = {'u': ..., 'g': ..., 'r': 9.29, ...}
#
# and fiducial_band='r', then
#
#     final_NGS = 9.29.
#
# This prior is applied ONCE to the final six-band likelihood
# ratio.
#
# ------------------------------------------------------------
# Optional subset
# ------------------------------------------------------------
#
# You can use any subset for which the corresponding submatrix
# of R_S and R_G is supplied:
#
#     bands=['r','i']
#
# or
#
#     bands=['g','r','i']
#
# or all six:
#
#     bands=['u','g','r','i','z','y']
#
