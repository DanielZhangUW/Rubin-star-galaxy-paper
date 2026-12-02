"""
Rubin multi-band star/galaxy classification using Gaussian copulas.

Inputs
------
dm[b]       : N-element array of dm measurements in band b
dm_grid[b]  : grid on which fS[b] and fG[b] are defined
fS[b]       : P(dm | star), separately normalized to integral 1
fG[b]       : P(dm | galaxy), separately normalized to integral 1
NGS[b]      : galaxy/star population count ratio in band b

Bands are ordered: u, g, r, i, z, y.

Outputs
-------
pS_band[b] : single-band star posterior probabilities
pS_all     : final multi-band star posterior probability

IMPORTANT
---------
The single-band pS values use the band-specific galaxy/star ratio NGS[b].

For the multi-band result, the band-specific priors are removed and the
class-conditional likelihoods are combined. A single final prior is then
applied. By default this is the geometric mean of the supplied band
galaxy/star ratios. You can instead provide final_NGS explicitly.

The multi-band likelihood uses Gaussian copulas with class-specific
correlation matrices RS and RG.

If RS=RG=I, the result reduces to the ordinary product of the six
class-conditional likelihood ratios.

For estimating RS and RG from an unlabeled Rubin sample, use the
estimate_correlation_matrices() function. It performs an iterative
soft-membership procedure.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import ndtri


BANDS = ("u", "g", "r", "i", "z", "y")
NBANDS = 6
EPS = 1e-10


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------

def _check_inputs(dm, dm_grid, fS, fG, NGS):
    """Check and standardize input dictionaries."""

    for b in BANDS:
        if b not in dm:
            raise ValueError(f"Missing dm for band '{b}'")
        if b not in dm_grid:
            raise ValueError(f"Missing dm_grid for band '{b}'")
        if b not in fS:
            raise ValueError(f"Missing fS for band '{b}'")
        if b not in fG:
            raise ValueError(f"Missing fG for band '{b}'")
        if b not in NGS:
            raise ValueError(f"Missing NGS for band '{b}'")

    N = len(np.asarray(dm["u"]))

    for b in BANDS:
        dm_b = np.asarray(dm[b], dtype=float)
        grid_b = np.asarray(dm_grid[b], dtype=float)
        fs_b = np.asarray(fS[b], dtype=float)
        fg_b = np.asarray(fG[b], dtype=float)

        if len(dm_b) != N:
            raise ValueError(f"dm[{b}] has length {len(dm_b)}, expected {N}")

        if len(grid_b) != len(fs_b):
            raise ValueError(f"dm_grid[{b}] and fS[{b}] have different lengths")

        if len(grid_b) != len(fg_b):
            raise ValueError(f"dm_grid[{b}] and fG[{b}] have different lengths")

        if np.any(np.diff(grid_b) <= 0):
            raise ValueError(f"dm_grid[{b}] must be strictly increasing")

        if NGS[b] <= 0:
            raise ValueError(f"NGS[{b}] must be positive")

    return N


def _normalize_pdf(grid, pdf):
    """Normalize a PDF on its grid."""

    pdf = np.asarray(pdf, dtype=float)
    pdf = np.maximum(pdf, 0.0)

    area = np.trapezoid(pdf, grid)

    if not np.isfinite(area) or area <= 0:
        raise ValueError("PDF has non-positive or non-finite integral")

    return pdf / area


def _make_cdf(grid, pdf):
    """Construct a normalized CDF from a grid PDF."""

    pdf = _normalize_pdf(grid, pdf)

    cdf = np.zeros(len(grid))
    cdf[1:] = cumulative_trapezoid(pdf, grid)

    cdf /= cdf[-1]

    return np.clip(cdf, EPS, 1.0 - EPS)


def _interp_pdf(dm_values, grid, pdf):
    """Interpolate a PDF at observed dm values."""

    pdf = np.maximum(pdf, EPS)

    return np.interp(
        dm_values,
        grid,
        pdf,
        left=EPS,
        right=EPS,
    )


def _interp_cdf(dm_values, grid, cdf):
    """Interpolate a CDF at observed dm values."""

    return np.interp(
        dm_values,
        grid,
        cdf,
        left=EPS,
        right=1.0 - EPS,
    )


def _stable_p_from_logodds(logodds_g):
    """
    Convert log galaxy odds to P(star) stably.

    logodds_g = log[P(G)/P(S)].
    """

    logodds_g = np.asarray(logodds_g, dtype=float)

    pS = np.empty_like(logodds_g)

    positive = logodds_g >= 0

    # For positive log odds:
    # pS = exp(-L)/(1+exp(-L))
    x = np.exp(-logodds_g[positive])
    pS[positive] = x / (1.0 + x)

    # For negative log odds:
    # pS = 1/(1+exp(L))
    x = np.exp(logodds_g[~positive])
    pS[~positive] = 1.0 / (1.0 + x)

    return pS


# ----------------------------------------------------------------------
# Single-band classification
# ----------------------------------------------------------------------

def single_band_probabilities(
    dm,
    dm_grid,
    fS,
    fG,
    NGS,
):
    """
    Calculate single-band P(star) for all six bands.

    The supplied NGS[b] is the galaxy/star count ratio:
        NGS[b] = N_G / N_S.

    Therefore:
        prior_G = NGS / (1 + NGS)
        prior_S = 1 / (1 + NGS)

    Returns
    -------
    pS_band : dict
        pS_band[b] is an N-element array.

    logBF_band : dict
        logBF_band[b] =
            log[fG(dm) / fS(dm)].

    loglikS, loglikG : dict
        Interpolated log class-conditional densities.
    """

    N = _check_inputs(
        dm, dm_grid, fS, fG, NGS
    )

    pS_band = {}
    logBF_band = {}
    loglikS = {}
    loglikG = {}

    for b in BANDS:

        grid = np.asarray(dm_grid[b], dtype=float)

        fs = _normalize_pdf(
            grid,
            fS[b]
        )

        fg = _normalize_pdf(
            grid,
            fG[b]
        )

        fs_at_dm = _interp_pdf(
            dm[b],
            grid,
            fs
        )

        fg_at_dm = _interp_pdf(
            dm[b],
            grid,
            fg
        )

        logS = np.log(
            np.maximum(fs_at_dm, EPS)
        )

        logG = np.log(
            np.maximum(fg_at_dm, EPS)
        )

        logBF = logG - logS

        # Band-specific prior odds G/S
        log_prior_odds_G = np.log(
            float(NGS[b])
        )

        pS = _stable_p_from_logodds(
            log_prior_odds_G + logBF
        )

        pS_band[b] = pS
        logBF_band[b] = logBF
        loglikS[b] = logS
        loglikG[b] = logG

    return (
        pS_band,
        logBF_band,
        loglikS,
        loglikG,
    )


# ----------------------------------------------------------------------
# Gaussian-copula transformation
# ----------------------------------------------------------------------

def make_class_copula_coordinates(
    dm,
    dm_grid,
    f,
):
    """
    Transform six-band dm values into Gaussian-copula coordinates.

    For each band:
        u = F(dm)
        z = Phi^{-1}(u)

    Returns
    -------
    z : ndarray, shape (N, 6)
    cdf_dict : dict
        CDF arrays on the original grids.
    """

    N = len(dm["u"])

    z = np.zeros(
        (N, NBANDS),
        dtype=float
    )

    cdf_dict = {}

    for j, b in enumerate(BANDS):

        grid = np.asarray(
            dm_grid[b],
            dtype=float
        )

        pdf = _normalize_pdf(
            grid,
            f[b]
        )

        cdf = _make_cdf(
            grid,
            pdf
        )

        u = _interp_cdf(
            np.asarray(dm[b], dtype=float),
            grid,
            cdf
        )

        z[:, j] = ndtri(u)

        cdf_dict[b] = cdf

    return z, cdf_dict


# ----------------------------------------------------------------------
# Weighted correlation
# ----------------------------------------------------------------------

def weighted_corr(z, weights):
    """
    Weighted Pearson correlation matrix.

    Parameters
    ----------
    z : (N, 6) array
    weights : (N,) array

    Returns
    -------
    R : (6, 6) correlation matrix
    """

    z = np.asarray(z, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if z.ndim != 2 or z.shape[1] != 6:
        raise ValueError("z must have shape (N, 6)")

    weights = np.maximum(
        weights,
        0.0
    )

    wsum = np.sum(weights)

    if wsum <= 0:
        raise ValueError("Sum of weights is zero")

    weights = weights / wsum

    mean = np.sum(
        z * weights[:, None],
        axis=0
    )

    dz = z - mean

    cov = (
        dz.T
        @ (dz * weights[:, None])
    )

    std = np.sqrt(
        np.maximum(
            np.diag(cov),
            EPS
        )
    )

    R = cov / np.outer(
        std,
        std
    )

    # Force exact symmetry and unit diagonal.
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)

    return R


def nearest_correlation_matrix(
    R,
    min_eigenvalue=1e-6
):
    """
    Project a symmetric matrix onto a positive-definite correlation matrix.

    This is a simple eigenvalue-clipping projection.
    """

    R = np.asarray(R, dtype=float)

    R = 0.5 * (R + R.T)

    eigval, eigvec = np.linalg.eigh(R)

    eigval = np.maximum(
        eigval,
        min_eigenvalue
    )

    R = (
        eigvec
        @ np.diag(eigval)
        @ eigvec.T
    )

    # Convert covariance-like matrix back to correlation matrix.
    d = np.sqrt(
        np.maximum(
            np.diag(R),
            EPS
        )
    )

    R = R / np.outer(d, d)

    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)

    return R


# ----------------------------------------------------------------------
# Initial independent-band probability
# ----------------------------------------------------------------------

def initial_multiband_pG(
    dm,
    dm_grid,
    fS,
    fG,
    final_NGS,
):
    """
    Initial multi-band P(G) using independent conditional likelihoods.

    IMPORTANT:
    The supplied fS and fG are treated as normalized class-conditional
    PDFs. The band-specific NGS values are NOT multiplied together.

    final_NGS is the single final galaxy/star prior ratio.
    """

    N = len(dm["u"])

    logLS = np.zeros(N)
    logLG = np.zeros(N)

    for b in BANDS:

        grid = np.asarray(
            dm_grid[b],
            dtype=float
        )

        fs = _normalize_pdf(
            grid,
            fS[b]
        )

        fg = _normalize_pdf(
            grid,
            fG[b]
        )

        fs_at_dm = _interp_pdf(
            dm[b],
            grid,
            fs
        )

        fg_at_dm = _interp_pdf(
            dm[b],
            grid,
            fg
        )

        logLS += np.log(
            np.maximum(fs_at_dm, EPS)
        )

        logLG += np.log(
            np.maximum(fg_at_dm, EPS)
        )

    logoddsG = (
        np.log(final_NGS)
        + logLG
        - logLS
    )

    pG = 1.0 - _stable_p_from_logodds(
        logoddsG
    )

    return pG


# ----------------------------------------------------------------------
# Gaussian-copula likelihood
# ----------------------------------------------------------------------

def copula_logpdf(
    dm,
    dm_grid,
    f,
    R,
):
    """
    Calculate the Gaussian-copula joint log PDF.

    f[b] is the class-conditional PDF in band b.

    R is the class-specific 6x6 correlation matrix.

    Returns
    -------
    logpdf : (N,) array
    """

    z, _ = make_class_copula_coordinates(
        dm,
        dm_grid,
        f
    )

    N = len(z)

    log_marginal = np.zeros(N)

    for b in BANDS:

        grid = np.asarray(
            dm_grid[b],
            dtype=float
        )

        pdf = _normalize_pdf(
            grid,
            f[b]
        )

        fb = _interp_pdf(
            dm[b],
            grid,
            pdf
        )

        log_marginal += np.log(
            np.maximum(
                fb,
                EPS
            )
        )

    R = nearest_correlation_matrix(R)

    Rinv = np.linalg.inv(R)

    sign, logdet = np.linalg.slogdet(R)

    if sign <= 0:
        raise ValueError(
            "Correlation matrix is not positive definite"
        )

    A = Rinv - np.eye(6)

    log_copula = (
        -0.5 * logdet
        -0.5 * np.einsum(
            "ni,ij,nj->n",
            z,
            A,
            z
        )
    )

    return (
        log_marginal
        + log_copula
    )


# ----------------------------------------------------------------------
# Estimate RS and RG from a large unlabeled Rubin sample
# ----------------------------------------------------------------------

def estimate_correlation_matrices(
    dm,
    dm_grid,
    fS,
    fG,
    NGS,
    fiducial_band=None,
    max_iter=30,
    tol=1e-4,
    verbose=True,
):
    """
    Estimate class-specific Gaussian-copula correlation matrices
    from an unlabeled Rubin sample.

    Parameters
    ----------
    dm : dict
        Six N-element dm arrays.

    dm_grid : dict
        Six dm grids.

    fS, fG : dict
        Separately normalized class-conditional PDFs.

    NGS : dict
        Band-specific galaxy/star count ratios.

        These are used to calculate single-band pS values.

    fiducial_band : str or None
        Fiducial band whose supplied NGS value is used as the final
        galaxy/star prior. Allowed values are 'u', 'g', 'r', 'i', 'z',
        'y', or 'none'/None. If 'none' or None, the geometric mean of
        the six supplied NGS values is used.

    Returns
    -------
    RS : (6,6) ndarray
        Star correlation matrix.

    RG : (6,6) ndarray
        Galaxy correlation matrix.

    pG : (N,) ndarray
        Final soft galaxy probabilities.

    history : dict
        Convergence history.
    """

    N = _check_inputs(
        dm, dm_grid, fS, fG, NGS
    )

    # --------------------------------------------------------------
    # Choose final prior from the fiducial band.
    # Only "none" / None uses the geometric mean.
    # --------------------------------------------------------------

    if fiducial_band is None:
        fiducial_band = "none"

    if isinstance(fiducial_band, str):
        fiducial_band = fiducial_band.lower()

    if fiducial_band == "none":
        final_NGS = np.exp(
            np.mean(
                np.log([NGS[b] for b in BANDS])
            )
        )
        if verbose:
            print("Using geometric-mean final NGS =", final_NGS)
    else:
        if fiducial_band not in BANDS:
            raise ValueError(
                "fiducial_band must be one of "
                f"{BANDS} or 'none'"
            )
        final_NGS = float(NGS[fiducial_band])
        if verbose:
            print(
                f"Using NGS from fiducial band "
                f"'{fiducial_band}': {final_NGS}"
            )

    if final_NGS <= 0:
        raise ValueError("The selected NGS must be positive")

    # --------------------------------------------------------------
    # Initial pG from independent-band likelihood model
    # --------------------------------------------------------------

    pG = initial_multiband_pG(
        dm,
        dm_grid,
        fS,
        fG,
        final_NGS
    )

    # --------------------------------------------------------------
    # Class-specific Gaussian coordinates
    # --------------------------------------------------------------

    zS, _ = make_class_copula_coordinates(
        dm,
        dm_grid,
        fS
    )

    zG, _ = make_class_copula_coordinates(
        dm,
        dm_grid,
        fG
    )

    # --------------------------------------------------------------
    # Initial correlation matrices
    # --------------------------------------------------------------

    RS = weighted_corr(
        zS,
        1.0 - pG
    )

    RG = weighted_corr(
        zG,
        pG
    )

    RS = nearest_correlation_matrix(RS)
    RG = nearest_correlation_matrix(RG)

    history = {
        "iteration": [],
        "max_dR": [],
        "max_dpG": [],
    }

    # --------------------------------------------------------------
    # EM-like iteration
    # --------------------------------------------------------------

    for iteration in range(max_iter):

        RS_old = RS.copy()
        RG_old = RG.copy()
        pG_old = pG.copy()

        # E-step:
        # calculate class-conditional copula likelihoods
        logLS = copula_logpdf(
            dm,
            dm_grid,
            fS,
            RS
        )

        logLG = copula_logpdf(
            dm,
            dm_grid,
            fG,
            RG
        )

        logoddsG = (
            np.log(final_NGS)
            + logLG
            - logLS
        )

        pS = _stable_p_from_logodds(
            logoddsG
        )

        pG = 1.0 - pS

        # M-step:
        # update class-specific correlations
        RS = weighted_corr(
            zS,
            1.0 - pG
        )

        RG = weighted_corr(
            zG,
            pG
        )

        RS = nearest_correlation_matrix(
            RS
        )

        RG = nearest_correlation_matrix(
            RG
        )

        max_dR = max(
            np.max(np.abs(RS - RS_old)),
            np.max(np.abs(RG - RG_old))
        )

        max_dpG = np.max(
            np.abs(pG - pG_old)
        )

        history["iteration"].append(
            iteration + 1
        )

        history["max_dR"].append(
            max_dR
        )

        history["max_dpG"].append(
            max_dpG
        )

        if verbose:
            print(
                f"iteration {iteration + 1:2d}: "
                f"max dR = {max_dR:.3e}, "
                f"max dpG = {max_dpG:.3e}"
            )

        if (
            max_dR < tol
            and max_dpG < tol
        ):
            if verbose:
                print("Converged.")
            break

    return RS, RG, pG, history


# ----------------------------------------------------------------------
# Final classifier for all bands or a selected subset
# ----------------------------------------------------------------------

def multiband_pS(
    dm,
    dm_grid,
    fS,
    fG,
    RS,
    RG,
    final_NGS,
    bands=None,
):
    """
    Calculate final multi-band P(star).

    Parameters
    ----------
    bands : list/tuple or None
        Bands to use.

        Examples:
            None          -> u,g,r,i,z,y
            ['r', 'i']    -> r and i only
            ['g','r','i'] -> g,r,i

    IMPORTANT:
    The supplied RS and RG must correspond to the same band ordering.
    If a subset is requested, the appropriate submatrix is extracted.

    final_NGS : float
        Single final galaxy/star prior ratio.

    Returns
    -------
    pS : N-element array
    """

    if bands is None:
        bands = list(BANDS)
    else:
        bands = list(bands)

    for b in bands:
        if b not in BANDS:
            raise ValueError(
                f"Unknown band '{b}'"
            )

    indices = [
        BANDS.index(b)
        for b in bands
    ]

    N = len(dm["u"])

    # --------------------------------------------------------------
    # Build sub-correlation matrices
    # --------------------------------------------------------------

    RS_sub = nearest_correlation_matrix(
        np.asarray(RS)[
            np.ix_(indices, indices)
        ]
    )

    RG_sub = nearest_correlation_matrix(
        np.asarray(RG)[
            np.ix_(indices, indices)
        ]
    )

    # --------------------------------------------------------------
    # Transform the selected bands
    # --------------------------------------------------------------

    zS_full, _ = make_class_copula_coordinates(
        dm,
        dm_grid,
        fS
    )

    zG_full, _ = make_class_copula_coordinates(
        dm,
        dm_grid,
        fG
    )

    zS = zS_full[:, indices]
    zG = zG_full[:, indices]

    # --------------------------------------------------------------
    # Marginal likelihoods
    # --------------------------------------------------------------

    logLS = np.zeros(N)
    logLG = np.zeros(N)

    for b in bands:

        grid = np.asarray(
            dm_grid[b],
            dtype=float
        )

        fs = _normalize_pdf(
            grid,
            fS[b]
        )

        fg = _normalize_pdf(
            grid,
            fG[b]
        )

        fs_at_dm = _interp_pdf(
            dm[b],
            grid,
            fs
        )

        fg_at_dm = _interp_pdf(
            dm[b],
            grid,
            fg
        )

        logLS += np.log(
            np.maximum(
                fs_at_dm,
                EPS
            )
        )

        logLG += np.log(
            np.maximum(
                fg_at_dm,
                EPS
            )
        )

    # --------------------------------------------------------------
    # Copula terms
    # --------------------------------------------------------------

    def copula_term(z, R):

        Rinv = np.linalg.inv(R)

        sign, logdet = np.linalg.slogdet(R)

        if sign <= 0:
            raise ValueError(
                "Correlation matrix is not positive definite"
            )

        A = Rinv - np.eye(
            len(indices)
        )

        return (
            -0.5 * logdet
            -0.5 * np.einsum(
                "ni,ij,nj->n",
                z,
                A,
                z
            )
        )

    logLS += copula_term(
        zS,
        RS_sub
    )

    logLG += copula_term(
        zG,
        RG_sub
    )

    # --------------------------------------------------------------
    # Apply ONE final prior
    # --------------------------------------------------------------

    logoddsG = (
        np.log(final_NGS)
        + logLG
        - logLS
    )

    return _stable_p_from_logodds(
        logoddsG
    )


# ----------------------------------------------------------------------
# Complete convenience function
# ----------------------------------------------------------------------

def classify_sample(
    dm,
    dm_grid,
    fS,
    fG,
    NGS,
    fiducial_band=None,
    fit_correlations=True,
    RS=None,
    RG=None,
    max_iter=30,
    tol=1e-4,
    verbose=True,
):
    """
    Complete workflow.

    Returns
    -------
    result : dict

        result["pS_band"]["u"] etc.
            Single-band star probabilities.

        result["pS_all"]
            Six-band star probability.

        result["RS"]
            Star correlation matrix.

        result["RG"]
            Galaxy correlation matrix.

        result["pS_subsets"]
            Dictionary of useful subset classifications.

    """

    # Single-band results
    (
        pS_band,
        logBF_band,
        loglikS,
        loglikG,
    ) = single_band_probabilities(
        dm,
        dm_grid,
        fS,
        fG,
        NGS
    )

    # Estimate or use supplied correlation matrices
    if fit_correlations:

        RS, RG, pG, history = (
            estimate_correlation_matrices(
                dm,
                dm_grid,
                fS,
                fG,
                NGS,
                fiducial_band=fiducial_band,
                max_iter=max_iter,
                tol=tol,
                verbose=verbose
            )
        )

    else:

        if RS is None or RG is None:
            raise ValueError(
                "RS and RG must be supplied when "
                "fit_correlations=False"
            )

        history = None

    # Select the final prior from the fiducial band.
    # Only "none" / None uses the geometric mean.
    if fiducial_band is None:
        fiducial_band = "none"

    if isinstance(fiducial_band, str):
        fiducial_band = fiducial_band.lower()

    if fiducial_band == "none":
        final_NGS = np.exp(
            np.mean(
                np.log([NGS[b] for b in BANDS])
            )
        )
    else:
        if fiducial_band not in BANDS:
            raise ValueError(
                "fiducial_band must be one of "
                f"{BANDS} or 'none'"
            )
        final_NGS = float(NGS[fiducial_band])

    if final_NGS <= 0:
        raise ValueError("The selected NGS must be positive")

    # Six-band result
    pS_all = multiband_pS(
        dm,
        dm_grid,
        fS,
        fG,
        RS,
        RG,
        final_NGS,
        bands=None
    )

    # Example useful subsets
    pS_subsets = {}

    for subset_name, subset_bands in {
        "gr": ["g", "r"],
        "ri": ["r", "i"],
        "gri": ["g", "r", "i"],
        "riz": ["r", "i", "z"],
        "ugrizy": ["u", "g", "r", "i", "z", "y"],
    }.items():

        pS_subsets[subset_name] = (
            multiband_pS(
                dm,
                dm_grid,
                fS,
                fG,
                RS,
                RG,
                final_NGS,
                bands=subset_bands
            )
        )

    return {
        "pS_band": pS_band,
        "logBF_band": logBF_band,
        "loglikS": loglikS,
        "loglikG": loglikG,
        "pS_all": pS_all,
        "pS_subsets": pS_subsets,
        "RS": RS,
        "RG": RG,
        "final_NGS": final_NGS,
        "history": history,
    }


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------
#
# dm = {
#     "u": dm_u,
#     "g": dm_g,
#     "r": dm_r,
#     "i": dm_i,
#     "z": dm_z,
#     "y": dm_y,
# }
#
# dm_grid = {
#     "u": grid_u,
#     "g": grid_g,
#     "r": grid_r,
#     "i": grid_i,
#     "z": grid_z,
#     "y": grid_y,
# }
#
# fS = {
#     "u": fS_u,
#     "g": fS_g,
#     "r": fS_r,
#     "i": fS_i,
#     "z": fS_z,
#     "y": fS_y,
# }
#
# fG = {
#     "u": fG_u,
#     "g": fG_g,
#     "r": fG_r,
#     "i": fG_i,
#     "z": fG_z,
#     "y": fG_y,
# }
#
# NGS = {
#     "u": NG_u,
#     "g": NG_g,
#     "r": NG_r,
#     "i": NG_i,
#     "z": NG_z,
#     "y": NG_y,
# }
#
# result = classify_sample(
#     dm,
#     dm_grid,
#     fS,
#     fG,
#     NGS,
#     fiducial_band="r",     # use NGS["r"] as final prior
#     fit_correlations=True
# )
#
# Single-band probabilities:
#
# pS_u = result["pS_band"]["u"]
# pS_g = result["pS_band"]["g"]
# ...
#
# All six bands:
#
# pS_all = result["pS_all"]
#
# Subsets:
#
# pS_ri = result["pS_subsets"]["ri"]
# pS_gri = result["pS_subsets"]["gri"]
#
# Correlation matrices:
#
# RS = result["RS"]
# RG = result["RG"]
#
# If you already know RS and RG and do not want to fit them:
#
# result = classify_sample(
#     dm,
#     dm_grid,
#     fS,
#     fG,
#     NGS,
#     fiducial_band="r",
#     fit_correlations=False,
#     RS=RS,
#     RG=RG
# )
#
# ----------------------------------------------------------------------
