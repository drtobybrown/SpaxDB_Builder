# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma
import pandas as pd
from apj_formatter import formatter
import seaborn as sns
from astropy.io import fits
from extinction import ccm89, remove
from matplotlib import rcParams


# Import orthogonal distance calculation
try:
    from .orthogonal_distance import calculate_orthogonal_distance_to_curve, J20_sf_p1
except ImportError:
    from orthogonal_distance import calculate_orthogonal_distance_to_curve, J20_sf_p1


def apply_snr_threshold(
    flux,
    flux_err,
    snr_threshold=3,
    flux_threshold=None,
    flux_percentile=None,
    sb_threshold=None,
    pixel_scale=0.2,
    scale_factor=1,
):
    """
    Apply SNR cut and optional flux threshold to the flux data.

    Parameters:
    flux (ndarray): Flux data array.
    flux_err (ndarray): Flux error data array.
    snr_threshold (float): SNR threshold for the cut. Defaults to 3.
    flux_threshold (float, optional): Absolute flux threshold. If provided, mask values below this.
    flux_percentile (float, optional): Percentile (0-100) of flux to use as threshold. If provided, mask values below this percentile.
    sb_threshold (float, optional): Surface brightness threshold in erg/s/cm^2/arcsec^2. If provided, will be converted to a flux threshold.
    pixel_scale (float, optional): Pixel scale in arcsec/pixel. Defaults to 0.2.
    scale_factor (float, optional): Flux scaling factor. Defaults to 1.

    Returns:
    ndarray: Masked array with SNR and flux cut(s) applied.
    """
    snr = flux / flux_err
    mask = snr < snr_threshold

    # If sb_threshold is provided, convert to flux threshold
    if sb_threshold is not None:
        # flux = sb * pixel_scale**2 / scale_factor
        flux_threshold_sb = sb_threshold * pixel_scale**2 / scale_factor
        if (flux_threshold is None) or (flux_threshold_sb > flux_threshold):
            flux_threshold = flux_threshold_sb

    # Apply absolute flux threshold if provided
    if flux_threshold is not None:
        mask = mask | (flux < flux_threshold)

    # Apply percentile-based flux threshold if provided
    if flux_percentile is not None:
        # Compute the percentile threshold, ignoring masked/invalid values
        if np.ma.is_masked(flux):
            valid_flux = flux.compressed()
        else:
            valid_flux = flux[~np.isnan(flux)]
        if valid_flux.size > 0:
            perc_thresh = np.percentile(valid_flux, flux_percentile)
            mask = mask | (flux < perc_thresh)

    return np.ma.masked_where(mask, flux)


def correct_extinction(flux_data):
    # wavelengths (AIR) for each flux array
    wavelengths_air = get_wavelengths_air()

    # Theoretical Balmer decrement for case B recombination
    balmer_dec_theory = 2.86

    # Observed Balmer decrement (H-alpha flux / H-beta flux)
    balmer_dec_observed = flux_data["balmer_dec_observed"]

    # Set unphysical observed values to theoretical value, 2.86
    balmer_dec_observed[balmer_dec_observed < balmer_dec_theory] = balmer_dec_theory

    # Total-to-selective extinction ratio
    Rv = 3.1

    # Calculate the extinction coefficients for H-alpha and H-beta
    """
    Av = Rv *EBV
    A(lambda) = k(lambda)*EBV
    A(lambda) = k(lambda)*Av/Rv
    k(lambda) = Rv * A(lambda)/Av
    """
    k_ha = ccm89(np.array([6562.8]), 1, Rv) * Rv
    k_hb = ccm89(np.array([4861.36]), 1, Rv) * Rv

    # Calculate the color excess E(B-V)
    EBV = (-2.5 / (k_ha - k_hb)) * np.log10(balmer_dec_observed / balmer_dec_theory)

    # Calculate the v-band extinction Av
    Av = EBV * Rv

    # Vectorize the ccm89 function to allow element-wise application to arrays
    vectorized_ccm89 = np.vectorize(
        lambda wavelength, av_i: ccm89(np.array([wavelength]), av_i, Rv)
    )

    # apply extinction correction to each flux array
    for flux_name, wavelength in wavelengths_air.items():
        # Calculate the extinction at each wavelength using the vectorized function
        A_lam = vectorized_ccm89(wavelength, Av)

        # Correct the observed fluxes for extinction
        flux_array = flux_data[flux_name]
        flux_data[flux_name] = remove(A_lam, flux_array, inplace=True)

    return flux_data


def read_fits_data(fits_file):
    """
    Read flux data from a FITS file.

    Parameters:
    fits_file (str): Path to the FITS file.

    Returns:
    dict: A dictionary containing flux data arrays.
    """
    with fits.open(fits_file) as hdul:
        flux_data = {
            "hb_flux": hdul["HB4861_FLUX"].data,
            "oiii4958_flux": hdul["OIII4958_FLUX"].data,
            "oiii5006_flux": hdul["OIII5006_FLUX"].data,
            "nii6548_flux": hdul["NII6548_FLUX"].data,
            "ha_flux": hdul["HA6562_FLUX"].data,
            "nii6583_flux": hdul["NII6583_FLUX"].data,
            "sii6716_flux": hdul["SII6716_FLUX"].data,
            "sii6730_flux": hdul["SII6730_FLUX"].data,
            "hb_flux_err": hdul["HB4861_FLUX_ERR"].data,
            "oiii4958_flux_err": hdul["OIII4958_FLUX_ERR"].data,
            "oiii5006_flux_err": hdul["OIII5006_FLUX_ERR"].data,
            "nii6548_flux_err": hdul["NII6548_FLUX_ERR"].data,
            "ha_flux_err": hdul["HA6562_FLUX_ERR"].data,
            "nii6583_flux_err": hdul["NII6583_FLUX_ERR"].data,
            "sii6716_flux_err": hdul["SII6716_FLUX_ERR"].data,
            "sii6730_flux_err": hdul["SII6730_FLUX_ERR"].data,
            "ha_vel": hdul["HA6562_VEL"].data,
            "nii6583_vel": hdul["NII6583_VEL"].data,
            "sii6716_vel": hdul["SII6716_VEL"].data,
            "ha_sigma": hdul["HA6562_SIGMA"].data,
            "nii6583_sigma": hdul["NII6583_SIGMA"].data,
            "sii6716_sigma": hdul["SII6716_SIGMA"].data,
            "bin_id": hdul["BIN_ID"].data,
        }
    return flux_data


def calculate_flux_ratios(flux_data):
    """
    Calculate the flux ratios and add them to the flux_data dictionary.

    Parameters:
    flux_data (dict): Dictionary containing flux data arrays.

    Returns:
    dict: Updated flux_data dictionary with flux ratios.
    """
    # flux_data["oiii_oi_ratio"] = ma.masked_invalid(
    #     flux_data["oiii_flux"] / flux_data["oi_flux"]
    # )
    flux_data["oiii_hb_ratio"] = ma.masked_invalid(
        flux_data["oiii_flux"] / flux_data["hb_flux"]
    )
    flux_data["oiii_nii_ratio"] = ma.masked_invalid(
        flux_data["oiii_flux"] / flux_data["nii_flux"]
    )
    flux_data["oiii_sii_ratio"] = ma.masked_invalid(
        flux_data["oiii_flux"] / flux_data["sii_flux"]
    )
    flux_data["sii_ha_ratio"] = ma.masked_invalid(
        flux_data["sii_flux"] / flux_data["ha_flux"]
    )
    flux_data["nii_ha_ratio"] = ma.masked_invalid(
        flux_data["nii_flux"] / flux_data["ha_flux"]
    )
    # flux_data["oi_ha_ratio"] = ma.masked_invalid(
    #     flux_data["oi_flux"] / flux_data["ha_flux"]
    # )
    flux_data["ha_hb_ratio"] = ma.masked_invalid(
        flux_data["ha_flux"] / flux_data["hb_flux"]
    )
    flux_data["sii_ratio"] = ma.masked_invalid(
        flux_data["sii6716_flux"] / flux_data["sii6730_flux"]
    )
    # flux_data["nii_ratio"] = ma.masked_invalid(
    #     flux_data["nii5754_flux"] / flux_data["nii_flux"]
    # )
    return flux_data


def kewley_sf_nii(log_nii_ha):
    """Star forming classification line for log([NII]/Ha)."""
    return 0.61 / (log_nii_ha - 0.05) + 1.3


def kewley_sf_sii(log_sii_ha):
    """Star forming classification line for log([SII]/Ha)."""
    return 0.72 / (log_sii_ha - 0.32) + 1.3


def kewley_sf_oi(log_oi_ha):
    """Star forming classification line for log([OI]/Ha)."""
    return 0.73 / (log_oi_ha + 0.59) + 1.33


def kewley_comp_nii(log_nii_ha):
    """Composite classification line for log([NII]/Ha)."""
    return 0.61 / (log_nii_ha - 0.47) + 1.19


def kewley_agn_sii(log_sii_ha):
    """Seyfert/LINER classification line for log([SII]/Ha)."""
    return 1.89 * log_sii_ha + 0.76


def kewley_agn_oi(log_oi_ha):
    """Seyfert/LINER classification line for log([OI]/Ha)."""
    return 1.18 * log_oi_ha + 1.30


# Ji and Yan, 2020 functions
def J20_p1(n2, s2, r3):
    """Calculate p1 parameter from Ji and Yan, 2020."""
    return 0.63 * n2 + 0.51 * s2 + 0.59 * r3


def J20_p2(n2, s2, r3):
    """Calculate p2 parameter from Ji and Yan, 2020."""
    return -0.63 * n2 + 0.78 * s2


def bpt_classify(flux_data):
    """
    Calculate the BPT classification for the given flux_data arrays.

    Parameters:
    flux_data (dict): Dictionary containing flux data arrays.

    Returns:
    nii_ha_class, sii_ha_class, oi_ha_class (3 masked arrays): BPT classification arrays.
    """

    # Calculates masks for each emission mechanism according to the paper boundaries.
    # The log_nii_ha < 0.05, log_sii_ha < 0.32, etc are necessary because the classification lines
    # diverge and we only want the region before the asymptota.
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])
    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
    # log_oi_ha = np.ma.log10(flux_data["oi_ha_ratio"])

    # fmt: off
    sf_mask_nii = ((log_oiii_hb < kewley_sf_nii(log_nii_ha)) & (log_nii_ha < 0.05)).filled(False)
    sf_mask_sii = ((log_oiii_hb < kewley_sf_sii(log_sii_ha)) & (log_sii_ha < 0.32)).filled(False)
    # sf_mask_oi = ((log_oiii_hb < kewley_sf_oi(log_oi_ha)) & (log_oi_ha < -0.59)).filled(False)
    sf_mask = sf_mask_nii & sf_mask_sii # & sf_mask_oi

    comp_mask = ((log_oiii_hb > kewley_sf_nii(log_nii_ha)) & (log_nii_ha < 0.05)).filled(False) & \
                ((log_oiii_hb < kewley_comp_nii(log_nii_ha)) & (log_nii_ha < 0.465)).filled(False)

    agn_mask_nii = ((log_oiii_hb > kewley_comp_nii(log_nii_ha)) |
                    (log_nii_ha > 0.465)).filled(False)
    agn_mask_sii = ((log_oiii_hb > kewley_sf_sii(log_sii_ha)) |
                    (log_sii_ha > 0.32)).filled(False)
    # agn_mask_oi = ((log_oiii_hb > kewley_sf_oi(log_oi_ha)) |
    #                 (log_oi_ha > -0.59)).filled(False)
    agn_mask = agn_mask_nii & agn_mask_sii # & agn_mask_oi

    seyfert_mask_sii = agn_mask_sii & (kewley_agn_sii(log_sii_ha) < log_oiii_hb).filled(False)
    # seyfert_mask_oi = agn_mask_oi & (kewley_agn_oi(log_oi_ha) < log_oiii_hb).filled(False)
    seyfert_mask = seyfert_mask_sii # & seyfert_mask_oi

    liner_mask_sii = agn_mask_sii & (kewley_agn_sii(log_sii_ha) > log_oiii_hb).filled(False)
    # liner_mask_oi = agn_mask_oi & (kewley_agn_oi(log_oi_ha) > log_oiii_hb).filled(False)
    liner_mask = liner_mask_sii # & liner_mask_oi
    # fmt: on

    # The ambiguous mask are spaxels that are not invalid but don't fall into any of the
    # emission mechanism classifications.
    ambiguous_mask = ~(sf_mask | comp_mask | seyfert_mask | liner_mask)

    bpt_classification = {
        "sf": {
            "global": np.ma.masked_where(~sf_mask, sf_mask),
            "nii": np.ma.masked_where(~sf_mask_nii, sf_mask_nii),
            "sii": np.ma.masked_where(~sf_mask_sii, sf_mask_sii),
            # "oi": np.ma.masked_where(~sf_mask_oi, sf_mask_oi),
        },
        "comp": {
            "global": np.ma.masked_where(~comp_mask, comp_mask),
            "nii": np.ma.masked_where(~comp_mask, comp_mask),
            # "oi": np.ma.masked_where(~comp_mask, comp_mask),
        },
        "agn": {
            "global": np.ma.masked_where(~agn_mask, agn_mask),
            "nii": np.ma.masked_where(~agn_mask_nii, agn_mask_nii),
            "sii": np.ma.masked_where(~agn_mask_sii, agn_mask_sii),
            # "oi": np.ma.masked_where(~agn_mask_oi, agn_mask_oi),
        },
        "seyfert": {
            "global": np.ma.masked_where(~seyfert_mask, seyfert_mask),
            "sii": np.ma.masked_where(~seyfert_mask_sii, seyfert_mask_sii),
            # "oi": np.ma.masked_where(~seyfert_mask_oi, seyfert_mask_oi),
        },
        "liner": {
            "global": np.ma.masked_where(~liner_mask, liner_mask),
            "sii": np.ma.masked_where(~liner_mask_sii, liner_mask_sii),
            # "oi": np.ma.masked_where(~liner_mask_oi, liner_mask_oi),
        },
        "ambiguous": {"global": np.ma.masked_where(~ambiguous_mask, ambiguous_mask)},
    }

    nii_ha_class = np.zeros_like(log_nii_ha)
    nii_ha_class[bpt_classification["sf"]["nii"]] = 1
    nii_ha_class[bpt_classification["comp"]["nii"]] = 2
    nii_ha_class[bpt_classification["agn"]["nii"]] = 3
    nii_ha_class = np.ma.masked_where(nii_ha_class == 0, nii_ha_class)

    sii_ha_class = np.zeros_like(log_sii_ha)
    sii_ha_class[bpt_classification["sf"]["sii"]] = 1
    sii_ha_class[bpt_classification["liner"]["sii"]] = 2
    sii_ha_class[bpt_classification["seyfert"]["sii"]] = 3
    sii_ha_class = np.ma.masked_where(sii_ha_class == 0, sii_ha_class)

    # oi_ha_class = np.zeros_like(log_oi_ha)
    # oi_ha_class[bpt_classification["sf"]["oi"]] = 1
    # oi_ha_class[bpt_classification["liner"]["oi"]] = 2
    # oi_ha_class[bpt_classification["seyfert"]["oi"]] = 3
    # oi_ha_class = np.ma.masked_where(oi_ha_class == 0, oi_ha_class)

    return nii_ha_class, sii_ha_class  # , oi_ha_class


# Note: calculate_distances_to_nearest function removed as it's replaced by orthogonal distance calculations


def photoionization_boundary_distance(
    flux_data, nii_function=kewley_sf_nii, sii_function=kewley_sf_sii
):
    """
    Calculate the orthogonal distances to the Kewley et al. (2001) photo-ionization boundaries for
    [OIII]/H-beta versus [NII]/H-alpha and [SII]/H-alpha emission line ratio diagrams.

    Parameters
    ----------
    flux_data : dict
        Dictionary of flux arrays for each emission line.
    nii_function : function, optional
        Function defining the NII boundary curve. Defaults to kewley_comp_nii.
    sii_function : function, optional
        Function defining the SII boundary curve. Defaults to None.

    Returns
    -------
    orthogonal_distance_nii, orthogonal_distance_sii : tuple
        The orthogonal distances to the Kewley et al. (2001) curves for [NII]/H-alpha and [SII]/H-alpha, respectively.
    """

    # Calculate log ratios
    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])

    # Calculate orthogonal distance to NII boundary
    # Convert masked arrays to regular arrays with NaN for masked values
    p1_nii = log_oiii_hb.filled(np.nan)
    p2_nii = log_nii_ha.filled(np.nan)

    # Remove NaN values for calculation
    valid_mask = ~(np.isnan(p1_nii) | np.isnan(p2_nii))
    p1_valid = p1_nii[valid_mask]
    p2_valid = p2_nii[valid_mask]

    if len(p1_valid) > 0:
        if nii_function == kewley_sf_nii:
            x_low, x_high = -1.5, -0.1
        elif nii_function == kewley_comp_nii:
            x_low, x_high = -2.0, 0.3
        else:
            x_low, x_high = -2.0, 0.4
        orthogonal_distance_nii_valid = calculate_orthogonal_distance_to_curve(
            p1_valid,
            p2_valid,
            nii_function,
            x_low=x_low,
            x_high=x_high,  # Valid range for NII boundary
        )

        # Create full array with NaN for invalid values
        orthogonal_distance_nii = np.full_like(p1_nii, np.nan)
        orthogonal_distance_nii[valid_mask] = orthogonal_distance_nii_valid
    else:
        orthogonal_distance_nii = np.full_like(p1_nii, np.nan)

    # Calculate orthogonal distance to SII boundary if function provided
    if sii_function is not None:
        log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
        p1_sii = log_oiii_hb.filled(np.nan)
        p2_sii = log_sii_ha.filled(np.nan)

        # Remove NaN values for calculation
        valid_mask_sii = ~(np.isnan(p1_sii) | np.isnan(p2_sii))
        p1_valid_sii = p1_sii[valid_mask_sii]
        p2_valid_sii = p2_sii[valid_mask_sii]

        if len(p1_valid_sii) > 0:
            orthogonal_distance_sii_valid = calculate_orthogonal_distance_to_curve(
                p1_valid_sii,
                p2_valid_sii,
                sii_function,
                x_low=-2.0,
                x_high=0.2,  # Valid range for SII boundary
            )

            # Create full array with NaN for invalid values
            orthogonal_distance_sii = np.full_like(p1_sii, np.nan)
            orthogonal_distance_sii[valid_mask_sii] = orthogonal_distance_sii_valid
        else:
            orthogonal_distance_sii = np.full_like(p1_sii, np.nan)
    else:
        orthogonal_distance_sii = None

    return orthogonal_distance_nii, orthogonal_distance_sii


def calculate_J20_orthogonal_distance(flux_data):
    """
    Calculate the orthogonal distance to the Ji and Yan (2020) photoionization boundary.

    Parameters
    ----------
    flux_data : dict
        Dictionary of flux arrays for each emission line.

    Returns
    -------
    orthogonal_distance_J20 : array
        Orthogonal distance to the J20 boundary curve.
    """
    # Calculate log ratios
    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])

    # Calculate p1 and p2 parameters
    p1 = J20_p1(log_nii_ha, log_sii_ha, log_oiii_hb)
    p2 = J20_p2(log_nii_ha, log_sii_ha, log_oiii_hb)

    # Convert masked arrays to regular arrays with NaN for masked values
    p1_array = p1.filled(np.nan)
    p2_array = p2.filled(np.nan)

    # Remove NaN values for calculation
    valid_mask = ~(np.isnan(p1_array) | np.isnan(p2_array))
    p1_valid = p1_array[valid_mask]
    p2_valid = p2_array[valid_mask]

    if len(p1_valid) > 0:
        orthogonal_distance_J20_valid = calculate_orthogonal_distance_to_curve(
            p1_valid,
            p2_valid,
            J20_sf_p1,
            x_low=-0.4,
            x_high=0.1,  # Valid range for J20 boundary (p2 values)
        )

        # Create full array with NaN for invalid values
        orthogonal_distance_J20 = np.full_like(p1_array, np.nan)
        orthogonal_distance_J20[valid_mask] = orthogonal_distance_J20_valid
    else:
        orthogonal_distance_J20 = np.full_like(p1_array, np.nan)

    return orthogonal_distance_J20


def calculate_photoionization_J20(flux_data):
    """
    Calculate boolean flags for photoionization classification based on different boundaries.

    Parameters
    ----------
    flux_data : dict
        Dictionary of flux arrays for each emission line.

    Returns
    -------
    photoionized_nii_Ke01, photoionized_sii_Ke01, photoionized_J20 : tuple
        Boolean arrays indicating photoionization status for different boundaries.
    """
    # Calculate log ratios
    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])

    # L20 boundary: photoionized if p1 < J20_sf_p1(p2)
    p1 = J20_p1(log_nii_ha, log_sii_ha, log_oiii_hb)
    p2 = J20_p2(log_nii_ha, log_sii_ha, log_oiii_hb)
    photoionized_J20 = (p1 < J20_sf_p1(p2)).filled(False)

    return photoionized_J20


def flux_to_sb(flux, scale_factor=1, pixel_scale=0.2):
    """
    Convert flux in erg/s/cm^2 to surface brightness in erg/s/cm^2/arcsec^2.

    Parameters
    ----------
    flux : array-like
        Flux in erg/s/cm^2.
    scale_factor : float, optional
        Flux scaling factor, e.g., 1e-20
    pixel_scale : float, optional
        Pixel scale in arcsec/pixel. Defaults to 0.2 (MUSE pixel scale).

    Returns
    -------
    sb : array-like
        Surface brightness in erg/s/cm^2/arcsec^2.
    """
    return flux * scale_factor / pixel_scale**2


def convert_surface_brightness(S_arcsec2, D_mpc):
    """
    Convert surface brightness from erg/s/cm^2/arcsec^2 to erg/s/kpc^2.

    Parameters:
    - S_arcsec2: Surface brightness in erg/s/cm^2/arcsec^2
    - D_mpc: Distance to the object in megaparsecs

    Returns:
    - Surface brightness in erg/s/kpc^2
    """
    # Constants
    pc_to_cm = 3.086e18
    arcsec_to_radian = 1 / 206265
    kpc_to_cm = 1e3 * pc_to_cm

    # Convert distance to cm
    D_cm = D_mpc * 1e6 * pc_to_cm

    # Step 1: Convert flux per cm^2 per arcsec^2 to luminosity per arcsec^2
    flux_to_lum_per_arcsec2 = 4 * np.pi * D_cm**2

    # Step 2: Convert per arcsec^2 to per kpc^2
    arcsec2_to_kpc2_area = (D_cm * arcsec_to_radian) ** 2  # in cm^2
    cm2_per_kpc2 = kpc_to_cm**2

    # Total conversion factor
    conversion_factor = flux_to_lum_per_arcsec2 / arcsec2_to_kpc2_area * cm2_per_kpc2

    return S_arcsec2 * conversion_factor


def plot_surface_brightness(
    data, lines, labels=None, galaxy=None, survey="mauve-muse", save_fig=False, **kwargs
):

    sns.set_context("paper")
    sns.set_style("ticks")

    # use latex style
    style = {
        "text.usetex": True,
        "font.family": "serif",
        "xtick.bottom": True,
        "ytick.left": True,
    }
    rcParams.update(style)

    if labels is None:
        labels = lines

    fig = formatter.figure(wide=False, aspect_ratio=1)
    ax = fig.add_subplot(111)

    for line, label in zip(lines, labels):

        sb = flux_to_sb(data[line], scale_factor=1e-20, pixel_scale=0.2)

        sns.ecdfplot(
            x=sb,
            complementary=True,
            log_scale=True,
            ax=ax,
            lw=0.8,
            label=label,
            **kwargs,
        )

        # print surface brightness at 95th percentile
        sb_5 = np.nanpercentile(sb, 5)

        # to erg/s/cm^2/spaxel
        sb_5_spaxel = sb_5 * 0.2**2

        # convert from erg/s/cm^2/arcsec^2 to erg/s/kpc^2
        if survey == "mauve-muse":
            sb_5_kpc = sb_5 * 1.05027e-43 * 0.08**2

        caption_text = (
            f"The {label} surface brightness at the 5th percentile is "
            f"{sb_5:.1e} erg/s/cm$^2$/arcsec$^2$, equivalent to "
            f"{sb_5_spaxel:.1e} erg/s/cm$^2$/spaxel. "
        )
        if survey == "mauve-muse":
            caption_text += (
                f"The corresponding luminosity surface density is "
                f"{convert_surface_brightness(sb_5, 16.5):.1e} erg/s/kpc$^2$. "
            )

        # Calculate medians
        sb_median = np.nanmedian(sb)
        sb_median_spaxel = sb_median * 0.2**2
        if survey == "mauve-muse":
            sb_median_kpc = convert_surface_brightness(sb_median, 16.5)

        caption_text += (
            f"The median surface brightness is {sb_median:.2e} erg/s/cm^2/arcsec^2, "
            f"equivalent to {sb_median_spaxel:.2e} erg/s/cm^2/spaxel. "
        )
        if survey == "mauve-muse":
            caption_text += (
                f"The corresponding median luminosity surface density is "
                f"{sb_median_kpc:.2e} erg/s/kpc^2."
            )

        print(caption_text)

    ax.set_xlabel(r"surface brightness (erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$)")
    ax.set_ylabel("spaxel  fraction ($>$ SB)")

    ax.set_xlim(8e-20, 5e-14)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize="xx-small")

    # Add a secondary x-axis on top
    def convert_to_arcsec2(x):
        return x / convert_surface_brightness(1, 16.5)

    def convert_to_kpc2(x):
        return x * convert_surface_brightness(1, 16.5)

    secax = ax.secondary_xaxis("top", functions=(convert_to_kpc2, convert_to_arcsec2))
    secax.set_xlabel(r"luminosity surface density (erg s$^{-1}$ kpc$^{-2}$)")

    fig.tight_layout()

    if save_fig:
        if galaxy is None:
            fname = (
                f"/Users/thbrown/mauve/analysis/figs/sensitivity/{survey}_sb_ecdf.pdf"
            )
        else:
            fname = f"/Users/thbrown/mauve/analysis/figs/sensitivity/{survey}_{galaxy}_sb_ecdf.pdf"

        fig.savefig(
            fname,
            dpi=300,
            bbox_inches="tight",
        )

    plt.close()


def get_wavelengths_air():
    """
    Returns a dictionary of wavelengths in air for the strong emission lines in the
    MUSE spectral range, in Angstroms. The keys are the same as the flux data
    dictionary returned by read_fits_data (e.g. "hb_flux", "oiii4958_flux", etc.).
    """
    wavelengths_air = {
        "hb_flux": 4861.35,
        "oiii4958_flux": 4958.91,
        "oiii5006_flux": 5006.84,
        # "nii5754_flux": 5754.64,
        # "oi6300_flux": 6300.30,
        # "oi6363_flux": 6363.78,
        "nii6548_flux": 6548.05,
        "ha_flux": 6564.7,
        "nii6583_flux": 6583.45,
        "sii6716_flux": 6716.44,
        "sii6730_flux": 6730.82,
    }

    return wavelengths_air


def process_galaxy_data(
    galaxy,
    output_file,
    survey="mauve-muse",
    fits_file=None,
    write_mode="w",
    apply_extinction_correction=True,
    flux_over_err=3,
    flux_threshold=10,
):
    """
    Process the emission line data for a specific galaxy and save to an HDF5 file.

    Parameters:
    galaxy (str): The name of the galaxy.
    output_file (str): Path to the HDF5 file.
    write_mode (str): Write mode for the HDF5 file.
    fits_file (str): Path to the FITS file.
    apply_extinction_correction (bool): Whether to apply the extinction correction.
    flux_over_err (float): Minimum flux/error ratio (SNR) for masking. Default is 3.
    flux_threshold (float): Minimum surface brightness threshold in units of
        10^-20 erg/s/cm²/arcsec². Default is 10 (i.e., 10^-19 erg/s/cm²/arcsec²).
        Flux is converted to surface brightness by dividing by bin area.
    """

    if survey == "mauve-muse" and fits_file is None:
        fits_file = (
            f"/Users/thbrown/mauve/products/v0.6/{galaxy}/{galaxy}_gas_BIN_maps.fits"
        )
    elif survey == "phangs-muse" and fits_file is None:
        fits_file = f"/Users/thbrown/mauve/multiwavelength/phangs-muse/maps/{galaxy}_MAPS_native.fits"

    flux_data = read_fits_data(fits_file)

    # Mask invalid data
    for key in flux_data:
        flux_data[key] = np.ma.masked_invalid(flux_data[key])

    # Apply SNR cuts:
    # Create a single mask for all lines: SNR < 3 OR flux < 10

    # First, combine doublet fluxes and calculate errors in quadrature
    # These combined fluxes will be used for masking criteria
    flux_data["oiii_flux"] = flux_data["oiii4958_flux"] + flux_data["oiii5006_flux"]
    flux_data["oiii_flux_err"] = np.sqrt(
        flux_data["oiii4958_flux_err"] ** 2 + flux_data["oiii5006_flux_err"] ** 2
    )

    flux_data["nii_flux"] = flux_data["nii6548_flux"] + flux_data["nii6583_flux"]
    flux_data["nii_flux_err"] = np.sqrt(
        flux_data["nii6548_flux_err"] ** 2 + flux_data["nii6583_flux_err"] ** 2
    )

    flux_data["sii_flux"] = flux_data["sii6716_flux"] + flux_data["sii6730_flux"]
    flux_data["sii_flux_err"] = np.sqrt(
        flux_data["sii6716_flux_err"] ** 2 + flux_data["sii6730_flux_err"] ** 2
    )

    # Create a single mask for all lines: foe < 3 OR surface brightness < threshold
    # IMPORTANT: Masking thresholds are evaluated on COMBINED doublet fluxes (oiii_flux, nii_flux, sii_flux)
    # Individual doublet components will inherit this mask, so they may have flux values BELOW the threshold
    # (e.g., oiii4958_flux might be < 10E-20 even though oiii_flux >= 10E-20)
    # This mask will be applied to all emission lines including individual doublet components
    ha_foe = flux_data["ha_flux"] / flux_data["ha_flux_err"]
    hb_foe = flux_data["hb_flux"] / flux_data["hb_flux_err"]
    oiii_foe = flux_data["oiii_flux"] / flux_data["oiii_flux_err"]
    nii_foe = flux_data["nii_flux"] / flux_data["nii_flux_err"]
    sii_foe = flux_data["sii_flux"] / flux_data["sii_flux_err"]

    # Calculate bin area for surface brightness threshold
    # Voronoi binning assigns total bin flux to each spaxel, so we divide by bin area
    pixel_scale = 0.2  # arcsec per pixel
    pixel_area = pixel_scale**2  # arcsec²
    bin_id = flux_data["bin_id"]
    unique_bins, inverse_indices, bin_counts = np.unique(
        bin_id, return_inverse=True, return_counts=True
    )
    npix_per_bin = bin_counts[inverse_indices].reshape(bin_id.shape)
    bin_area = npix_per_bin * pixel_area  # total bin area in arcsec²

    # Convert fluxes to surface brightness (flux / bin_area)
    # flux_threshold is now a surface brightness threshold in units of 10^-20 erg/s/cm²/arcsec²
    ha_sb = flux_data["ha_flux"] / bin_area
    hb_sb = flux_data["hb_flux"] / bin_area
    oiii_sb = flux_data["oiii_flux"] / bin_area
    nii_sb = flux_data["nii_flux"] / bin_area
    sii_sb = flux_data["sii_flux"] / bin_area

    # Create mask: any line fails flux/error ratio OR surface brightness threshold criteria
    # Use .data to get underlying arrays for comparisons, and combine with existing masks
    # Also include pixels where any flux is already masked (invalid) or where flux/error calculation failed
    existing_mask = (
        flux_data["ha_flux"].mask
        | flux_data["hb_flux"].mask
        | flux_data["oiii_flux"].mask
        | flux_data["nii_flux"].mask
        | flux_data["sii_flux"].mask
    )

    # Include masked values from flux/error calculations (e.g., division by zero)
    foe_mask = ha_foe.mask | hb_foe.mask | oiii_foe.mask | nii_foe.mask | sii_foe.mask

    # Create mask using underlying data arrays to avoid issues with masked boolean comparisons
    # flux_threshold is in units of 10^-20 erg/s/cm²/arcsec² (surface brightness)
    mask = (
        existing_mask
        | foe_mask
        | (
            (np.ma.filled(ha_foe, fill_value=0) < flux_over_err)
            | (np.ma.filled(ha_sb, fill_value=0) < flux_threshold)
        )
        | (
            (np.ma.filled(hb_foe, fill_value=0) < flux_over_err)
            | (np.ma.filled(hb_sb, fill_value=0) < flux_threshold)
        )
        | (
            (np.ma.filled(oiii_foe, fill_value=0) < flux_over_err)
            | (np.ma.filled(oiii_sb, fill_value=0) < flux_threshold)
        )
        | (
            (np.ma.filled(nii_foe, fill_value=0) < flux_over_err)
            | (np.ma.filled(nii_sb, fill_value=0) < flux_threshold)
        )
        | (
            (np.ma.filled(sii_foe, fill_value=0) < flux_over_err)
            | (np.ma.filled(sii_sb, fill_value=0) < flux_threshold)
        )
    )

    # Apply the mask to all flux arrays
    flux_data["ha_flux"] = np.ma.masked_where(mask, flux_data["ha_flux"])
    flux_data["hb_flux"] = np.ma.masked_where(mask, flux_data["hb_flux"])
    # oiii, nii, sii fluxes will be defined after dust correction

    # Also mask individual doublet components using the same criteria
    flux_data["oiii4958_flux"] = np.ma.masked_where(mask, flux_data["oiii4958_flux"])
    flux_data["oiii5006_flux"] = np.ma.masked_where(mask, flux_data["oiii5006_flux"])
    flux_data["nii6548_flux"] = np.ma.masked_where(mask, flux_data["nii6548_flux"])
    flux_data["nii6583_flux"] = np.ma.masked_where(mask, flux_data["nii6583_flux"])
    flux_data["sii6716_flux"] = np.ma.masked_where(mask, flux_data["sii6716_flux"])
    flux_data["sii6730_flux"] = np.ma.masked_where(mask, flux_data["sii6730_flux"])

    # only use high snr kinematics
    flux_data["ha_vel"] = np.ma.masked_where(
        flux_data["ha_flux"].mask, flux_data["ha_vel"]
    )
    flux_data["ha_sigma"] = np.ma.masked_where(
        flux_data["ha_flux"].mask, flux_data["ha_sigma"]
    )

    flux_data["nii6583_vel"] = np.ma.masked_where(
        flux_data["nii6583_flux"].mask, flux_data["nii6583_vel"]
    )

    flux_data["nii6583_sigma"] = np.ma.masked_where(
        flux_data["nii6583_flux"].mask, flux_data["nii6583_sigma"]
    )

    flux_data["sii6716_vel"] = np.ma.masked_where(
        flux_data["sii6716_flux"].mask, flux_data["sii6716_vel"]
    )

    flux_data["sii6716_sigma"] = np.ma.masked_where(
        flux_data["sii6716_flux"].mask, flux_data["sii6716_sigma"]
    )

    # calculate the intrinsic H-alpha sigma from the observed sigma and the instrumental sigma
    # ha_sigma_int**2 = ha_sigm_obs**2 - ha_sigma_corr**2
    # 4.86872e1 correction at ha lambda
    # Bacon et al. 2017 Eq. 8 LSF FWHM @ Halpha ~ 2.6 A
    # Δv_FWHM = (Δλ / λ₀) × c; σ = Δv_FWHM / 2.355 (Hα with λ₀ ≈ 6563 Å), σ = FWHM / 2.355
    # For Δλ = 2.5 Å, σ ~ 49 km/s; subtract instrumental width in quadrature before conversion

    flux_data["ha_sigma_int"] = np.sqrt(flux_data["ha_sigma"] ** 2 - 4.86872e1**2)

    flux_data["balmer_dec_observed"] = flux_data["ha_flux"] / flux_data["hb_flux"]

    if apply_extinction_correction:
        flux_data = correct_extinction(flux_data)

        # redefine the combined doublet fluxes with dust corrected fluxes
        flux_data["oiii_flux"] = flux_data["oiii4958_flux"] + flux_data["oiii5006_flux"]
        flux_data["oiii_flux_err"] = np.sqrt(
            flux_data["oiii4958_flux_err"] ** 2 + flux_data["oiii5006_flux_err"] ** 2
        )

        flux_data["nii_flux"] = flux_data["nii6548_flux"] + flux_data["nii6583_flux"]
        flux_data["nii_flux_err"] = np.sqrt(
            flux_data["nii6548_flux_err"] ** 2 + flux_data["nii6583_flux_err"] ** 2
        )

        flux_data["sii_flux"] = flux_data["sii6716_flux"] + flux_data["sii6730_flux"]
        flux_data["sii_flux_err"] = np.sqrt(
            flux_data["sii6716_flux_err"] ** 2 + flux_data["sii6730_flux_err"] ** 2
        )

    # Calculate flux ratios
    flux_data = calculate_flux_ratios(flux_data)

    # BPT classification
    nii_ha_class, sii_ha_class = bpt_classify(flux_data)

    # Orthogonal distance to Kewley 01 photoionization boundaries for each BPT diagram
    orthogonal_dist_nii_sf, orthogonal_dist_sii = photoionization_boundary_distance(
        flux_data, nii_function=kewley_sf_nii, sii_function=kewley_sf_sii
    )

    orthogonal_dist_nii_comp, _ = photoionization_boundary_distance(
        flux_data, nii_function=kewley_comp_nii, sii_function=None
    )

    # Orthogonal distance to Ji and Yan (2020) photoionization boundary
    orthogonal_dist_J20 = calculate_J20_orthogonal_distance(flux_data)

    # Calculate photoionization flags
    photoionized_nii_sf_Ke01 = orthogonal_dist_nii_sf < 0
    photoionized_nii_comp_Ke01 = orthogonal_dist_nii_comp < 0
    photoionized_sii_Ke01 = orthogonal_dist_sii < 0
    photoionized_J20 = orthogonal_dist_J20 < 0

    # Calculate J20 parameters
    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])
    p1_J20 = J20_p1(log_nii_ha, log_sii_ha, log_oiii_hb)
    p2_J20 = J20_p2(log_nii_ha, log_sii_ha, log_oiii_hb)

    # pixel coordinates
    x_coords, y_coords = np.meshgrid(
        np.arange(flux_data["ha_flux"].shape[1]),
        np.arange(flux_data["ha_flux"].shape[0]),
    )

    # flatten the flux data
    flattened_flux_data = {key: flux_data[key].flatten() for key in flux_data}
    # fmt: off

    # flatten the arrays that are not in flux_data dict
    flattened_non_flux_data = {
        "x_coord": x_coords.flatten(),  # X coordinates
        "y_coord": y_coords.flatten(),  # Y coordinates
        "balmer_dec_observed": flux_data["balmer_dec_observed"].flatten(),  # Observed Balmer decrement
        "ha_foe": flux_data["ha_flux"].flatten() / flux_data["ha_flux_err"].flatten(),  # flux/error ratio for H-alpha
        "nii_ha_class": nii_ha_class.flatten(),  # BPT classification for [NII]/H-alpha, 1=SF, 2=Comp, 3=AGN
        "sii_ha_class": sii_ha_class.flatten(),  # BPT classification for [SII]/H-alpha, 1=SF, 2=Liner, 3=Seyfert
        # "oi_ha_class": oi_ha_class.flatten(),  # BPT classification for [OI]/H-alpha, 1=SF, 2=Liner, 3=Seyfert
        "orthogonal_dist_nii_sf": orthogonal_dist_nii_sf.flatten() if orthogonal_dist_nii_sf is not None else np.full(flux_data["ha_flux"].size, np.nan),  # Orthogonal distance to photoionization boundary for [NII]/H-alpha
        "orthogonal_dist_nii_comp": orthogonal_dist_nii_comp.flatten() if orthogonal_dist_nii_comp is not None else np.full(flux_data["ha_flux"].size, np.nan),  # Orthogonal distance to photoionization boundary for [NII]/H-alpha
        "orthogonal_dist_sii": orthogonal_dist_sii.flatten() if orthogonal_dist_sii is not None else np.full(flux_data["ha_flux"].size, np.nan),  # Orthogonal distance to photoionization boundary for [SII]/H-alpha
        "orthogonal_dist_J20": orthogonal_dist_J20.flatten() if orthogonal_dist_J20 is not None else np.full(flux_data["ha_flux"].size, np.nan),  # Orthogonal distance to Ji and Yan (2020) boundary
        "photoionized_nii_sf_Ke01": photoionized_nii_sf_Ke01.flatten(),  # Boolean flag for Ke01 NII photoionization
        "photoionized_nii_comp_Ke01": photoionized_nii_comp_Ke01.flatten(),  # Boolean flag for Ke01 NII photoionization
        "photoionized_sii_Ke01": photoionized_sii_Ke01.flatten(),  # Boolean flag for Ke01 SII photoionization
        "photoionized_J20": photoionized_J20.flatten(),  # Boolean flag for L20 photoionization
        "p1_J20": p1_J20.flatten(),  # J20 p1 parameter
        "p2_J20": p2_J20.flatten(),  # J20 p2 parameter
    }
    # fmt: on

    # merge the dictionaries
    flattened_data = {**flattened_flux_data, **flattened_non_flux_data}

    # Create a DataFrame from the flattened data
    df = pd.DataFrame(flattened_data)

    # plot surface brightness distribution
    labels = [
        r"H$\beta$",
        r"[OIII]4959",
        r"[OIII]5007",
        r"[NII]6548",
        r"H$\alpha$",
        r"[NII]6583",
        r"[SII]6716",
        r"[SII]6731",
    ]

    # plot_surface_brightness(
    #     df, wavelengths_air, labels=labels, survey=survey, galaxy=galaxy, save_fig=False
    # )

    # Save the DataFrame to an HDF5 file with format='table'
    df.to_hdf(
        output_file,
        key=galaxy,
        mode=write_mode,
        complevel=9,
        complib="blosc",
        format="table",
    )
    print("Data saved to", output_file)


def get_galaxy_list(survey):

    # Galaxies in MAUVE pre-release v0.6
    mauve_galaxies = [
        "IC3392",
        "NGC4064",
        "NGC4192",
        "NGC4293",
        "NGC4298",
        "NGC4330",
        "NGC4383",
        "NGC4396",
        "NGC4419",
        "NGC4457",
        "NGC4501",
        "NGC4522",
        "NGC4694",
        "NGC4698",
    ]

    phangs_galaxies = [
        "IC5332",
        "NGC0628",
        "NGC1087",
        "NGC1300",
        # "NGC1365",  # AGN
        "NGC1385",
        "NGC1433",
        # "NGC1512",  # AGN
        # "NGC1566",  # AGN
        # "NGC1672",  # AGN
        "NGC2835",
        "NGC3351",
        "NGC3627",
        # "NGC4254", # in Virgo
        "NGC4303",
        # "NGC4321",  # in Virgo
        "NGC5068",
        # "NGC4535", # in Virgo
        "NGC7496",
    ]

    if survey == "mauve-muse":
        return mauve_galaxies
    elif survey == "phangs-muse":
        return phangs_galaxies


def main(galaxies, output_file, survey="mauve-muse"):
    """
    Process all galaxies in the list and save the data to an HDF5 file.

    Parameters
    ----------
    galaxies : list
        A list of galaxy names to process.
    output_file : str
        The name of the HDF5 file to write the data to.
    """

    flux_over_err = 3  # mask values below this flux/error ratio
    flux_threshold = (
        5  # mask values below this flux value in units of 1e-20 erg/s/cm^2/arcsec^2
    )

    for i, galaxy in enumerate(galaxies):

        print("Processing emission line data for", galaxy)

        # append dataframe to file if not the first galaxy
        write_mode = "a" if i > 0 else "w"
        process_galaxy_data(
            galaxy,
            output_file,
            survey=survey,
            write_mode=write_mode,
            flux_over_err=flux_over_err,
            flux_threshold=flux_threshold,
        )


if __name__ == "__main__":

    # samples
    mauve_galaxies = get_galaxy_list("mauve-muse")
    phangs_galaxies = get_galaxy_list("phangs-muse")

    # Path to the HDF5 file
    mauve_output_file = (
        "/Users/thbrown/mauve/analysis/samples/mauve-muse_emline_data.v2.h5"
    )
    phangs_output_file = (
        "/Users/thbrown/mauve/analysis/samples/phangs-muse_emline_data.v2.h5"
    )

    main(mauve_galaxies, mauve_output_file, survey="mauve-muse")
    main(phangs_galaxies, phangs_output_file, survey="phangs-muse")
