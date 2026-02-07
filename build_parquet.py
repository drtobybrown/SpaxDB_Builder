#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build Parquet files for ngist pipeline 2D map products (GAS, KIN, LS).

Uses parquet_config.yaml for products path and survey selection.
Maps share the same names and HDU formats across surveys (mauve-muse, phangs-muse).

Each spaxel has a unique ID: {galaxy}_{x:04d}_{y:04d} referencing
the input ORIGcube.fits pixel coordinates. Cube dimensions are read
from headers only (no data loaded).

Output layout:
  data/{survey}/GAS/{galaxy}.parquet
  data/{survey}/KIN/{galaxy}.parquet
  data/{survey}/LS/{galaxy}.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def load_config(config_path=None):
    """Load parquet_config.yaml."""
    path = Path(config_path or SCRIPT_DIR / "parquet_config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def get_spaxel_ids(products_dir, galaxy, run_id):
    """
    Get spaxel_id, x, y, bin_id for each spaxel from table + ORIGcube header.

    Reads cube header only (no data). spaxel_id = {galaxy}_{x:04d}_{y:04d}.
    """
    run_dir = products_dir / f"{galaxy}{run_id}"
    cube_path = run_dir / f"{galaxy}{run_id}_ORIGcube.fits"
    table_path = run_dir / f"{galaxy}{run_id}_table.fits"

    if not cube_path.exists():
        raise FileNotFoundError(f"Cube not found: {cube_path}")
    if not table_path.exists():
        raise FileNotFoundError(f"Table not found: {table_path}")

    hdr = fits.getheader(str(cube_path), ext=0)
    if hdr.get("NAXIS", 0) < 3:
        hdr = fits.getheader(str(cube_path), ext=1)
    nx = int(hdr["NAXIS1"])
    ny = int(hdr["NAXIS2"])

    with fits.open(table_path, memmap=True) as hdu:
        ids = np.asarray(hdu[1].data["ID"], dtype=np.int64)
        bin_ids = np.asarray(hdu[1].data["BIN_ID"], dtype=np.int32)

    x = ids % nx
    y = ids // nx
    spaxel_ids = np.array([f"{galaxy}_{xi:04d}_{yi:04d}" for xi, yi in zip(x, y)])

    return spaxel_ids, x, y, bin_ids, nx, ny


def build_GAS(galaxy, products_dir, output_dir, run_id):
    """Build GAS Parquet from gas_BIN_maps.fits + table + ORIGcube header."""
    run_dir = products_dir / f"{galaxy}{run_id}"
    maps_path = run_dir / f"{galaxy}{run_id}_gas_BIN_maps.fits"

    if not maps_path.exists():
        print(f"  GAS: skipping {galaxy} (no gas_BIN_maps.fits)")
        return

    spaxel_ids, x_coords, y_coords, bin_ids, nx, ny = get_spaxel_ids(
        products_dir, galaxy, run_id
    )

    from make_analysis_sample_old import (
        read_fits_data,
        calculate_flux_ratios,
        bpt_classify,
        photoionization_boundary_distance,
        calculate_J20_orthogonal_distance,
        calculate_photoionization_J20,
        correct_extinction,
        kewley_sf_nii,
        kewley_comp_nii,
        kewley_sf_sii,
        J20_p1,
        J20_p2,
    )

    flux_data = read_fits_data(str(maps_path))
    for key in flux_data:
        flux_data[key] = np.ma.masked_invalid(flux_data[key])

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

    pixel_scale = 0.2
    pixel_area = pixel_scale**2
    bin_id = flux_data["bin_id"]
    unique_bins, inverse_indices, bin_counts = np.unique(
        bin_id, return_inverse=True, return_counts=True
    )
    npix_per_bin = bin_counts[inverse_indices].reshape(bin_id.shape)
    bin_area = npix_per_bin * pixel_area

    ha_foe = flux_data["ha_flux"] / flux_data["ha_flux_err"]
    hb_foe = flux_data["hb_flux"] / flux_data["hb_flux_err"]
    oiii_foe = flux_data["oiii_flux"] / flux_data["oiii_flux_err"]
    nii_foe = flux_data["nii_flux"] / flux_data["nii_flux_err"]
    sii_foe = flux_data["sii_flux"] / flux_data["sii_flux_err"]
    ha_sb = flux_data["ha_flux"] / bin_area
    hb_sb = flux_data["hb_flux"] / bin_area
    oiii_sb = flux_data["oiii_flux"] / bin_area
    nii_sb = flux_data["nii_flux"] / bin_area
    sii_sb = flux_data["sii_flux"] / bin_area

    flux_over_err = 3
    flux_threshold = 5

    existing_mask = (
        flux_data["ha_flux"].mask
        | flux_data["hb_flux"].mask
        | flux_data["oiii_flux"].mask
        | flux_data["nii_flux"].mask
        | flux_data["sii_flux"].mask
    )
    foe_mask = ha_foe.mask | hb_foe.mask | oiii_foe.mask | nii_foe.mask | sii_foe.mask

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

    for key in [
        "ha_flux",
        "hb_flux",
        "oiii4958_flux",
        "oiii5006_flux",
        "nii6548_flux",
        "nii6583_flux",
        "sii6716_flux",
        "sii6730_flux",
    ]:
        flux_data[key] = np.ma.masked_where(mask, flux_data[key])

    for key in ["ha_vel", "ha_sigma", "nii6583_vel", "nii6583_sigma", "sii6716_vel", "sii6716_sigma"]:
        if key in flux_data:
            flux_data[key] = np.ma.masked_where(flux_data["ha_flux"].mask, flux_data[key])

    flux_data["ha_sigma_int"] = np.sqrt(flux_data["ha_sigma"] ** 2 - 4.86872e1**2)
    flux_data["balmer_dec_observed"] = flux_data["ha_flux"] / flux_data["hb_flux"]

    flux_data = correct_extinction(flux_data)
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

    flux_data = calculate_flux_ratios(flux_data)
    nii_ha_class, sii_ha_class = bpt_classify(flux_data)

    orth_dist_nii_sf, orth_dist_sii = photoionization_boundary_distance(
        flux_data, nii_function=kewley_sf_nii, sii_function=kewley_sf_sii
    )
    orth_dist_nii_comp, _ = photoionization_boundary_distance(
        flux_data, nii_function=kewley_comp_nii, sii_function=None
    )
    orth_dist_J20 = calculate_J20_orthogonal_distance(flux_data)
    photoionized_J20 = calculate_photoionization_J20(flux_data)

    photoionized_nii_sf_Ke01 = orth_dist_nii_sf < 0
    photoionized_nii_comp_Ke01 = orth_dist_nii_comp < 0
    photoionized_sii_Ke01 = orth_dist_sii < 0

    log_nii_ha = np.ma.log10(flux_data["nii_ha_ratio"])
    log_sii_ha = np.ma.log10(flux_data["sii_ha_ratio"])
    log_oiii_hb = np.ma.log10(flux_data["oiii_hb_ratio"])
    p1_J20 = J20_p1(log_nii_ha, log_sii_ha, log_oiii_hb)
    p2_J20 = J20_p2(log_nii_ha, log_sii_ha, log_oiii_hb)

    def _flatten_fill(arr):
        a = arr.flatten()
        a = a.filled(np.nan) if hasattr(a, "filled") else a
        if hasattr(a, "dtype") and a.dtype.byteorder not in ("=", "|"):
            a = np.asarray(a, dtype=a.dtype.newbyteorder("="))
        return a

    flattened = {k: _flatten_fill(v) for k, v in flux_data.items()}
    flattened["nii_ha_class"] = _flatten_fill(nii_ha_class)
    flattened["sii_ha_class"] = _flatten_fill(sii_ha_class)
    flattened["orthogonal_dist_nii_sf"] = _flatten_fill(orth_dist_nii_sf)
    flattened["orthogonal_dist_nii_comp"] = _flatten_fill(orth_dist_nii_comp)
    flattened["orthogonal_dist_sii"] = (
        _flatten_fill(orth_dist_sii)
        if orth_dist_sii is not None
        else np.full(flux_data["ha_flux"].size, np.nan)
    )
    flattened["orthogonal_dist_J20"] = _flatten_fill(orth_dist_J20)
    flattened["photoionized_nii_sf_Ke01"] = photoionized_nii_sf_Ke01.flatten()
    flattened["photoionized_nii_comp_Ke01"] = photoionized_nii_comp_Ke01.flatten()
    flattened["photoionized_sii_Ke01"] = photoionized_sii_Ke01.flatten()
    flattened["photoionized_J20"] = photoionized_J20.flatten()
    flattened["p1_J20"] = _flatten_fill(p1_J20)
    flattened["p2_J20"] = _flatten_fill(p2_J20)

    x_coords_2d, y_coords_2d = np.meshgrid(
        np.arange(flux_data["ha_flux"].shape[1]),
        np.arange(flux_data["ha_flux"].shape[0]),
    )
    flattened["x_coord"] = x_coords_2d.flatten()
    flattened["y_coord"] = y_coords_2d.flatten()
    flattened["ha_foe"] = (
        flux_data["ha_flux"].flatten() / flux_data["ha_flux_err"].flatten()
    )

    df = pd.DataFrame(flattened)
    df["spaxel_id"] = spaxel_ids
    df["galaxy"] = galaxy
    df["x"] = np.asarray(x_coords, dtype=np.int32)
    df["y"] = np.asarray(y_coords, dtype=np.int32)
    df["bin_id"] = np.asarray(bin_ids, dtype=np.int32)

    out_path = output_dir / "GAS" / f"{galaxy}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"  GAS: wrote {out_path}")


def build_KIN(galaxy, products_dir, output_dir, run_id):
    """Build KIN Parquet from KIN_maps.fits."""
    run_dir = products_dir / f"{galaxy}{run_id}"
    maps_path = run_dir / f"{galaxy}{run_id}_KIN_maps.fits"

    if not maps_path.exists():
        print(f"  KIN: skipping {galaxy} (no KIN_maps.fits)")
        return

    spaxel_ids, x_coords, y_coords, bin_ids, nx, ny = get_spaxel_ids(
        products_dir, galaxy, run_id
    )

    def _to_native(arr):
        a = np.asarray(arr)
        if hasattr(a, "dtype") and a.dtype.byteorder not in ("=", "|"):
            return np.asarray(a, dtype=a.dtype.newbyteorder("="))
        return a

    with fits.open(maps_path, memmap=True) as hdu:
        ext_names = [h.name for h in hdu[1:] if h.name and h.data is not None]
        data = {}
        for name in ext_names:
            arr = hdu[name].data
            if arr is not None and arr.ndim == 2:
                data[name.lower()] = _to_native(arr.flatten())

    if not data:
        print(f"  KIN: skipping {galaxy} (no valid extensions)")
        return

    df = pd.DataFrame(data)
    df["spaxel_id"] = spaxel_ids
    df["galaxy"] = galaxy
    df["x"] = np.asarray(x_coords, dtype=np.int32)
    df["y"] = np.asarray(y_coords, dtype=np.int32)
    df["bin_id"] = np.asarray(bin_ids, dtype=np.int32)

    if "v" in df.columns:
        df = df.rename(columns={"v": "v_stars"})
    if "sigma" in df.columns:
        df = df.rename(columns={"sigma": "sigma_stars"})

    out_path = output_dir / "KIN" / f"{galaxy}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"  KIN: wrote {out_path}")


def build_LS(galaxy, products_dir, output_dir, run_id, resolution="ADAPTED"):
    """Build LS Parquet from LS_ADAPTED_maps.fits or LS_ORIGINAL_maps.fits."""
    run_dir = products_dir / f"{galaxy}{run_id}"
    maps_path = run_dir / f"{galaxy}{run_id}_LS_{resolution}_maps.fits"

    if not maps_path.exists():
        print(f"  LS: skipping {galaxy} (no LS_{resolution}_maps.fits)")
        return

    spaxel_ids, x_coords, y_coords, bin_ids, nx, ny = get_spaxel_ids(
        products_dir, galaxy, run_id
    )

    def _to_native(arr):
        a = np.asarray(arr)
        if hasattr(a, "dtype") and a.dtype.byteorder not in ("=", "|"):
            return np.asarray(a, dtype=a.dtype.newbyteorder("="))
        return a

    with fits.open(maps_path, memmap=True) as hdu:
        ext_names = [h.name for h in hdu[1:] if h.name and h.data is not None]
        data = {}
        for name in ext_names:
            arr = hdu[name].data
            if arr is not None and arr.ndim == 2:
                data[name.lower()] = _to_native(arr.flatten())

    if not data:
        print(f"  LS: skipping {galaxy} (no valid extensions)")
        return

    df = pd.DataFrame(data)
    df["spaxel_id"] = spaxel_ids
    df["galaxy"] = galaxy
    df["x"] = np.asarray(x_coords, dtype=np.int32)
    df["y"] = np.asarray(y_coords, dtype=np.int32)
    df["bin_id"] = np.asarray(bin_ids, dtype=np.int32)

    out_path = output_dir / "LS" / f"{galaxy}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"  LS: wrote {out_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Build Parquet files from ngist pipeline products"
    )
    parser.add_argument(
        "--survey",
        type=str,
        required=True,
        choices=["mauve-muse", "phangs-muse"],
        help="Survey to build (from parquet_config.yaml)",
    )
    parser.add_argument(
        "--galaxy",
        type=str,
        default=None,
        help="Single galaxy to process (default: all for survey)",
    )
    parser.add_argument(
        "--module",
        type=str,
        choices=["GAS", "KIN", "LS"],
        default=None,
        help="Module to build (default: all)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to parquet_config.yaml (default: alongside script)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    survey_cfg = config["surveys"][args.survey]

    products_dir = Path(survey_cfg["products_dir"])
    run_id = survey_cfg["run_id_suffix"]
    galaxies = survey_cfg["galaxies"]

    data_dir = Path(config["data_dir"])
    if not data_dir.is_absolute():
        data_dir = SCRIPT_DIR / data_dir
    output_dir = data_dir / args.survey

    if args.galaxy:
        if args.galaxy not in galaxies:
            print(f"Warning: {args.galaxy} not in survey galaxy list, attempting anyway")
        galaxies = [args.galaxy]

    modules = [args.module] if args.module else ["GAS", "KIN", "LS"]

    print(f"Survey: {args.survey}")
    print(f"Products: {products_dir}")
    print(f"Output: {output_dir}")
    print(f"Galaxies: {len(galaxies)}")

    for galaxy in galaxies:
        print(f"Processing {galaxy}...")
        if "GAS" in modules:
            try:
                build_GAS(galaxy, products_dir, output_dir, run_id)
            except Exception as e:
                print(f"  GAS: failed - {e}")
        if "KIN" in modules:
            try:
                build_KIN(galaxy, products_dir, output_dir, run_id)
            except Exception as e:
                print(f"  KIN: failed - {e}")
        if "LS" in modules:
            try:
                build_LS(galaxy, products_dir, output_dir, run_id)
            except Exception as e:
                print(f"  LS: failed - {e}")


if __name__ == "__main__":
    main()
