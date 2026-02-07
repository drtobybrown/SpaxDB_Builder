# SpaxDB Builder

Build Parquet databases from ngist pipeline 2D map products (GAS, KIN, LS) for SQL-like querying with DuckDB.

Supports **mauve-muse** and **phangs-muse** surveys. Maps share the same names and HDU formats across surveys.

## Features

- **Spaxel IDs**: Each spaxel has `{galaxy}_{x:04d}_{y:04d}` referencing ORIGcube pixel coordinates
- **Module layout**: GAS, KIN, LS (2D maps only; no CONT cubes)
- **DuckDB queries**: Select spaxels by galaxy, flux, BPT class, etc.; join across modules

## Configuration

Edit `parquet_config.yaml`:

- `data_dir`: Output directory for Parquet files (relative `data` or absolute path)
- `surveys`: Products path, run ID suffix, and galaxy list per survey

## Layout

```
data/
  mauve-muse/
    GAS/     # gas_BIN_maps.fits
    KIN/     # KIN_maps.fits
    LS/      # LS_ADAPTED_maps.fits
  phangs-muse/
    GAS/
    KIN/
    LS/
```

Each `{galaxy}.parquet` has: `spaxel_id`, `galaxy`, `x`, `y`, `bin_id`, plus module-specific columns.

## Build

```bash
python build_parquet.py --survey mauve-muse
python build_parquet.py --survey mauve-muse --galaxy NGC4383
python build_parquet.py --survey phangs-muse --module GAS
```

## Query

```python
from query_mauve import query_mauve

df = query_mauve("""
    SELECT * FROM read_parquet('data/mauve-muse/GAS/*.parquet')
    WHERE galaxy = 'NGC4383' AND ha_flux > 1e-17
""")

# Join GAS + KIN
df = query_mauve("""
    SELECT g.spaxel_id, g.ha_flux, k.v_stars
    FROM read_parquet('data/mauve-muse/GAS/*.parquet') g
    JOIN read_parquet('data/mauve-muse/KIN/*.parquet') k
      ON g.spaxel_id = k.spaxel_id
    WHERE g.galaxy = 'NGC4383'
""")
```

## Dependencies

- duckdb, pyarrow, pandas, astropy, numpy, PyYAML
- extinction (for GAS extinction correction)
