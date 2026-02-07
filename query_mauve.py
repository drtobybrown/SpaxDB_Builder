#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Query Parquet files with DuckDB and return pandas DataFrames.

Uses parquet_config.yaml for data path. Supports mauve-muse and phangs-muse.

Usage:
    from query_mauve import query_mauve

    df = query_mauve(
        "SELECT * FROM read_parquet('data/mauve-muse/GAS/*.parquet') "
        "WHERE galaxy = 'NGC4383' AND ha_flux > 1e-17"
    )

    # With survey - paths use data/{survey}/
    df = query_mauve("SELECT * FROM read_parquet('data/phangs-muse/GAS/*.parquet')",
                     survey="phangs-muse")
"""

from pathlib import Path

import duckdb
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent


def _get_data_dir():
    """Base data dir from config (resolved relative to script dir)."""
    config_path = SCRIPT_DIR / "parquet_config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    data_dir = Path(cfg["data_dir"])
    if not data_dir.is_absolute():
        data_dir = SCRIPT_DIR / data_dir
    return data_dir


def query_mauve(sql: str, survey: str = "mauve-muse", data_dir: str = None) -> "pd.DataFrame":
    """
    Execute SQL query on Parquet files and return pandas DataFrame.

    Parameters
    ----------
    sql : str
        DuckDB SQL query. Use paths like 'data/mauve-muse/GAS/*.parquet' or
        'data/phangs-muse/KIN/*.parquet'.
    survey : str, optional
        Survey for path resolution. Default: mauve-muse
    data_dir : str, optional
        Override base data directory from config.

    Returns
    -------
    pd.DataFrame
    """
    import pandas as pd

    base = Path(data_dir) if data_dir else _get_data_dir()
    # Resolve data/ in SQL to absolute base path (data/mauve-muse/ -> {base}/mauve-muse/)
    sql_resolved = sql.replace("data/", str(base) + "/")

    con = duckdb.connect()
    return con.execute(sql_resolved).df()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: query_mauve.py <sql> [survey]")
        print("Example: query_mauve.py \"SELECT galaxy, COUNT(*) FROM read_parquet('data/mauve-muse/GAS/*.parquet') GROUP BY galaxy\"")
        sys.exit(1)

    sql = sys.argv[1]
    survey = sys.argv[2] if len(sys.argv) > 2 else "mauve-muse"
    df = query_mauve(sql, survey=survey)
    print(df)
