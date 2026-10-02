"""One-window Rust-featured OLS for the frozen pretest-selected stock universe."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np
import polars as pl

from intraday_volatility.fixed81_contract import fitting_windows, validate_features


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scheme", choices=["universal", "augmented"], required=True)
    args = p.parse_args()
    started = time.perf_counter()
    root = Path("artifacts/research_v3_author")
    project = root / "reports_current/pretest_universe_2022"
    obs_root = project / "observations/horizon=30"
    output = project / "experiments/horizon=30/model=ols" / f"scheme={args.scheme}"
    if output.exists():
        raise FileExistsError(f"refuse to overwrite existing run {output}")
    obs_manifest = json.loads((obs_root / "manifest.json").read_text())
    members = pl.read_csv(project / "selected_members.csv").sort("ts_code")["ts_code"].to_list()
    if obs_manifest["stocks"] != len(members) or len(members) != 88:
        raise ValueError("historical pool observation/membership mismatch")
    calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day")).sort("trade_date"))["trade_date"].to_list()
    start, end, finish = next(fitting_windows(len(calendar), 1000, 250))
    first_train, first_test, next_test = calendar[start], calendar[end], calendar[finish]
    if str(first_test) != obs_manifest["first_test"] or obs_manifest["fit_days"] != end - start:
        raise ValueError("first-window identity changed")
    binary = Path("rust/target/release/intraday-vol-features-v3-rust")
    if not binary.is_file():
        raise FileNotFoundError(binary)
    market = obs_root / "market_observations.parquet"
    inputs = [project / "selected_members.csv", obs_root / "manifest.json", market, binary, Path(__file__)]
    inputs += [obs_root / f"stock={code}/observations.parquet" for code in members]
    hashes = {str(path): digest(path) for path in inputs}
    xtx = None
    xty = None
    cols = None
    audits = []

    def feature(code: str, destination: Path) -> pl.DataFrame:
        source = obs_root / f"stock={code}/observations.parquet"
        run = subprocess.run([str(binary), "--input", str(source), "--market-input", str(market),
                              "--output", str(destination), "--horizon", "30", "--model", "ols",
                              "--scheme", args.scheme, "--zero-policy", "origin-and-target"],
                             text=True, capture_output=True)
        if run.returncode:
            raise RuntimeError(f"feature production failed for {code}: {run.stderr or run.stdout}")
        frame = pl.read_parquet(destination)
        destination.unlink()
        feature_cols = sorted(x for x in frame.columns if x.startswith("f_"))
        if len(feature_cols) != 160 * (2 if args.scheme == "augmented" else 1):
            raise ValueError(f"unexpected feature width for {code}")
        validate_features(frame, code, calendar, 8, feature_cols)
        return frame

    with tempfile.TemporaryDirectory(prefix="pretest-pool-ols-") as tempdir:
        temporary = Path(tempdir)
        for code in members:
            frame = feature(code, temporary / f"{code}.parquet")
            train = frame.filter(pl.col("trade_date").is_between(first_train, calendar[end - 1]))
            if train.height != 1000 * 8:
                raise ValueError(f"incomplete training grid {code}")
            selected = train.filter(pl.col("sample_eligible"))
            if not selected.height:
                raise ValueError(f"no eligible training rows {code}")
            feature_cols = sorted(x for x in frame.columns if x.startswith("f_"))
            if cols is None:
                cols = feature_cols
            elif cols != feature_cols:
                raise ValueError(f"feature columns differ for {code}")
            x = selected.select(cols).to_numpy()
            z = np.column_stack((np.ones(len(x)), x))
            y = selected["target_log_rv"].to_numpy()
            xtx = z.T @ z if xtx is None else xtx + z.T @ z
            xty = z.T @ y if xty is None else xty + z.T @ y
            audits.append({"ts_code": code, "train_rows": selected.height,
                           "train_excluded": train.height - selected.height})
        assert xtx is not None and xty is not None and cols is not None
        beta = np.linalg.inv(xtx) @ xty
        if not np.isfinite(beta).all():
            raise ValueError("nonfinite pooled OLS coefficients")
        predictions = []
        for code in members:
            frame = feature(code, temporary / f"{code}.parquet")
            test = frame.filter(pl.col("trade_date").is_between(first_test, calendar[finish - 1]))
            if test.height != 250 * 8:
                raise ValueError(f"incomplete test grid {code}")
            selected = test.filter(pl.col("sample_eligible"))
            x = selected.select(cols).to_numpy()
            yhat = np.column_stack((np.ones(len(x)), x)) @ beta
            if not np.isfinite(yhat).all():
                raise ValueError(f"nonfinite predictions for {code}")
            predictions.append(selected.select("trade_date", "target_trade_date", "ts_code",
                                                "session", "time_block", "target_log_rv")
                               .with_columns(pl.lit(0).alias("window"), pl.Series("prediction_log_rv", yhat)))
            audits[members.index(code)]["test_rows"] = selected.height
            audits[members.index(code)]["test_excluded"] = test.height - selected.height
    result = pl.concat(predictions).sort("trade_date", "ts_code", "session", "time_block")
    keys = ["trade_date", "ts_code", "session", "time_block"]
    if result.unique(keys).height != result.height or result["ts_code"].n_unique() != 88:
        raise ValueError("pretest pool prediction inventory invalid")
    if any(digest(Path(path)) != value for path, value in hashes.items()):
        raise ValueError("inputs changed during training")
    output.mkdir(parents=True)
    result.write_parquet(output / "predictions.parquet", compression="zstd")
    (output / "models.json").write_text(json.dumps({"features": cols, "beta": beta.tolist()}) + "\n")
    (output / "stock_audit.json").write_text(json.dumps(audits, ensure_ascii=False, indent=2) + "\n")
    metadata = {"asset": "pretest_pool_ols_pilot", "scheme": args.scheme, "horizon": 30,
                "stocks": 88, "first_train": str(first_train), "first_test": str(first_test),
                "test_end_exclusive": str(next_test), "windows": 1, "rows": result.height,
                "zero_rv_policy": "origin-and-target", "seconds": time.perf_counter() - started,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "input_hashes": hashes}
    (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"scheme": args.scheme, "rows": result.height, "stocks": 88,
                      "seconds": round(metadata["seconds"], 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
