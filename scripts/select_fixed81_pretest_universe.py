"""Select a one-time liquid stock pool using only dates before first forecast."""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path

import polars as pl


def main() -> None:
    root = Path("artifacts/research_v3_author")
    out = root / "reports_current/pretest_universe_2022"
    out.mkdir(parents=True, exist_ok=True)
    first_test = date.fromisoformat("2022-03-17")
    calendar = (pl.read_parquet(root / "reference/trading_calendar.parquet")
                .filter(pl.col("is_observed_market_day") & (pl.col("trade_date") < first_test))
                .sort("trade_date"))["trade_date"].to_list()
    if len(calendar) != 1020 or str(calendar[0]) != "2018-01-02" or str(calendar[-1]) != "2022-03-16":
        raise ValueError("historical selection calendar differs from first frozen training/test boundary")
    paths = sorted(p for p in (root / "intervals").glob("year=*/trade_date=*/intervals.parquet")
                   if date.fromisoformat(p.parent.name.removeprefix("trade_date=")) < first_test)
    if len(paths) != len(calendar):
        raise ValueError("historical interval files do not match observed calendar")
    daily = (pl.scan_parquet(paths, hive_partitioning=False)
             .filter(pl.col("horizon_minutes") == 10)
             .group_by("ts_code", "trade_date")
             .agg(pl.col("amount_cny").sum().alias("daily_amount_cny"))
             .collect(engine="streaming"))
    ranking = (daily.group_by("ts_code").agg(
        pl.col("daily_amount_cny").sum().alias("total_pretest_amount_cny"),
        pl.len().alias("observed_days"),
        pl.col("trade_date").min().alias("first_observed_date"),
        pl.col("trade_date").max().alias("last_observed_date"))
        .with_columns((pl.col("total_pretest_amount_cny") / len(calendar)).alias("mean_amount_per_market_day_cny"))
        .sort("mean_amount_per_market_day_cny", "ts_code", descending=[True, False])
        .head(100).with_row_index("pretest_rank", offset=1))
    day_index = {day: i for i, day in enumerate(calendar)}
    dates = (daily.filter(pl.col("ts_code").is_in(ranking["ts_code"].to_list()))
             .group_by("ts_code").agg(pl.col("trade_date").sort().alias("observed_dates")))
    present = {code: set(days) for code, days in dates.iter_rows()}
    audit = []
    for row in ranking.to_dicts():
        code = row["ts_code"]
        days = present[code]
        missing_positions = [day_index[d] for d in calendar if d not in days]
        max_gap = 0
        run = 0
        for day in calendar:
            if day in days:
                max_gap = max(max_gap, run)
                run = 0
            else:
                run += 1
        max_gap = max(max_gap, run)
        first_present = calendar[0] in days
        last_present = calendar[-1] in days
        accepted = first_present and last_present and max_gap <= 20
        audit.append({**row, "missing_days": len(missing_positions), "max_consecutive_missing_days": max_gap,
                      "present_on_first_day": first_present, "present_on_last_pretest_day": last_present,
                      "selection_status": "accepted" if accepted else
                      "excluded_endpoint_coverage" if not (first_present and last_present) else
                      "excluded_long_pretest_gap"})
    candidates = pl.DataFrame(audit)
    accepted = candidates.filter(pl.col("selection_status") == "accepted").sort("pretest_rank")
    if accepted.height == 0:
        raise ValueError("historical selection produced no usable stocks")
    instruments = pl.read_parquet(root / "reference/instruments.parquet")
    fixed = pl.read_parquet(root / "reference/fixed_universe/members.parquet")
    candidates = (candidates.join(instruments.select("ts_code", "name", "industry", "market"),
                                  on="ts_code", how="left", validate="1:1")
                  .with_columns(pl.col("ts_code").is_in(fixed["ts_code"].to_list()).alias("in_original_fixed81")))
    candidates.sort("pretest_rank").write_csv(out / "top100_candidate_audit.csv")
    selected = candidates.filter(pl.col("selection_status") == "accepted").sort("pretest_rank")
    selected.write_csv(out / "selected_members.csv")
    selection_codes = set(selected["ts_code"].to_list())
    original_codes = set(fixed["ts_code"].to_list())
    composition = selected.group_by("market", "industry").agg(pl.len().alias("n_stocks"))
    composition.sort("market", "industry").write_csv(out / "selected_composition.csv")
    info = {"first_test": str(first_test), "pretest_days": len(calendar),
            "universe_ranked": ranking.height, "accepted": selected.height,
            "excluded": 100 - selected.height,
            "overlap_original_fixed81": len(selection_codes & original_codes),
            "pretest_only": len(selection_codes - original_codes),
            "original_only": len(original_codes - selection_codes),
            "interval_files": len(paths),
            "input_file_stat_fingerprint": hashlib.sha256("\n".join(
                f"{x}:{x.stat().st_size}:{x.stat().st_mtime_ns}" for x in paths).encode()).hexdigest()}
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    report = ["# 首次预测前一次性选池审计", "",
              f"使用{calendar[0]}至{calendar[-1]}共{len(calendar):,}个已观察市场交易日的信息，在2022-03-17首次预测前选池。",
              f"历史成交额前100名候选，经历史端点与最长20交易日缺失筛选，剩{selected.height}股。",
              f"与原全期固定81股重合{info['overlap_original_fixed81']}股；新池独有{info['pretest_only']}股；原池独有{info['original_only']}股。",
              "静态行业与板块只用于名单描述，没有进入历史选股规则。",
              "", "本步骤揭示未来信息选池会显著改变研究对象的可能性。预测效果是否改变，需对新池重新生产观测与模型；不能把原模型在交集股票上的评分当成独立选池实验。",
              "", "候选与排除原因：`top100_candidate_audit.csv`；选中名单：`selected_members.csv`；构成：`selected_composition.csv`；数据指纹：`summary.json`。"]
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
