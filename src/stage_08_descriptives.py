"""Stage 08: descriptive tables for Chapter IV (counts and recorded injury-or-fatal shares).

Purely descriptive; nothing here feeds back into model fitting, selection, or cutoffs.
"""
import pandas as pd

from common import get_logger, load_config, load_prepared, out_dir


def main():
    cfg = load_config()
    log = get_logger(cfg, "08_descriptives")
    od = out_dir(cfg, "08_descriptives")
    df = load_prepared(cfg)
    for c in ["collision_type", "segment", "hour", "day_of_week", "month"]:
        t = df.groupby([c, "split"])["y"].agg(records="size", severe="sum").unstack("split")
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        for s in ["train", "test"]:
            t[f"severe_share_{s}"] = t[f"severe_{s}"] / t[f"records_{s}"]
        t.to_csv(od / f"by_{c}.csv")
    yr = df.groupby("year")["y"].agg(records="size", severe="sum")
    yr["severe_share"] = yr["severe"] / yr["records"]
    yr.to_csv(od / "by_year.csv")
    log.info("descriptive tables written")


if __name__ == "__main__":
    main()
