"""Stage 01: prepare the EDSA crash records under the documented rules (Sections 3.3 to 3.5).

Rules, in order:
  1. Keep the released values; read every column as text.
  2. Drop exact duplicate records (identical on all released fields) and repeated incident IDs
     (first occurrence kept); count them.
  3. Parse the crash date and time; exclude records without a valid date (needed for the split).
  4. Exclude records whose year is outside 2007-2016; count them.
  5. Map severity to the outcome (fatal or injury = 1, property damage = 0); exclude and count
     records with a missing or unrecognized severity.
  6. Build reporting-time inputs: hour, day of week, month, road segment, collision type.
     Missing values become "Unknown". The main cause field is NOT used as an input.
  7. Assign training (2007-2014) and test (2015-2016) records by year.
  8. Merge categories with fewer than the configured number of TRAINING records into "Other";
     categories that appear only in the test years are also mapped to "Other". Reference
     categories (dropped columns) are the most frequent training category of each input.
No records are created and no outcome values are imputed.
"""
import re

import numpy as np
import pandas as pd

from common import (INPUT_ORDER, get_logger, is_missing, load_config, norm_text, out_dir, raw_archive_path,
                    read_raw_tables, sha256_file, write_json)

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def pick_table(cfg, tables, log):
    if cfg.get("table"):
        return tables[cfg["table"]]
    if len(tables) == 1:
        return next(iter(tables.values()))
    cols = {tuple(df.columns) for df in tables.values()}
    if len(cols) == 1:
        log.info("concatenating %d tables with identical columns", len(tables))
        return pd.concat(tables.values(), ignore_index=True)
    raise ValueError("Archive has several tables with different columns; set `table` in the config.")


def parse_hour(t: pd.Series) -> pd.Series:
    """Hour 0-23 from common time spellings ('14:30', '2:30 PM', '1430', '14'); NaN if unparseable."""
    s = norm_text(t)
    out = pd.Series(np.nan, index=t.index)
    m = s.str.extract(r"^(\d{1,2})[:.](\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?$")
    h = pd.to_numeric(m[0], errors="coerce")
    ampm = m[2].fillna("").str.replace(".", "", regex=False)
    h = np.where((ampm == "pm") & (h < 12), h + 12, h)
    h = np.where((ampm == "am") & (h == 12), 0, h)
    out[m[0].notna()] = pd.Series(h, index=t.index)[m[0].notna()]
    m2 = s.str.extract(r"^(\d{3,4})$")[0]
    four = pd.to_numeric(m2.str.zfill(4).str[:2], errors="coerce")
    out = out.fillna(four)
    out[(out < 0) | (out > 23)] = np.nan
    return out


def main():
    cfg = load_config()
    log = get_logger(cfg, "01_prepare")
    od = out_dir(cfg, "01_prepare")
    cols = cfg["columns"]
    for k in ["date", "location", "collision_type", "severity"]:
        if not cols.get(k):
            raise SystemExit(f"config columns.{k} is not set; run stage_00 and fill in the column names.")

    raw = pick_table(cfg, read_raw_tables(cfg), log)
    steps = [{"step": "records in released file", "records": len(raw)}]
    log.info("released records: %d", len(raw))

    # 2. exact duplicates on all released fields
    dup = raw.duplicated(keep="first")
    df = raw.loc[~dup].copy()
    steps.append({"step": "exact duplicate records removed", "records": int(dup.sum())})
    if cols.get("record_id"):
        dup_id = df[cols["record_id"]].duplicated(keep="first")
        df = df.loc[~dup_id].copy()
        steps.append({"step": "repeated incident IDs removed (first kept)", "records": int(dup_id.sum())})

    # 3. date and time
    if cfg.get("date_format"):
        dt = pd.to_datetime(df[cols["date"]].str.strip(), format=cfg["date_format"], errors="coerce")
    else:
        log.warning("date_format not set: inferring formats. Confirm in stage_00 that dates are unambiguous.")
        dt = pd.to_datetime(df[cols["date"]].str.strip(), format="mixed", errors="coerce")
    bad_date = dt.isna()
    steps.append({"step": "records without a valid date excluded", "records": int(bad_date.sum())})
    df, dt = df.loc[~bad_date].copy(), dt[~bad_date]
    if cols.get("time"):
        hour = parse_hour(df[cols["time"]])
    else:
        # 00:00:00 and 00:00:01 are treated as "time not recorded": in the released file, 00:00:01 is the
        # only timestamp with non-zero seconds (56 records), which marks it as a placeholder.
        placeholder = (dt.dt.hour == 0) & (dt.dt.minute == 0) & (dt.dt.second <= 1)
        hour = dt.dt.hour.astype(float).where(~placeholder, np.nan)
        steps.append({"step": "records with placeholder time 00:00:00/00:00:01 (hour set to Unknown, kept)",
                      "records": int(placeholder.sum())})
        log.info("time taken from the date column; placeholder midnight times treated as unknown hour")
    df["year"] = dt.dt.year.astype(int)

    # 4. year range
    lo = min(cfg["split"]["train_years"][0], cfg["split"]["test_years"][0])
    hi = max(cfg["split"]["train_years"][1], cfg["split"]["test_years"][1])
    out_range = ~df["year"].between(lo, hi)
    steps.append({"step": f"records outside {lo}-{hi} excluded", "records": int(out_range.sum())})
    keep = ~out_range
    df, dt, hour = df.loc[keep].copy(), dt[keep], hour[keep]

    # 5. severity
    sev = norm_text(df[cols["severity"]])
    pos = [norm_text(pd.Series([v]))[0] for v in cfg["severity_values"]["positive"]]
    zer = [norm_text(pd.Series([v]))[0] for v in cfg["severity_values"]["zero"]]
    y = pd.Series(np.where(sev.isin(pos), 1, np.where(sev.isin(zer), 0, -1)), index=df.index)
    unrec = y == -1
    steps.append({"step": "records with missing or unrecognized severity excluded", "records": int(unrec.sum()),
                  "values": {str(k): int(v) for k, v in sev[unrec].value_counts().items()}})
    df, dt, hour, sev, y = df.loc[~unrec].copy(), dt[~unrec], hour[~unrec], sev[~unrec], y[~unrec]
    df["y"] = y.astype(int)
    df["severity_class"] = np.where(df["y"] == 0, "property damage", sev)

    # 6. reporting-time inputs
    unk = cfg["preparation"]["unknown_label"]
    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.map(lambda h: unk if pd.isna(h) else f"{int(h):02d}")
    out["day_of_week"] = dt.dt.dayofweek.map(lambda d: DAYS[d])
    out["month"] = dt.dt.month.map(lambda m: MONTHS[m - 1])
    # location text: first non-missing of the configured location columns
    loc_cols = cols["location"] if isinstance(cols["location"], list) else [cols["location"]]
    loc = pd.Series("", index=df.index)
    for lc in loc_cols:
        fill = (loc == "") & ~is_missing(df[lc])
        loc[fill] = norm_text(df.loc[fill, lc])
    # segment = the configured city name that appears LAST in the location text (addresses end with
    # the city, e.g. "EDSA Pasay Road Makati" -> Makati); no city found -> Unknown
    seg = pd.Series(unk, index=df.index)
    best_pos = pd.Series(-1, index=df.index)
    for rule in cfg["segments"]:
        pos = pd.Series(-1, index=df.index)
        for kw in rule["keywords"]:
            pos = np.maximum(pos, loc.str.rfind(kw.lower()))
        better = pos > best_pos
        seg[better] = rule["segment"]
        best_pos = np.maximum(best_pos, pos)
    out["segment"] = seg
    ct = df[cols["collision_type"]].astype(str).str.strip()
    out["collision_type"] = np.where(is_missing(ct), unk, ct.str.title())
    out["year"] = df["year"].values
    out["y"] = df["y"].values
    out["severity_class"] = df["severity_class"].values
    ty, sy = cfg["split"]["train_years"], cfg["split"]["test_years"]
    out["split"] = np.where(out["year"].between(*ty), "train", np.where(out["year"].between(*sy), "test", "none"))
    assert (out["split"] != "none").all()
    if cols.get("main_cause"):
        log.info("main cause column '%s' is excluded from inputs (assessed after the crash)", cols["main_cause"])

    # 8. rare-category merging using TRAINING counts only
    other = cfg["preparation"]["other_label"]
    min_n = cfg["preparation"]["rare_category_min_train_count"]
    categories, reference, merged = {}, {}, {}
    tr = out["split"] == "train"
    for c in INPUT_ORDER:
        counts = out.loc[tr, c].value_counts()
        keep_cats = set(counts[counts >= min_n].index) | ({unk} & set(counts.index))
        if c in ("hour", "day_of_week", "month"):
            keep_cats = set(counts.index)  # natural categories are never merged
        before = out[c].copy()
        out[c] = np.where(out[c].isin(keep_cats), out[c], other)
        merged[c] = {str(k): int(v) for k, v in before[before != out[c]].value_counts().items()}
        cats = sorted(out.loc[tr, c].unique().tolist())
        if (~out.loc[~tr, c].isin(cats)).any():  # test-only categories -> Other
            out.loc[~tr & ~out[c].isin(cats), c] = other
            if other not in cats:
                cats.append(other)
                cats.sort()
        categories[c] = cats
        reference[c] = out.loc[tr, c].value_counts().index[0]

    # outputs
    out.to_csv(od / "prepared.csv", index=False)
    write_json({"categories": categories, "reference": reference, "merged_into_other": merged,
                "unknown_label": unk, "other_label": other}, od / "categories.json")
    steps.append({"step": "records retained", "records": len(out)})
    write_json({"archive_sha256": sha256_file(raw_archive_path(cfg)), "steps": steps}, od / "preparation_steps.json")
    by_year = pd.crosstab(out["year"], out["severity_class"], margins=True, margins_name="Total")
    by_year.to_csv(od / "counts_by_year_severity.csv")
    by_split = pd.crosstab(out["split"], out["y"], margins=True, margins_name="Total")
    by_split.columns = [str(c) for c in by_split.columns]
    by_split.to_csv(od / "counts_by_split.csv")
    for c in INPUT_ORDER:
        pd.crosstab(out[c], out["split"]).to_csv(od / f"category_counts_{c}.csv")
    for s in steps:
        log.info("%s: %s", s["step"], s["records"])
    log.info("train: %d records (%d positive); test: %d records (%d positive)",
             tr.sum(), out.loc[tr, "y"].sum(), (~tr).sum(), out.loc[~tr, "y"].sum())


if __name__ == "__main__":
    main()
