"""Stage 00: inspect the released archive before any rule is written.

Records the archive hash, the files and columns it contains, and the most frequent values of each
column, so that config/settings.yaml (columns, severity values, segment keywords) can be filled in
from what the data actually contains. No record is changed or removed here.
"""
from common import get_logger, load_config, out_dir, raw_archive_path, read_raw_tables, sha256_file, write_json


def main():
    cfg = load_config()
    log = get_logger(cfg, "00_inspect")
    path = raw_archive_path(cfg)
    tables = read_raw_tables(cfg)
    od = out_dir(cfg, "00_inspect")
    summary = {"archive": str(path.name), "sha256": sha256_file(path), "tables": {}}
    lines = [f"# Inspection of {path.name}", "", f"SHA-256: `{summary['sha256']}`", ""]
    for name, df in tables.items():
        log.info("table %s: %d rows x %d columns", name, len(df), df.shape[1])
        tinfo = {"rows": len(df), "columns": list(df.columns), "top_values": {}}
        lines += [f"## {name}", "", f"Rows: {len(df):,}; columns: {df.shape[1]}", ""]
        for c in df.columns:
            vc = df[c].astype(str).str.strip().value_counts(dropna=False)
            top = vc.head(25)
            tinfo["top_values"][c] = {str(k): int(v) for k, v in top.items()}
            blank = int((df[c].astype(str).str.strip() == "").sum())
            lines += [f"### `{c}`", "", f"Distinct values: {df[c].nunique():,}; blank: {blank:,}", "",
                      "| value | count |", "|---|---|"]
            lines += [f"| {str(k)[:80]} | {v:,} |" for k, v in top.items()]
            lines += [""]
        summary["tables"][name] = tinfo
    write_json(summary, od / "inspection.json")
    (od / "inspection.md").write_text("\n".join(lines), encoding="utf8")
    log.info("wrote %s", od / "inspection.md")


if __name__ == "__main__":
    main()
