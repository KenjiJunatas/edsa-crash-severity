"""Stage 09: compare EDSA test-year patterns with official Metro Manila MMARAS figures (Section 4.8).

The official figures below were transcribed from the MMDA Road Safety Unit reports
"MMARAS Traffic Accident Report, January to December 2015" and "... 2016" (Collision Types table and
Breakdown by time of day table). They cover ALL of Metro Manila, not only EDSA, so only the ORDERING of
severe shares is compared (Spearman rank correlation), not their levels. Descriptive only.
"""
import pandas as pd

from common import get_logger, load_config, out_dir, write_json

# (fatal, non-fatal injury, grand total) for 2015 and 2016, Metro Manila
COLLISION = {
    "Self-Accident": [(34, 457, 1049), (33, 566, 1366)],
    "Other": [(12, 227, 569), (4, 216, 507)],          # MMARAS "Head-on"; in the EDSA data, Other = Head-On only
    "Multiple": [(19, 619, 2504), (14, 610, 2661)],     # MMARAS "Multiple Collision"
    "Angle Impact": [(11, 983, 4693), (14, 871, 4385)],
    "No Collision Stated": [(121, 5454, 34610), (90, 5079, 36921)],
    "Hit Object": [(18, 220, 2177), (27, 185, 2396)],
    "Side Swipe": [(22, 1928, 21084), (20, 2078, 26801)],
    "Rear-End": [(28, 1488, 16246), (21, 1635, 21894)],
}
HIT_PEDESTRIAN = [(194, 4536, 4730), (163, 4065, 4231)]
HOURS_2015 = [(23, 350, 1373), (35, 424, 1647), (33, 402, 1535), (32, 402, 1419), (31, 453, 1633), (31, 596, 2104),
              (21, 776, 3053), (20, 956, 4339), (19, 920, 4529), (21, 858, 4730), (16, 801, 5446), (10, 795, 5598),
              (18, 780, 5347), (11, 737, 4956), (24, 728, 5699), (15, 830, 5803), (21, 921, 5434), (9, 835, 4670),
              (18, 758, 4403), (21, 787, 5397), (10, 719, 4534), (13, 704, 3874), (28, 668, 3681), (29, 666, 3356)]
HOURS_2016 = [(25, 349, 1735), (25, 423, 1940), (26, 402, 1695), (27, 390, 1555), (27, 409, 1876), (21, 501, 2314),
              (17, 673, 3782), (11, 818, 5064), (8, 871, 5406), (13, 727, 5555), (17, 719, 6074), (16, 741, 6474),
              (17, 732, 6144), (12, 657, 5569), (9, 807, 6539), (11, 840, 6398), (21, 843, 6071), (21, 935, 5423),
              (12, 748, 4956), (15, 788, 5951), (10, 732, 5205), (10, 784, 4380), (13, 663, 4292), (31, 668, 3981)]
TOTALS = {"2015": (519, 17103, 95615), "2016": (426, 16416, 109322)}


def main():
    cfg = load_config()
    log = get_logger(cfg, "09_mmaras_comparison")
    od = out_dir(cfg, "09_mmaras_comparison")
    desc = out_dir(cfg, "08_descriptives")
    ct = pd.read_csv(desc / "by_collision_type.csv").set_index("collision_type")
    rows = []
    for k, v in COLLISION.items():
        sev, tot = sum(a + b for a, b, _ in v), sum(t for *_, t in v)
        rows.append({"collision_type": k, "mmaras_records": tot, "mmaras_severe_share": sev / tot,
                     "edsa_test_records": int(ct.loc[k, "records_test"]),
                     "edsa_test_severe_share": float(ct.loc[k, "severe_share_test"])})
    c = pd.DataFrame(rows)
    c.to_csv(od / "collision_type_comparison.csv", index=False)
    hr = pd.read_csv(desc / "by_hour.csv", dtype={"hour": str}).set_index("hour")
    h = pd.DataFrame({"hour": [f"{i:02d}" for i in range(24)],
                      "mmaras_severe_share": [(a + b + x + y) / (t + u) for (a, b, t), (x, y, u) in zip(HOURS_2015, HOURS_2016)]})
    h["edsa_all_years_severe_share"] = [
        (hr.loc[k, "severe_train"] + hr.loc[k, "severe_test"]) / (hr.loc[k, "records_train"] + hr.loc[k, "records_test"])
        for k in h["hour"]]
    h.to_csv(od / "hour_comparison.csv", index=False)
    hp_sev = sum(a + b for a, b, _ in HIT_PEDESTRIAN)
    summary = {
        "collision_spearman": float(c["mmaras_severe_share"].corr(c["edsa_test_severe_share"], method="spearman")),
        "hour_spearman": float(h["mmaras_severe_share"].corr(h["edsa_all_years_severe_share"], method="spearman")),
        "mmaras_severe_share_by_year": {y: (f + n) / t for y, (f, n, t) in TOTALS.items()},
        "mmaras_hit_pedestrian_records_2015_2016": sum(t for *_, t in HIT_PEDESTRIAN),
        "mmaras_hit_pedestrian_fatal_2015_2016": sum(a for a, _, _ in HIT_PEDESTRIAN),
        "mmaras_hit_pedestrian_share_of_fatal": sum(a for a, _, _ in HIT_PEDESTRIAN) / sum(f for f, _, _ in TOTALS.values()),
        "mmaras_hit_pedestrian_severe": hp_sev,
    }
    write_json(summary, od / "summary.json")
    log.info("collision-type rank correlation %.3f; hour rank correlation %.3f",
             summary["collision_spearman"], summary["hour_spearman"])


if __name__ == "__main__":
    main()
