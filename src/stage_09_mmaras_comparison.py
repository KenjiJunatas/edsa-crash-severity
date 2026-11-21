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

# EDSA-only official tables: (fatal, non-fatal injury, grand total) by city.
# 2017: Table 7; 2022: "EDSA By District (City) per case basis"; 2024: Table 2.8a / Appendix 7.1a;
# 2025: Table 2.5a of the respective MMARAS annual reports.
EDSA_CITY = {
    "2017": {"Quezon City": (8, 379, 6038), "Mandaluyong": (1, 114, 2191), "San Juan": (1, 8, 140),
             "Caloocan": (3, 37, 455), "Makati": (4, 121, 2589), "Pasay": (2, 117, 1222)},
    "2022": {"Quezon City": (21, 863, 3683), "Mandaluyong": (2, 258, 1510), "San Juan": (0, 14, 67),
             "Caloocan": (0, 82, 267), "Makati": (4, 317, 1520), "Pasay": (2, 158, 962)},
    "2024": {"Quezon City": (13, 968, 4455), "Mandaluyong": (3, 244, 1612), "San Juan": (0, 16, 70),
             "Caloocan": (1, 78, 297), "Makati": (3, 306, 1720), "Pasay": (2, 111, 719)},
    "2025": {"Quezon City": (5, 786, 4284), "Mandaluyong": (0, 199, 1525), "San Juan": (0, 17, 101),
             "Caloocan": (0, 73, 287), "Makati": (4, 253, 1634), "Pasay": (4, 78, 569)},
}
# EDSA 2024, Appendix 7.1d (severe = fatal + non-fatal injury, total) and Appendix 7.1c (by hour)
EDSA_2024_COLLISION = {"Self-Accident": (360, 543), "Other": (12, 40), "Multiple": (145, 368),
                       "Angle Impact": (103, 701), "No Collision Stated": (41, 264), "Hit Object": (58, 346),
                       "Side Swipe": (501, 3190), "Rear-End": (320, 2947)}
EDSA_2024_HIT_PEDESTRIAN = (9, 122, 131)
EDSA_2024_HOURS = [(2, 38, 201), (2, 49, 176), (1, 41, 137), (2, 46, 157), (3, 67, 207), (1, 91, 243),
                   (0, 122, 404), (2, 136, 481), (0, 113, 515), (1, 93, 417), (0, 71, 426), (1, 58, 410),
                   (0, 69, 393), (0, 67, 386), (0, 53, 438), (1, 67, 537), (0, 75, 557), (0, 67, 460),
                   (3, 55, 463), (1, 74, 458), (0, 63, 367), (1, 58, 291), (1, 82, 375), (0, 62, 329)]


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
    # EDSA-only official comparison
    seg = pd.read_csv(desc / "by_segment.csv").set_index("segment")
    cities = list(EDSA_CITY["2017"])
    e = pd.DataFrame({"segment": cities})
    e["dataset_2007_2016"] = [(seg.loc[c, "severe_train"] + seg.loc[c, "severe_test"]) /
                              (seg.loc[c, "records_train"] + seg.loc[c, "records_test"]) for c in cities]
    e["dataset_2015_2016"] = [float(seg.loc[c, "severe_share_test"]) for c in cities]
    for y, d in EDSA_CITY.items():
        e[f"official_{y}"] = [(d[c][0] + d[c][1]) / d[c][2] for c in cities]
    e.to_csv(od / "edsa_city_comparison.csv", index=False)
    summary["edsa_official_totals"] = {y: {"records": sum(v[2] for v in d.values()),
                                           "severe_share": sum(v[0] + v[1] for v in d.values()) / sum(v[2] for v in d.values())}
                                       for y, d in EDSA_CITY.items()}
    summary["edsa_city_spearman_vs_dataset"] = {y: float(e["dataset_2007_2016"].corr(e[f"official_{y}"], method="spearman"))
                                                for y in EDSA_CITY}
    c24 = pd.DataFrame({"collision_type": list(EDSA_2024_COLLISION),
                        "official_2024_share": [a / b for a, b in EDSA_2024_COLLISION.values()]})
    c24["dataset_test_share"] = [float(ct.loc[k, "severe_share_test"]) for k in c24["collision_type"]]
    c24.to_csv(od / "edsa_2024_collision_comparison.csv", index=False)
    summary["edsa_2024_collision_spearman"] = float(c24["official_2024_share"].corr(c24["dataset_test_share"], method="spearman"))
    h24 = pd.Series([(a + b) / t for a, b, t in EDSA_2024_HOURS])
    summary["edsa_2024_hour_spearman"] = float(h24.corr(h["edsa_all_years_severe_share"], method="spearman"))
    summary["edsa_2024_hit_pedestrian"] = {"fatal": EDSA_2024_HIT_PEDESTRIAN[0], "injury": EDSA_2024_HIT_PEDESTRIAN[1],
                                           "total": EDSA_2024_HIT_PEDESTRIAN[2]}
    write_json(summary, od / "summary.json")
    log.info("collision-type rank correlation %.3f; hour rank correlation %.3f",
             summary["collision_spearman"], summary["hour_spearman"])


if __name__ == "__main__":
    main()
