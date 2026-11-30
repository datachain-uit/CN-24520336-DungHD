"""Tính mức đồng thuận giữa lần xem đầu (near_duplicate_review_v1.csv) và người xem thứ hai.

Đầu vào:
  --sample   crosscheck_sample_v1.csv (blind_id, id_left, id_right)
  --review   data/aptos/data_quality/near_duplicate_review_v1.csv
  --ratings  near_duplicate_crosscheck_v1.csv do người xem thứ hai ghi
             (cột bắt buộc: blind_id, classification; tùy chọn: confidence, notes)
Đầu ra: in bảng và ghi crosscheck_agreement_v1.json cạnh file ratings.
Chỉ chạy SAU KHI người xem thứ hai đã nộp phiếu.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

LABELS = ["A", "B", "C"]


def stratum(r):
    rank = int(r["rank"])
    if r["classification"] == "A":
        return "A"
    if rank <= 100 and r["grade_1"] != r["grade_2"]:
        return "C_khac_lop_hang_1_100"
    return "C_ngau_nhien_hang_101_1000"


def summarize(first, second, with_kappa=False, reps=2000, seed=20261122):
    first, second = np.asarray(first), np.asarray(second)
    n = len(first)
    out = {"n": n, "agreement": float((first == second).mean())}
    linked1, linked2 = np.isin(first, ["A", "B"]), np.isin(second, ["A", "B"])
    out["agreement_linked_vs_C"] = float((linked1 == linked2).mean())
    if with_kappa and len(set(first) | set(second)) > 1:
        out["kappa"] = float(cohen_kappa_score(first, second, labels=LABELS))
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(reps):
            i = rng.integers(0, n, n)
            if len(set(first[i]) | set(second[i])) > 1:
                boots.append(cohen_kappa_score(first[i], second[i], labels=LABELS))
        out["kappa_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    if with_kappa and (linked1.any() or linked2.any()):
        out["kappa_linked_vs_C"] = float(cohen_kappa_score(linked1, linked2))
    out["confusion_first_rows_second_cols"] = {
        a: {b: int(((first == a) & (second == b)).sum()) for b in LABELS} for a in LABELS
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--ratings", required=True)
    args = ap.parse_args()

    review = {}
    for r in csv.DictReader(open(args.review, encoding="utf-8")):
        if r["scope"] == "top1000":
            review[frozenset((r["id_1"], r["id_2"]))] = r
    ratings = {r["blind_id"].strip(): r for r in csv.DictReader(open(args.ratings, encoding="utf-8-sig"))}
    rows = []
    for s in csv.DictReader(open(args.sample, encoding="utf-8")):
        first = review[frozenset((s["id_left"], s["id_right"]))]
        second = ratings[s["blind_id"]]["classification"].strip().upper()
        if second not in LABELS:
            raise SystemExit(f"{s['blind_id']}: phân loại phải là A, B hoặc C (nhận '{second}')")
        rows.append({"blind_id": s["blind_id"], "pair_id": first["pair_id"], "rank": int(first["rank"]),
                     "stratum": stratum(first), "first": first["classification"], "second": second,
                     "confidence": ratings[s["blind_id"]].get("confidence", "")})
    if len(rows) != 65:
        raise SystemExit("Cần đủ 65 cặp.")

    result = {"overall": summarize([r["first"] for r in rows], [r["second"] for r in rows], with_kappa=True)}
    for name in sorted({r["stratum"] for r in rows}):
        sub = [r for r in rows if r["stratum"] == name]
        result[name] = summarize([r["first"] for r in sub], [r["second"] for r in sub])
    result["disagreements"] = [r for r in rows if r["first"] != r["second"]]
    result["new_A_or_B_from_C"] = [r for r in rows if r["first"] == "C" and r["second"] in ("A", "B")]

    out = Path(args.ratings).with_name("crosscheck_agreement_v1.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ["overall", "A", "C_khac_lop_hang_1_100", "C_ngau_nhien_hang_101_1000"]:
        if k in result:
            v = result[k]
            kap = f" kappa={v['kappa']:.3f} [{v['kappa_ci95'][0]:.3f}; {v['kappa_ci95'][1]:.3f}]" if "kappa" in v else ""
            print(f"{k:28s} n={v['n']:2d} đồng thuận={v['agreement']:.3f} liên kết/C={v['agreement_linked_vs_C']:.3f}{kap}")
    print(f"Bất đồng: {len(result['disagreements'])}; C → A/B: {len(result['new_A_or_B_from_C'])}. Chi tiết: {out}")


if __name__ == "__main__":
    main()
