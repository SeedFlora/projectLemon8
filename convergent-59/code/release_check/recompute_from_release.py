#!/usr/bin/env python3
"""Recompute the paper's corpus, label, and score figures from the text-free release files.

Reads only data/split_manifest.csv, data/refresh_occurrences.csv, data/human_labels.csv,
data/test_predictions.csv, and configs/run_manifests/*.json of this release (no review text, no
model, no GPU), recomputes the numbers reported in Tables 2, 3, 5, 6, and 7 and in Sections 2.6,
3.2, 3.3, and 3.4, and compares each with the value printed in the paper at the paper's precision.

Conventions follow analysis/bootstrap_metrics.py and analysis/human_label_metrics.py: per-category
F1 = 2TP / (support + predicted), macro-F1 averages the categories present in the truth or the
predictions, rows are sorted by row_id, and the bootstrap draws one index matrix with
numpy.random.default_rng(2026).integers(0, n, size=(10000, n)) shared by all systems.

Run from anywhere:  python recompute_from_release.py   (requires numpy and pandas)
Exit status 0 when every comparison matches.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RELEASE = Path(__file__).resolve().parents[2]
DATA = RELEASE / "data"
K = 8
SYSTEMS = ["tfidf_lr", "mmbert_small", "nomic_v2_moe", "mgte_base", "jina_v5_nano", "nusabert_base"]
ENCODERS = SYSTEMS[1:]
CHECKS: list[tuple[str, object, object, bool]] = []


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, dtype=str, keep_default_na=False)


def check(label: str, value, claimed, decimals: int | None = None) -> None:
    if decimals is None:
        ok = value == claimed
    else:
        ok = abs(float(value) - float(claimed)) <= 0.5 * 10 ** (-decimals) + 1e-12
    CHECKS.append((label, value, claimed, ok))


# ------------------------------------------------------------------------------- metrics
def confusion(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(truth * K + pred, minlength=K * K).reshape(K, K)


def batched_confusions(truth, pred, idx):
    keys = (truth * K + pred)[idx]
    offsets = np.arange(idx.shape[0], dtype=np.int64)[:, None] * (K * K)
    return np.bincount((keys + offsets).ravel(), minlength=idx.shape[0] * K * K).reshape(idx.shape[0], K, K)


def per_class_f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1), np.nan)


def macro_f1(cm):
    return np.nanmean(per_class_f1(cm), axis=-1)


def point(truth, pred) -> dict:
    cm = confusion(truth, pred)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(K), where=support > 0)
    return {"macro_f1": float(macro_f1(cm)), "accuracy": float(np.trace(cm) / cm.sum()),
            "balanced_accuracy": float(recall[support > 0].mean()), "f1": per_class_f1(cm)}


def interval(values, level=0.95):
    a = (1 - level) / 2
    return [float(v) for v in np.percentile(values, [100 * a, 100 * (1 - a)])]


def mcnemar(correct_a, correct_b):
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    idx = {v: i for i, v in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        cm[idx[x], idx[y]] += 1
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)


# ------------------------------------------------------------------------------- corpus (Tables 2 and 3)
def corpus():
    m = read("split_manifest.csv")
    occ = read("refresh_occurrences.csv")
    src = ["original_export", "google_play", "apple_app_store"]
    gate = m.service_gate_passed.eq("true")
    conf = m.confident.eq("true")
    flagged = gate & ~conf
    check("unique texts", len(m), 17690)
    check("row_id unique", bool(m.row_id.is_unique), True)
    occ_counts = occ.groupby(["store", "relation"]).size()
    for s, claims in {"google_play": (4783, 1450, 24, 3309), "apple_app_store": (66, 11, 0, 55)}.items():
        part = occ[occ.store.eq(s)]
        check(f"Table 2 {s} occurrences", len(part), claims[0])
        check(f"Table 2 {s} repeat an original text", int(part.relation.eq("repeats_original_text").sum()), claims[1])
        check(f"Table 2 {s} repeat a text kept from the same source", int(part.relation.eq("repeats_refresh_text").sum()), claims[2])
        check(f"Table 2 {s} unique texts (new_text rows)", int(part.relation.eq("new_text").sum()), claims[3])
    check("Table 2 original texts repeated by the refresh", occ.loc[occ.relation.eq("repeats_original_text"), "row_id"].nunique(), 342)
    check("Table 2 store review identities", (len(occ), int(occ.duplicated(["store", "store_review_id"]).sum())), (4849, 0))
    new = occ[occ.relation.eq("new_text")].set_index("row_id")
    refresh_rows = m[m.source.ne("original_export")].set_index("row_id")
    check("each refresh row has one defining store review", (len(new), bool(new.index.is_unique), set(new.index) == set(refresh_rows.index)),
          (3364, True, True))
    check("defining store reviews carry the row's text hash",
          bool((new.sha256_content_clean == refresh_rows.loc[new.index, "sha256_content_clean"]).all()), True)
    expected = occ[occ.relation.ne("repeats_original_text")].groupby("row_id").store_review_id.apply(set)
    listed = refresh_rows.store_review_ids.str.split(";").map(set)
    check("store_review_ids lists every non-original store review of the row",
          bool(all(a == b for a, b in zip(listed, expected.reindex(listed.index)))), True)
    check("export rows list no store review", bool(m.store_review_ids[m.source.eq("original_export")].eq("").all()), True)
    claims = {"original_export": (14326, 2531, (1771, 380, 380), 800, (1222, 258, 251)),
              "google_play": (3309, 592, (419, 77, 96), 172, (294, 55, 71)),
              "apple_app_store": (55, 17, (11, 3, 3), 8, (5, 2, 2))}
    for s in src:
        part = m.source.eq(s)
        unique, passed, elig, flag, confident = claims[s]
        check(f"Table 2 {s} unique texts", int(part.sum()), unique)
        check(f"Table 2 {s} passed the gate", int((part & gate).sum()), passed)
        check(f"Table 2 {s} eligible by split", tuple(int((part & m.split.eq(x)).sum()) for x in ("train", "validation", "test")), elig)
        check(f"Table 2 {s} flagged", int((part & flagged).sum()), flag)
        check(f"Table 2 {s} confident by split", tuple(int((part & conf & m.split.eq(x)).sum()) for x in ("train", "validation", "test")), confident)
    check("Table 2 total eligible by split", tuple(int(m.split.eq(x).sum()) for x in ("train", "validation", "test")), (2201, 460, 479))
    check("Table 2 total confident by split", tuple(int((conf & m.split.eq(x)).sum()) for x in ("train", "validation", "test")), (1521, 315, 324))
    check("Sec 2.3 flagged by the margin", int(m.flag_margin_below_0_08.eq("true").sum()), 937)
    check("Sec 2.3 flagged by the skin rule", int(m.flag_skin_face_without_term.eq("true").sum()), 87)
    check("Sec 2.3 flagged by distance", int(m.flag_distance_above_q99.eq("true").sum()), 13)
    check("Sec 2.3 distance flags also below the margin",
          int((m.flag_distance_above_q99.eq("true") & m.flag_margin_below_0_08.eq("true")).sum()), 13)
    any_flag = m[[c for c in m.columns if c.startswith("flag_")]].eq("true").any(axis=1)
    check("flags reproduce the confident column", bool((gate & ~any_flag).equals(conf)), True)
    check("Sec 3.1 share passing the gate (%)", 100 * gate.mean(), 17.8, 1)
    check("Sec 3.1 share confident (%)", 100 * conf.mean(), 12.2, 1)
    # groups
    elig = m[gate]
    check("no group spans two partitions", int(elig.groupby("group_key_sha256").split.nunique().gt(1).sum()), 0)
    test = m[conf & m.split.eq("test")]
    check("324 test reviews form 324 groups", (len(test), test.group_key_sha256.nunique()), (324, 324))
    check("original eligible groups", m[gate & m.source.eq("original_export")].group_key_sha256.nunique(), 2530)
    # Table 3
    cat = pd.to_numeric(m.teacher_category_id.where(gate), errors="coerce")
    t3 = {0: (569, 23.2, 314, 62, 61, 0.6055), 1: (778, 38.4, 340, 74, 65, 0.5592), 2: (353, 15.3, 209, 48, 42, 0.9097),
          3: (418, 18.4, 235, 33, 73, 0.8090), 4: (657, 42.2, 266, 65, 49, 0.7148), 5: (83, 8.4, 49, 13, 14, 3.8801),
          6: (218, 59.2, 65, 12, 12, 2.9250), 7: (64, 7.8, 43, 8, 8, 4.4215)}
    n_train = int((conf & m.split.eq("train")).sum())
    for c, (e, fpct, tr, va, te, w) in t3.items():
        rows = cat.eq(c)
        check(f"Table 3 cat {c} eligible", int(rows.sum()), e)
        check(f"Table 3 cat {c} flagged (%)", 100 * float((rows & flagged).sum()) / int(rows.sum()), fpct, 1)
        counts = tuple(int((rows & conf & m.split.eq(x)).sum()) for x in ("train", "validation", "test"))
        check(f"Table 3 cat {c} confident train/val/test", counts, (tr, va, te))
        check(f"Table 3 cat {c} class weight", n_train / (K * counts[0]), w, 4)
    check("Table 3 total flagged (%)", 100 * float(flagged.sum()) / int(gate.sum()), 31.2, 1)
    for path in sorted((RELEASE / "configs" / "run_manifests").glob("*.manifest.json")):
        weights = json.loads(path.read_text(encoding="utf-8"))["class_weights"]
        check(f"class weights in {path.name}", [round(weights[str(c)], 4) for c in range(K)], [t3[c][5] for c in range(K)])
    return m


# ------------------------------------------------------------------------------- scores (Tables 5-7)
def scores(m):
    pred = read("test_predictions.csv").sort_values("row_id", kind="mergesort").reset_index(drop=True)
    hum = read("human_labels.csv").set_index("row_id").loc[pred.row_id].reset_index()
    check("324 test rows", len(pred), 324)
    pseudo = pred.pseudo_label.astype(int).to_numpy()
    P = {s: pred[s].astype(int).to_numpy() for s in SYSTEMS}
    # Table 5 (324, pseudo-labels)
    t5 = {"tfidf_lr": (0.9726, 0.9634, 0.9784), "mmbert_small": (0.8894, 0.8940, 0.9012),
          "nomic_v2_moe": (0.9257, 0.9378, 0.9321), "mgte_base": (0.8968, 0.9110, 0.9012),
          "jina_v5_nano": (0.8522, 0.8250, 0.8951), "nusabert_base": (0.7151, 0.7245, 0.7809)}
    ci5 = {"tfidf_lr": (0.945, 0.992), "mmbert_small": (0.838, 0.928), "nomic_v2_moe": (0.885, 0.957),
           "mgte_base": (0.851, 0.932), "jina_v5_nano": (0.780, 0.901), "nusabert_base": (0.639, 0.774)}
    idx324 = np.random.default_rng(2026).integers(0, 324, size=(10000, 324))
    boot324 = {s: macro_f1(batched_confusions(pseudo, P[s], idx324)) for s in SYSTEMS}
    for s, (f1, bal, acc) in t5.items():
        r = point(pseudo, P[s])
        check(f"Table 5 {s} macro-F1", r["macro_f1"], f1, 4)
        check(f"Table 5 {s} balanced accuracy", r["balanced_accuracy"], bal, 4)
        check(f"Table 5 {s} accuracy", r["accuracy"], acc, 4)
        lo, hi = interval(boot324[s])
        check(f"Table 5 {s} 95% CI low", lo, ci5[s][0], 3)
        check(f"Table 5 {s} 95% CI high", hi, ci5[s][1], 3)
    leads = {"nomic_v2_moe": (0.047, 0.011, 0.089), "mgte_base": (0.076, 0.036, 0.122),
             "mmbert_small": (0.083, 0.036, 0.139), "jina_v5_nano": (0.120, 0.069, 0.192),
             "nusabert_base": (0.257, 0.197, 0.333)}
    for s, (d, lo, hi) in leads.items():
        diff = boot324["tfidf_lr"] - boot324[s]
        check(f"Sec 3.2 lead over {s}", point(pseudo, P["tfidf_lr"])["macro_f1"] - point(pseudo, P[s])["macro_f1"], d, 3)
        a, b = interval(diff)
        check(f"Sec 3.2 lead over {s} CI", (round(a, 3), round(b, 3)), (lo, hi))
    a, b = interval(boot324["tfidf_lr"] - boot324["nomic_v2_moe"], 0.99)
    check("Sec 3.2 Bonferroni 99% CI over Nomic", (round(a, 3), round(b, 3)), (-0.001, 0.106))
    a, b = interval(boot324["nomic_v2_moe"] - boot324["mmbert_small"])
    check("Sec 3.2 Nomic minus mmBERT CI", (round(a, 3), round(b, 3)), (-0.004, 0.082))
    ok = {s: P[s] == pseudo for s in SYSTEMS}
    check("McNemar pseudo TF-IDF vs mmBERT", mcnemar(ok["tfidf_lr"], ok["mmbert_small"])[:2], (30, 5))
    check("McNemar pseudo TF-IDF vs Nomic", mcnemar(ok["tfidf_lr"], ok["nomic_v2_moe"])[:2], (19, 4))
    for s, claim in {"mmbert_small": (21, 32), "nomic_v2_moe": (16, 22), "tfidf_lr": (3, 7)}.items():
        err = P[s] != pseudo
        check(f"Sec 3.2 {s} errors involving App use and community / all errors",
              (int((err & ((P[s] == 4) | (pseudo == 4))).sum()), int(err.sum())), claim)
    check("McNemar pseudo TF-IDF vs mmBERT p", mcnemar(ok["tfidf_lr"], ok["mmbert_small"])[2], 2.24e-5, 7)
    check("McNemar pseudo Nomic vs mmBERT p", mcnemar(ok["nomic_v2_moe"], ok["mmbert_small"])[2], 0.099, 3)
    check("Sec 2.5 resamples with a category absent from the resampled truth (324)",
          int((np.stack([np.bincount(pseudo[r], minlength=K) for r in idx324]) == 0).any(axis=1).sum()), 3)

    # human-checked labels (Section 2.6)
    first, second = hum.first_pass_label.to_numpy(), hum.second_pass_label.to_numpy()
    check("Sec 2.6 labels changed in the second pass", int((first != second).sum()), 10)
    check("Sec 2.6 X reviews (second pass)", int((second == "X").sum()), 4)
    check("Sec 2.6 X reviews were X in the first pass", bool(np.all(first[second == "X"] == "X")), True)
    check("Sec 2.6 first/second pass agreement (%)", 100 * float((first == second).mean()), 96.9, 1)
    changes = [(a, b) for a, b in zip(first, second) if a != b]
    check("Sec 2.6 changes between categories 3 and 4", sum(1 for a, b in changes if {a, b} == {"3", "4"}), 7)
    pl = pseudo.astype(str)
    moved = first != second
    check("Sec 2.6 changes toward / away from / unrelated to the pseudo-label",
          (int((moved & (second == pl)).sum()), int((moved & (first == pl)).sum()),
           int((moved & (first != pl) & (second != pl)).sum())), (4, 5, 1))
    keep = second != "X"
    h = second[keep].astype(int)
    ps = pseudo[keep]
    by_source = m.set_index("row_id").loc[pred.row_id[keep], "source"].value_counts().to_dict()
    check("Table 2 scored against human-checked labels by source",
          (by_source.get("original_export", 0), by_source.get("google_play", 0), by_source.get("apple_app_store", 0)), (248, 70, 2))
    # Table 6 (320)
    idx320 = np.random.default_rng(2026).integers(0, 320, size=(10000, 320))
    bh = {s: macro_f1(batched_confusions(h, P[s][keep], idx320)) for s in SYSTEMS}
    bp = {s: macro_f1(batched_confusions(ps, P[s][keep], idx320)) for s in SYSTEMS}
    t6 = {"tfidf_lr": (0.9723, 0.8154, (0.754, 0.862), 0.8491, 0.8219),
          "mmbert_small": (0.8896, 0.7630, (0.691, 0.815), 0.8063, 0.7781),
          "nomic_v2_moe": (0.9271, 0.7911, (0.725, 0.840), 0.8428, 0.8063),
          "mgte_base": (0.8975, 0.8100, (0.747, 0.857), 0.8565, 0.8125),
          "jina_v5_nano": (0.8524, 0.7272, (0.649, 0.783), 0.7490, 0.7656),
          "nusabert_base": (0.7212, 0.6658, (0.584, 0.731), 0.6970, 0.7344)}
    for s, (fp, fh, ci, bal, acc) in t6.items():
        check(f"Table 6 {s} pseudo-label macro-F1 (320)", point(ps, P[s][keep])["macro_f1"], fp, 4)
        r = point(h, P[s][keep])
        check(f"Table 6 {s} human macro-F1", r["macro_f1"], fh, 4)
        a, b = interval(bh[s])
        check(f"Table 6 {s} human CI", (round(a, 3), round(b, 3)), ci)
        check(f"Table 6 {s} human balanced accuracy", r["balanced_accuracy"], bal, 4)
        check(f"Table 6 {s} human accuracy", r["accuracy"], acc, 4)
    teacher = point(h, ps)
    check("Table 6 pseudo-labels human macro-F1", teacher["macro_f1"], 0.8208, 4)
    check("Table 6 pseudo-labels human balanced accuracy", teacher["balanced_accuracy"], 0.8598, 4)
    check("Table 6 pseudo-labels human accuracy", teacher["accuracy"], 0.8250, 4)
    bt = macro_f1(batched_confusions(h, ps, idx320))
    a, b = interval(bt)
    check("Table 6 pseudo-labels human CI", (round(a, 3), round(b, 3)), (0.759, 0.866))
    change = {"mmbert_small": (0.030, -0.017, 0.081), "nomic_v2_moe": (0.021, -0.019, 0.060),
              "mgte_base": (0.069, 0.030, 0.122), "jina_v5_nano": (0.032, -0.021, 0.096),
              "nusabert_base": (0.101, 0.049, 0.166)}
    for s, (d, lo, hi) in change.items():
        pt = ((point(ps, P["tfidf_lr"][keep])["macro_f1"] - point(ps, P[s][keep])["macro_f1"])
              - (point(h, P["tfidf_lr"][keep])["macro_f1"] - point(h, P[s][keep])["macro_f1"]))
        boot = (bp["tfidf_lr"] - bp[s]) - (bh["tfidf_lr"] - bh[s])
        a, b = interval(boot)
        check(f"Table 6 change in lead {s}", pt, d, 3)
        check(f"Table 6 change in lead {s} CI", (round(a, 3), round(b, 3)), (lo, hi))
        if s in ("mgte_base", "nusabert_base"):
            a99, b99 = interval(boot, 0.99)
            check(f"Sec 3.3 change in lead {s} excludes zero at 99%", a99 > 0, True)
    human_leads = {"mgte_base": (0.005, -0.033, 0.046), "nomic_v2_moe": (0.024, -0.007, 0.061),
                   "mmbert_small": (0.052, 0.006, 0.106)}
    for s, (d, lo, hi) in human_leads.items():
        a, b = interval(bh["tfidf_lr"] - bh[s])
        check(f"Sec 3.3 human lead over {s}", point(h, P["tfidf_lr"][keep])["macro_f1"] - point(h, P[s][keep])["macro_f1"], d, 3)
        check(f"Sec 3.3 human lead over {s} CI", (round(a, 3), round(b, 3)), (lo, hi))
    okh = {s: P[s][keep] == h for s in SYSTEMS}
    check("McNemar human TF-IDF vs Nomic", mcnemar(okh["tfidf_lr"], okh["nomic_v2_moe"])[:2], (10, 5))
    check("McNemar human TF-IDF vs mmBERT", mcnemar(okh["tfidf_lr"], okh["mmbert_small"])[:2], (23, 9))
    check("McNemar human TF-IDF vs mmBERT p", mcnemar(okh["tfidf_lr"], okh["mmbert_small"])[2], 0.020, 3)
    check("McNemar human Nomic vs mmBERT p", mcnemar(okh["nomic_v2_moe"], okh["mmbert_small"])[2], 0.108, 3)
    check("Sec 2.5 resamples with a category absent from the resampled truth (320)",
          int((np.stack([np.bincount(h[r], minlength=K) for r in idx320]) == 0).any(axis=1).sum()), 24)
    # Table 7 (per-category F1 against human-checked labels)
    t7 = {"pseudo": [0.838, 0.847, 0.964, 0.831, 0.651, 0.765, 0.737, 0.933],
          "tfidf_lr": [0.835, 0.863, 0.965, 0.818, 0.644, 0.688, 0.778, 0.933],
          "mmbert_small": [0.822, 0.820, 0.860, 0.797, 0.581, 0.686, 0.737, 0.800],
          "nomic_v2_moe": [0.827, 0.857, 0.943, 0.795, 0.627, 0.706, 0.700, 0.875],
          "mgte_base": [0.793, 0.809, 0.932, 0.835, 0.648, 0.811, 0.778, 0.875],
          "jina_v5_nano": [0.822, 0.824, 0.854, 0.805, 0.472, 0.429, 0.778, 0.833],
          "nusabert_base": [0.765, 0.814, 0.788, 0.764, 0.286, 0.686, 0.824, 0.400]}
    check("Table 7 support", np.bincount(h, minlength=K).tolist(), [44, 80, 41, 81, 40, 20, 7, 7])
    for s, values in t7.items():
        f1 = point(h, ps if s == "pseudo" else P[s][keep])["f1"]
        check(f"Table 7 {s}", [round(float(v), 3) for v in f1], values)
    # Section 3.4
    check("Sec 3.4 teacher agreement", int((ps == h).sum()), 264)
    check("Sec 3.4 teacher kappa", kappa(ps.tolist(), h.tolist()), 0.788, 3)
    t_err = ps != h
    for s, (repeats, corrects, new_err) in {"tfidf_lr": (53, 3, 4), "mgte_base": (39, 10, 14)}.items():
        p = P[s][keep]
        check(f"Sec 3.4 {s} repeats teacher errors", int((t_err & (p == ps)).sum()), repeats)
        check(f"Sec 3.4 {s} corrects teacher errors", int((t_err & (p == h)).sum()), corrects)
        check(f"Sec 3.4 {s} errs where the teacher is right", int((~t_err & (p != h)).sum()), new_err)
    p = P["nusabert_base"][keep]
    check("Sec 3.4 NusaBERT corrects teacher errors", int((t_err & (p == h)).sum()), 13)
    check("Sec 3.4 NusaBERT errs where the teacher is right", int((~t_err & (p != h)).sum()), 42)
    check("Sec 3.4 TF-IDF disagrees with the teacher", int((P["tfidf_lr"][keep] != ps).sum()), 7)
    xr = second == "X"
    check("Sec 3.4 TF-IDF returned the pseudo-label for all X reviews", bool(np.all(P["tfidf_lr"][xr] == pseudo[xr])), True)
    # first-pass labels (Section 2.6)
    keep1 = first != "X"
    h1 = first[keep1].astype(int)
    check("Sec 2.6 first-pass TF-IDF macro-F1", point(h1, P["tfidf_lr"][keep1])["macro_f1"], 0.8175, 4)
    check("Sec 2.6 first-pass mGTE macro-F1", point(h1, P["mgte_base"][keep1])["macro_f1"], 0.8140, 4)


def main() -> int:
    m = corpus()
    scores(m)
    width = max(len(c[0]) for c in CHECKS)
    failed = [c for c in CHECKS if not c[3]]
    for label, value, claimed, ok in CHECKS:
        shown = f"{value:.6g}" if isinstance(value, float) else str(value)
        print(f"{'ok  ' if ok else 'FAIL'} {label:<{width}}  recomputed {shown}  paper {claimed}")
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} comparisons match the paper.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
