"""Compare judges against each other, instead of trusting one of them.

    python framework/judge_agreement.py --judges results/judge_local.jsonl \
        results/judge_hydrogen.jsonl results/judge.jsonl

Why this exists. The benchmark's judge column is produced by an LLM, and an
LLM judge has two failure modes that a single column cannot reveal:

  1. It may simply be weak. The only judge here that can cover every response
     is a local 8B model, because every hosted judge reachable from this
     project is capped at 20 requests per day and the Pro tier at zero. An 8B
     judge grading long clinical summaries is a real compromise.

  2. It may favour its own family. Six of the eight contenders are Gemma or
     Gemini, two are Qwen. The hosted judges are Gemini models, so they share
     a family with six of the eight - and gemini-3.5-flash-lite is a contender
     graded by its own sibling line.

Neither can be argued away from inside one column; both can be MEASURED by
having a second judge grade the same pairs and comparing. That is all this
script does.

What it does not do. It never merges judges into one score. A mean over two
judges is not a measurement of anything, and a column half from one judge and
half from another is worse than a column with holes - so each judge keeps its
own file and this script only ever compares them pair-wise on the
(model_key, case_id) pairs they both covered.

Reading the output honestly: the overlap is small by construction, because the
hosted judge's whole daily allowance is 20 requests. A correlation over 16
pairs is an indication, not a finding, and the script prints n beside every
number so that it cannot be quoted without it.
"""

import argparse
import collections
import io
import json
import math
import os

# Model family -> vendor. Only this mapping is hardcoded, because it is the
# part that does not change: Gemini and Gemma are both Google's, so a Gemini
# judge grading Gemma contenders is grading its own vendor's models. Each run
# record carries model_family already, written from the model's config, so the
# contender side of this is read from the data and cannot go stale when a
# model is added.
FAMILY_VENDOR = {
    "gemini": "google",
    "gemma": "google",
    "qwen": "alibaba",
    "llama": "meta",
    "mistral": "mistral",
}


def vendor_of_family(family):
    """Vendor for a recorded model_family, falling back to the family itself."""
    if not family:
        return "unknown"
    return FAMILY_VENDOR.get(str(family).lower(), str(family).lower())


def vendor_of_model_id(model_id):
    """Vendor for a judge, which is named by model id rather than family."""
    j = (model_id or "").lower()
    for family, vendor in FAMILY_VENDOR.items():
        if family in j:
            return vendor
    return "unknown"


def contender_vendors(paths):
    """model_key -> vendor, read from the run records themselves."""
    import glob
    out = {}
    for path in glob.glob(os.path.join("results", "runs_*.jsonl")):
        for line in io.open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("model_family"):
                out[row["model_key"]] = vendor_of_family(row["model_family"])
    return out


def load(paths):
    """Verdicts keyed by judge, then by (model_key, case_id)."""
    by_judge = collections.defaultdict(dict)
    for path in paths:
        if not os.path.exists(path):
            print("  (missing, skipped: %s)" % path)
            continue
        for line in io.open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            verdict = row.get("verdict") or {}
            if "error" in verdict or "mean_score" not in verdict:
                continue
            by_judge[row["judge_model"]][(row["model_key"], row["case_id"])] = verdict
    return by_judge


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    if len(xs) < 3:
        return None
    return pearson(_ranks(xs), _ranks(ys))


VENDORS = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--out", default="results/judge_agreement.json")
    args = ap.parse_args()

    global VENDORS
    VENDORS = contender_vendors(args.judges)
    print("=== judges loaded ===")
    by_judge = load(args.judges)
    for jm, pairs in sorted(by_judge.items(), key=lambda kv: -len(kv[1])):
        models = sorted({mk for mk, _ in pairs})
        print("  %-24s %3d verdicts over %d models (family: %s)"
              % (jm, len(pairs), len(models), vendor_of_model_id(jm)))
    if len(by_judge) < 2:
        print("\nOnly one judge present - nothing to compare. This script needs "
              "at least two judge columns over overlapping pairs.")
        return 1

    report = {"judges": {jm: {"verdicts": len(p), "family": vendor_of_model_id(jm)}
                         for jm, p in by_judge.items()},
              "comparisons": []}

    names = sorted(by_judge, key=lambda jm: -len(by_judge[jm]))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(set(by_judge[a]) & set(by_judge[b]))
            print("\n=== %s  vs  %s ===" % (a, b))
            if not shared:
                print("  no shared (model, case) pairs - not comparable")
                report["comparisons"].append(
                    {"judge_a": a, "judge_b": b, "n": 0,
                     "note": "no shared pairs"})
                continue

            xs = [by_judge[a][k]["mean_score"] for k in shared]
            ys = [by_judge[b][k]["mean_score"] for k in shared]
            deltas = [x - y for x, y in zip(xs, ys)]
            mean_delta = sum(deltas) / len(deltas)
            mae = sum(abs(d) for d in deltas) / len(deltas)
            r = pearson(xs, ys)
            rho = spearman(xs, ys)

            print("  shared pairs           n = %d" % len(shared))
            print("  mean score, %-12s %.3f" % (a[:12], sum(xs) / len(xs)))
            print("  mean score, %-12s %.3f" % (b[:12], sum(ys) / len(ys)))
            print("  mean delta (a - b)     %+.3f   (mean absolute %.3f)"
                  % (mean_delta, mae))
            print("  Pearson  r             %s" % ("%.3f" % r if r is not None else "n/a (n<3)"))
            print("  Spearman rho           %s" % ("%.3f" % rho if rho is not None else "n/a (n<3)"))

            # Favouritism: does judge a reward its own family more than judge b
            # does, on the SAME pairs? A systematic gap is evidence of family
            # preference by one of the two - the sign says which direction, and
            # it cannot say which judge is the biased one, only that they
            # disagree about one family more than the other.
            fam_delta = collections.defaultdict(list)
            for k, d in zip(shared, deltas):
                fam_delta[VENDORS.get(k[0], "unknown")].append(d)
            print("  delta by contender family (a - b):")
            fam_out = {}
            for fam, ds in sorted(fam_delta.items()):
                fam_out[fam] = {"n": len(ds), "mean_delta": sum(ds) / len(ds)}
                flag = ""
                if fam == vendor_of_model_id(a) and len(ds) >= 3:
                    flag = "  <- judge A's own family"
                if fam == vendor_of_model_id(b) and len(ds) >= 3:
                    flag = "  <- judge B's own family"
                print("    %-8s n=%2d  %+.3f%s" % (fam, len(ds), sum(ds) / len(ds), flag))

            # Do the two judges order the models the same way? This is the
            # question the benchmark actually asks, and it survives a judge
            # being harsh or generous overall - only the ORDER matters.
            rank_note = None
            per_model = collections.defaultdict(lambda: ([], []))
            for k in shared:
                per_model[k[0]][0].append(by_judge[a][k]["mean_score"])
                per_model[k[0]][1].append(by_judge[b][k]["mean_score"])
            usable = {m: v for m, v in per_model.items() if len(v[0]) >= 1}
            if len(usable) >= 3:
                ma = [sum(v[0]) / len(v[0]) for v in usable.values()]
                mb = [sum(v[1]) / len(v[1]) for v in usable.values()]
                rr = spearman(ma, mb)
                print("  model-ordering agreement over %d models: Spearman %s"
                      % (len(usable), "%.3f" % rr if rr is not None else "n/a"))
                rank_note = {"models": len(usable), "spearman": rr}
            else:
                print("  model-ordering agreement: needs 3+ shared models, have %d"
                      % len(usable))

            # Per-dimension disagreement: which part of the rubric do they
            # argue about? A judge that agrees on faithfulness but not on tone
            # is telling you something different from one that disagrees evenly.
            dims = collections.defaultdict(list)
            for k in shared:
                sa = by_judge[a][k].get("scores") or {}
                sb = by_judge[b][k].get("scores") or {}
                for dim in set(sa) & set(sb):
                    dims[dim].append(sa[dim] - sb[dim])
            if dims:
                worst = sorted(dims.items(),
                               key=lambda kv: -abs(sum(kv[1]) / len(kv[1])))
                print("  largest per-dimension disagreements (a - b):")
                for dim, ds in worst[:4]:
                    print("    %-22s n=%2d  %+.3f" % (dim, len(ds), sum(ds) / len(ds)))

            report["comparisons"].append({
                "judge_a": a, "judge_b": b, "n": len(shared),
                "mean_a": sum(xs) / len(xs), "mean_b": sum(ys) / len(ys),
                "mean_delta": mean_delta, "mean_abs_delta": mae,
                "pearson": r, "spearman": rho,
                "family_delta": fam_out,
                "model_ordering": rank_note,
                "dimension_delta": {d: sum(v) / len(v) for d, v in dims.items()},
                "shared_pairs": ["%s/%s" % k for k in shared],
            })

    with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\nwrote %s" % args.out)

    small = [c for c in report["comparisons"] if 0 < c["n"] < 20]
    if small:
        print("\nCAVEAT: %d of %d comparisons rest on fewer than 20 shared "
              "pairs. The hosted judges are capped at 20 requests per day per "
              "project, so a small overlap is structural and not a sampling "
              "choice. Quote n with every figure above."
              % (len(small), len(report["comparisons"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
