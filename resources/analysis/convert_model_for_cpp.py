#!/usr/bin/env python3
"""
convert_model_for_cpp.py -- write the shower model as the JSON file that
GammaDISFromSpline reads (through cereal).

Input: shower_model.npz (the Python model) or the older shower_model_cpp.npz.
Output layout:

    {"Kmax": K,
     "species": [{"pid": 211,
                  "logE": [L], "pm": [L*K], "logN": [L], "logNsig": [L],
                  "m": [1, 2],
                  "mean": [[L*(3m-1)] for each m],
                  "cov":  [[L*(3m-1)^2] for each m]}, ...]}

2-d and 3-d arrays are flattened row-major. A "metadata" block with the Geant4
setup and the fit settings is written last; GammaDISFromSpline does not read it.

Usage:
    python convert_model_for_cpp.py \
        resources/showers/GammaShowerModel-v1.0/shower_model.npz \
        resources/showers/GammaShowerModel-v1.0/shower_model.json \
        --geant4-version 11.2.2 --showers-per-point 1000
"""
import argparse
import datetime
import json
import numpy as np


def metadata(args, kmax, species):
    return {
        "model_version": args.model_version,
        "created": datetime.date.today().isoformat(),
        "geant4_version": args.geant4_version,
        "physics_list": "FTFP_BERT",
        "production_cut_mm": 1.0,
        "optical_physics": False,
        "medium": "H2O, 0.917 g/cm3 (ice)",
        "cherenkov_counting": "Frank-Tamm photon count per step, n = 1.33, 300-600 nm",
        "profile_binning": "depth along the primary direction, 600 bins of 5 cm",
        "showers_per_point": args.showers_per_point,
        "species": {str(s["pid"]): {"log10E_GeV_min": min(s["logE"]),
                                    "log10E_GeV_max": max(s["logE"]),
                                    "n_grid_points": len(s["logE"])} for s in species},
        "fit": {"Kmax": kmax, "min_component_weight": args.min_component_weight},
    }


def main(src, dst, args):
    d = np.load(src, allow_pickle=False)
    if "__meta__" in d.files:                       # Python model file
        meta = json.loads(str(d["__meta__"]))
        kmax = int(meta.get("Kmax", 3))
        m_avail = {int(p): [int(m) for m in sp["m_available"]]
                   for p, sp in meta["species"].items()}
    else:                                           # numeric-only npz
        kmax = int(d["Kmax"][0])
        m_avail = {int(p): [int(m) for m in d[f"{int(p)}|m_avail"]] for p in d["pids"]}

    # The fit may allow more components than any species uses; Kmax is set to the
    # largest m that was fitted, and p(m) for larger m (all zero) is dropped.
    kmax_fit = kmax
    kmax = max(max(ms) for ms in m_avail.values())

    species = []
    for pid in sorted(m_avail):
        def arr(name):
            a = np.asarray(d[f"{pid}|{name}"], dtype=float).ravel()
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{pid}|{name} has non-finite values, which JSON cannot store")
            return a.tolist()
        ms = m_avail[pid]
        pm = np.asarray(d[f"{pid}|pm"], dtype=float).reshape(-1, kmax_fit)
        if np.any(pm[:, kmax:] != 0):
            raise ValueError(f"{pid}: p(m) is nonzero for m > {kmax}")
        species.append({
            "pid": pid,
            "logE": arr("logE"), "pm": pm[:, :kmax].ravel().tolist(),
            "logN": arr("logN"), "logNsig": arr("logNsig"),
            "m": ms,
            "mean": [arr(f"m{m}|mean") for m in ms],
            "cov": [arr(f"m{m}|cov") for m in ms],
        })

    with open(dst, "w") as f:
        json.dump({"Kmax": kmax, "species": species,
                   "metadata": metadata(args, kmax, species)}, f)
    print(f"wrote {dst}: Kmax = {kmax}, {len(species)} species")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--geant4-version", required=True)
    ap.add_argument("--showers-per-point", type=int, default=None)
    ap.add_argument("--min-component-weight", type=float, default=0.05)
    ap.add_argument("--model-version", default="1.0")
    args = ap.parse_args()
    main(args.src, args.dst, args)
