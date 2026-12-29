"""
export_shower_model.py
======================
Write the shower model in both formats in one step, from one or more fitted
model pickles (shower_gamma_model.py --save):

  shower_model.npz   read by the Python sampler (python/hadronic_showers.py)
  shower_model.json  read by GammaDISFromSpline in SIREN (through cereal)

If several pickles are given (e.g. hadrons and electrons fit separately), their
species are combined; for a species present in more than one, the last one wins.
Kmax is set to the largest number of components any species uses, and the unused
p(m) columns (all zero) are dropped. The JSON ends with a "metadata" block with
the Geant4 setup and the fit settings.

Run on the cluster, where the pickles and shower_gamma_model.py are:
    conda activate siren-dev
    cd geant4_shower/python_scripts
    python export_shower_model.py ../output/shower_model_had.pkl ../output/shower_model_e.pkl \
        --npz ../output/data/shower_model.npz \
        --json ../output/data/shower_model.json \
        --geant4-version 11.2.2
"""
import os
import sys
import json
import argparse
import datetime

import numpy as np


def tabulate(M, interp, n_grid):
    """species arrays and meta entries of one fitted model, tabulated on a log10(E) grid"""
    kmax = getattr(interp, "Kmax", 3)
    arrays, species = {}, {}
    for pid in interp.pid_models:
        lo, hi = interp.pid_models[pid]["logE_range"]
        logE = np.linspace(float(lo), float(hi), n_grid)
        Egrid = 10.0 ** logE
        a = {
            "logE": logE,
            "z": np.asarray(interp.z_centers(pid), float),
            "pm": np.array([interp.p_m(pid, E) for E in Egrid], float),
            "logN": np.array([np.log(max(interp.yield_mean(pid, E), 1e-300)) for E in Egrid], float),
            "logNsig": np.array([interp.yield_logsigma(pid, E) for E in Egrid], float),
        }
        Emid = 10.0 ** (0.5 * (lo + hi))
        m_avail, dims = [], {}
        for m in range(1, kmax + 1):
            mc0 = interp.mean_cov(pid, Emid, m)
            if mc0 is None:
                continue
            a[f"m{m}|mean"] = np.array([interp.mean_cov(pid, E, m)[0] for E in Egrid], float)
            a[f"m{m}|cov"] = np.array([interp.mean_cov(pid, E, m)[1] for E in Egrid], float)
            m_avail.append(m)
            dims[str(m)] = int(len(mc0[0]))
        arrays[int(pid)] = a
        species[str(int(pid))] = {
            "name": M.PID_TO_NAME.get(pid, str(pid)),
            "m_available": m_avail,
            "dims": dims,
            "logE_range": [float(lo), float(hi)],
            "E_range_GeV": [float(10.0 ** lo), float(10.0 ** hi)],
        }
    return arrays, species


def finite_list(a, what):
    a = np.asarray(a, float).ravel()
    if not np.all(np.isfinite(a)):
        raise SystemExit(f"{what} has non-finite values, which JSON cannot store")
    return a.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkls", nargs="+", help="fitted model pickles (later ones override earlier)")
    ap.add_argument("--npz", required=True, help="output .npz for the Python sampler")
    ap.add_argument("--json", required=True, help="output .json for SIREN")
    ap.add_argument("--geant4-version", required=True)
    ap.add_argument("--showers-per-point", default="1000 per point, 500 at 100 TeV")
    ap.add_argument("--min-component-weight", type=float, default=0.05)
    ap.add_argument("--model-version", default="1.0")
    ap.add_argument("--n-grid", type=int, default=256)
    ap.add_argument("--src", default=None, help="dir containing shower_gamma_model.py")
    args = ap.parse_args()

    sys.path.insert(0, args.src or os.path.dirname(os.path.abspath(__file__)))
    import shower_gamma_model as M

    arrays, species = {}, {}
    for path in args.pkls:
        a, s = tabulate(M, M.load_model(path), args.n_grid)
        for pid in a:
            if pid in arrays:
                print(f"  {pid} from {path} replaces the earlier one")
        arrays.update(a)
        species.update(s)

    kmax = max(max(s["m_available"]) for s in species.values())
    for pid, a in arrays.items():
        if np.any(a["pm"][:, kmax:] != 0):
            raise SystemExit(f"{pid}: p(m) is nonzero for m > {kmax}")
        a["pm"] = a["pm"][:, :kmax]

    created = datetime.date.today().isoformat()
    meta_npz = {
        "format": "siren-hadronic-shower-model",
        "version": 1,
        "created": created,
        "source_pkls": [os.path.abspath(p) for p in args.pkls],
        "Kmax": int(kmax),
        "n_grid": int(args.n_grid),
        "species": species,
        "constants": {"X0_ICE_CM": float(getattr(M, "X0_ICE_CM", np.nan)),
                      "LAMBDA_LCHAR": float(getattr(M, "LAMBDA_LCHAR", np.nan))},
    }
    flat = {f"{pid}|{k}": v for pid, a in arrays.items() for k, v in a.items()}
    flat["__meta__"] = np.array(json.dumps(meta_npz))
    np.savez_compressed(args.npz, **flat)

    out = {"Kmax": int(kmax), "species": []}
    for pid in sorted(arrays):
        a, s = arrays[pid], species[str(pid)]
        ms = s["m_available"]
        out["species"].append({
            "pid": pid,
            "logE": finite_list(a["logE"], f"{pid} logE"),
            "pm": finite_list(a["pm"], f"{pid} pm"),
            "logN": finite_list(a["logN"], f"{pid} logN"),
            "logNsig": finite_list(a["logNsig"], f"{pid} logNsig"),
            "m": ms,
            "mean": [finite_list(a[f"m{m}|mean"], f"{pid} m{m} mean") for m in ms],
            "cov": [finite_list(a[f"m{m}|cov"], f"{pid} m{m} cov") for m in ms],
        })
    out["metadata"] = {
        "model_version": args.model_version,
        "created": created,
        "geant4_version": args.geant4_version,
        "physics_list": "FTFP_BERT",
        "production_cut_mm": 1.0,
        "optical_physics": False,
        "medium": "H2O, 0.917 g/cm3 (ice)",
        "cherenkov_counting": "Frank-Tamm photon count per step, n = 1.33, 300-600 nm",
        "profile_binning": "depth along the primary direction, 600 bins of 5 cm",
        "showers_per_point": args.showers_per_point,
        "species": {k: {"name": v["name"], "E_range_GeV": v["E_range_GeV"],
                        "m_available": v["m_available"]} for k, v in species.items()},
        "fit": {"Kmax": int(kmax), "min_component_weight": args.min_component_weight},
    }
    with open(args.json, "w") as f:
        json.dump(out, f)

    for k in sorted(species, key=int):
        v = species[k]
        print(f"  {v['name']:5s} ({int(k):>5}): m={v['m_available']}  "
              f"E=[{v['E_range_GeV'][0]:.3g}, {v['E_range_GeV'][1]:.3g}] GeV")
    print(f"wrote {args.npz} and {args.json}: Kmax = {kmax}, {len(species)} species")


if __name__ == "__main__":
    main()
