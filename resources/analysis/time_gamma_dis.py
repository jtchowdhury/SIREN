#!/usr/bin/env python3
"""
time_gamma_dis.py -- time per generated event vs neutrino energy, GammaDISFromSpline
vs DISFromSpline, CC and NC nu_e.

Two cases for GammaDIS, because Pythia has to be initialized again whenever the
neutrino energy changes:
  fixed energy   all events at one energy: one initialization, then events only
  spread energy  energies drawn from E^-1: a new initialization for every event
For each fixed energy the first event (which includes the initialization) is
reported separately from the per-event time of the rest.

    export LHAPDF_DATA_PATH=$(lhapdf-config --datadir)
    python time_gamma_dis.py --n 200
    python time_gamma_dis.py --plot-only
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import siren
from siren._util import GenerateEvents

import gamma_dis_common as G
from gamma_dis_samples import MODEL, NUE, NUCLEON, make_injector

ITYPE = {"cc": 1, "nc": 2}


def load_xs(channel, gamma):
    kw = dict(primary_types=[NUE], target_types=[NUCLEON], isoscalar=True,
              process_types=[channel.upper()])
    if gamma:
        kw["shower_model_path"] = MODEL
    procs, _ = siren.utilities.load_processes("CSMSDISSplines", **kw)
    xs = procs[NUE]
    if gamma:
        for x in xs:
            if x.InteractionType() != ITYPE[channel]:
                x.SetInteractionType(ITYPE[channel])
    return xs


def run(channel, gamma, edist, n, seed, detector):
    inj = make_injector(load_xs(channel, gamma), edist, n, detector, seed)
    events, times = GenerateEvents(inj)
    E = np.array([next(iter(ev.tree)).record.primary_momentum[0] if list(ev.tree) else np.nan
                  for ev in events])
    return E, np.array(times)


def generate(args, path):
    detector = siren.utilities.load_detector("IceCube")
    out = {"energies": np.array(args.energies)}
    for ch in ("cc", "nc"):
        for name, gamma in (("gamma", True), ("dis", False)):
            first, per_event, per_event_err = [], [], []
            for k, E in enumerate(args.energies):
                print(f"{ch} {name} fixed E = {E:g} GeV")
                _, t = run(ch, gamma, siren.distributions.Monoenergetic(E), args.n,
                           args.seed + k, detector)
                first.append(t[0])
                per_event.append(np.median(t[1:]))
                per_event_err.append(np.std(t[1:]) / np.sqrt(len(t) - 1))
            out[f"{ch}_{name}_first"] = np.array(first)
            out[f"{ch}_{name}_fixed"] = np.array(per_event)
            out[f"{ch}_{name}_fixed_err"] = np.array(per_event_err)
            print(f"{ch} {name} spread energy")
            E, t = run(ch, gamma, siren.distributions.PowerLaw(1, min(args.energies),
                       max(args.energies)), args.n_spread, args.seed + 100, detector)
            out[f"{ch}_{name}_spread_E"] = E
            out[f"{ch}_{name}_spread_t"] = t
    np.savez(path, **out)
    print("wrote", path)


def binned_median(E, t, edges):
    idx = np.digitize(E, edges) - 1
    c, m = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() >= 3:
            c.append(np.sqrt(edges[b] * edges[b + 1]))
            m.append(np.median(t[sel]))
    return np.array(c), np.array(m)


def plot(path, outdir):
    d = np.load(path)
    E = d["energies"]
    edges = np.logspace(np.log10(E.min()), np.log10(E.max()), 9)
    for ch in ("cc", "nc"):
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
        for name, col, lab in (("gamma", G.COLORS["gamma"], "GammaDISFromSpline"),
                               ("dis", G.COLORS["dis"], "DISFromSpline")):
            ax.errorbar(E, 1e3 * d[f"{ch}_{name}_fixed"], yerr=1e3 * d[f"{ch}_{name}_fixed_err"],
                        fmt="o-", color=col, lw=2, label=f"{lab}, fixed energy")
            c, m = binned_median(d[f"{ch}_{name}_spread_E"], d[f"{ch}_{name}_spread_t"], edges)
            ax.plot(c, 1e3 * m, "s--", color=col, lw=2, label=f"{lab}, spread energy")
        ax.plot(E, 1e3 * d[f"{ch}_gamma_first"], "^:", color=G.COLORS["gamma"], alpha=0.7,
                label="GammaDISFromSpline, first event (Pythia setup)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"Neutrino Energy  $E_\nu$  [GeV]", fontsize=15)
        ax.set_ylabel("Time per event [ms]", fontsize=15)
        G.title(ax, f"Event Generation Time ({ch.upper()} $\\nu_e$)")
        G.legend(ax, loc="upper left")
        G.style(ax)
        G.savefig(fig, outdir, f"time_per_event_{ch}.png")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--energies", type=float, nargs="+", default=list(np.logspace(2, 6, 9)))
    ap.add_argument("--n", type=int, default=200, help="events per fixed energy")
    ap.add_argument("--n-spread", type=int, default=400, help="events for the spread-energy run")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="output/gamma_dis_timing.npz")
    ap.add_argument("--outdir", default="output/gamma_dis_plots/timing")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if not args.plot_only:
        if not os.environ.get("LHAPDF_DATA_PATH"):
            raise SystemExit("set LHAPDF_DATA_PATH first: export LHAPDF_DATA_PATH=$(lhapdf-config --datadir)")
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        generate(args, args.out)
    plot(args.out, args.outdir)


if __name__ == "__main__":
    main()
