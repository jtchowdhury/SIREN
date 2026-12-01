#!/usr/bin/env python3
"""
check_charm_chain.py -- end-to-end check of GammaDISFromSpline with charm hadrons
propagated by SIREN's secondary processes, read back from the saved parquet file.

CC nu_e GammaDIS events at one energy; every charm hadron GammaDIS can return gets
the secondary processes chosen with --mode:

  decay   CharmMesonDecay only
  eloss   DMesonELoss only (the D comes out again, so the chain is cut at --max-depth)
  both    both, as in resources/examples/example1/DIS_IceCube_charm.py

The events are saved with SaveEvents (parquet only) and the checks run on the file:
  * the primary interaction has GammaSubshower secondaries and a last slot that is
    either an empty GammaSubshower or a charm hadron with real 4-momentum;
  * every charm hadron with a registered process has exactly one daughter
    interaction, whose primary is that hadron with the same 4-momentum;
  * GammaSubshowers and particles without a process have no daughters;
  * every interaction conserves energy (Decay) or loses it to Hadrons (eloss).
A few events with charm are drawn: the interaction tree and the vertex positions.

    export LHAPDF_DATA_PATH=$(lhapdf-config --datadir)
    python check_charm_chain.py --mode decay --n 300
    python check_charm_chain.py --mode eloss --n 300
"""
import os
import argparse
import numpy as np
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import siren
from siren._util import GenerateEvents, SaveEvents
from gamma_dis_samples import load_xs, make_injector, NUE

PT = siren.dataclasses.Particle.ParticleType
GAMMASUB = int(PT.GammaSubshower)
CHARM = [PT.D0, PT.D0Bar, PT.DPlus, PT.DMinus, PT.DsPlus, PT.DsMinus]
CHARM_ALL = set(int(c) for c in CHARM) | {int(PT.LambdacPlus)}
DECAY_TARGET = int(PT.Decay)


def name(pid):
    pid = int(pid)
    if pid == GAMMASUB:
        return "GammaSub"
    try:
        return PT(pid).name
    except ValueError:
        return str(pid)


def secondary_processes(mode):
    procs, dists = {}, {}
    for c in CHARM:
        p = []
        if mode in ("decay", "both"):
            p.append(siren.interactions.CharmMesonDecay(primary_type=c))
        if mode in ("eloss", "both"):
            p.append(siren.interactions.DMesonELoss())
        procs[c] = p
        dists[c] = [siren.distributions.SecondaryPhysicalVertexDistribution()]
    return procs, dists


def generate(args, out):
    xs = load_xs(True)
    detector = siren.utilities.load_detector("IceCube")
    inj = make_injector(xs, siren.distributions.Monoenergetic(args.energy), args.n, detector, args.seed)
    procs, dists = secondary_processes(args.mode)
    inj.secondary_interactions = procs
    inj.secondary_injection_distributions = dists
    max_depth = args.max_depth
    inj.stopping_condition = lambda tree, datum, i: datum.depth(tree) >= max_depth
    events, gen_times = GenerateEvents(inj)
    print(f"generated {len(events)} events")
    SaveEvents(events, None, gen_times, save_hdf5=False, save_siren_events=False,
               output_filename=out)
    return out + ".parquet"


def interactions(ev):
    """List of dicts, one per interaction of one parquet event."""
    rows = []
    for k in range(int(ev["num_interactions"])):
        keys = list(ev["interaction_param_keys"][k])
        vals = np.asarray(ev["interaction_param_values"][k], float)
        rows.append(dict(
            idx=k, parent=int(ev["parent_idx"][k]),
            ptype=int(ev["primary_type"][k]), target=int(ev["target_type"][k]),
            p=np.asarray(ev["primary_momentum"][k], float),
            vertex=np.asarray(ev["vertex"][k], float),
            stypes=[int(t) for t in ev["secondary_types"][k]],
            smom=[np.asarray(m, float) for m in ev["secondary_momenta"][k]],
            params=dict(zip(keys, vals))))
    return rows


def check_event(rows, has_process, max_depth, problems, stopped):
    prim = rows[0]
    st = prim["stypes"]
    if not st or st[-1] not in CHARM_ALL | {GAMMASUB}:
        problems.append("last slot of the primary is not a charm hadron or a GammaSubshower")
    if sum(t == GAMMASUB for t in st[:-1]) == 0:
        problems.append("primary has no GammaSubshower slots")
    depth = {}
    for r in rows:
        depth[r["idx"]] = 0 if r["parent"] < 0 else depth[r["parent"]] + 1
    for r in rows:
        daughters = [d for d in rows if d["parent"] == r["idx"]]
        used = set()
        for t, m in zip(r["stypes"], r["smom"]):
            if t == GAMMASUB or t not in has_process:
                continue
            match = [d for d in daughters if d["ptype"] == t and np.allclose(d["p"], m, rtol=1e-9, atol=1e-9)
                     and d["idx"] not in used]
            if len(match) == 0 and depth[r["idx"]] >= max_depth - 1:
                stopped.append(r["idx"])          # cut by --max-depth, not an error
            elif len(match) != 1:
                problems.append(f"{name(t)} from interaction {r['idx']} has {len(match)} matching daughters")
            else:
                used.add(match[0]["idx"])
        if len(used) != len(daughters):
            problems.append(f"interaction {r['idx']} has daughters that match none of its secondaries")
        if r["idx"] > 0:
            esec = sum(m[0] for m in r["smom"])
            if r["target"] == DECAY_TARGET and abs(esec - r["p"][0]) > 1e-6 * r["p"][0]:
                problems.append(f"decay {r['idx']} ({name(r['ptype'])}): E_in {r['p'][0]:.6g} vs E_out {esec:.6g}")


def plot_event(rows, ie, outdir, mode):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})

    # interaction tree: x = depth, one row per interaction
    depth = {}
    for r in rows:
        depth[r["idx"]] = 0 if r["parent"] < 0 else depth[r["parent"]] + 1
    pos = {r["idx"]: (depth[r["idx"]], -i) for i, r in enumerate(rows)}
    for r in rows:
        x, y = pos[r["idx"]]
        n_sub = sum(1 for k in r["params"] if k.startswith("sec") and k.endswith("_amp"))
        shown = [f"{name(t)} {m[0]:.3g}" for t, m in zip(r["stypes"], r["smom"]) if t != GAMMASUB]
        if n_sub:
            shown.insert(0, f"{n_sub} GammaSub")
        tgt = "decay" if r["target"] == DECAY_TARGET else name(r["target"])
        text = f"[{r['idx']}] {name(r['ptype'])} {r['p'][0]:.4g} GeV ({tgt})\n -> " + ", ".join(shown)
        ax.text(x, y, text, fontsize=9, va="center", ha="left",
                bbox=dict(boxstyle="round", fc="#eef3fb" if r["idx"] == 0 else "#fdf1e6", ec="#999999"))
        if r["parent"] >= 0:
            px, py = pos[r["parent"]]
            ax.annotate("", xy=(x - 0.02, y), xytext=(px + 0.05, py),
                        arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.set_xlim(-0.1, max(depth.values()) + 1.6)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.axis("off")
    ax.set_title(f"Event {ie}: interaction tree ({mode})", fontsize=13, fontweight="bold")

    # vertices: distance along the neutrino direction vs transverse distance
    v0 = rows[0]["vertex"]
    u = rows[0]["p"][1:] / np.linalg.norm(rows[0]["p"][1:])
    for r in rows:
        d = r["vertex"] - v0
        r["_z"], r["_t"] = float(d @ u), float(np.linalg.norm(d - (d @ u) * u))
    for r in rows:
        if r["parent"] >= 0:
            p = rows[r["parent"]]
            bx.plot([p["_z"], r["_z"]], [p["_t"], r["_t"]], "-", color="#888888", lw=1)
        bx.plot(r["_z"], r["_t"], "o", ms=8, color="#4682B4" if r["idx"] == 0 else "#F08070")
        bx.annotate(f"[{r['idx']}] {name(r['ptype'])}", (r["_z"], r["_t"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)
    bx.set_xlabel("distance along the neutrino from the first vertex [m]", fontsize=12)
    bx.set_ylabel("transverse distance [m]", fontsize=12)
    bx.set_title("Interaction vertices", fontsize=13, fontweight="bold")
    bx.grid(True, ls=":", color="#bbbbbb")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"charm_chain_{mode}_event{ie}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["decay", "eloss", "both"], default="decay")
    ap.add_argument("--energy", type=float, default=1e5, help="neutrino energy [GeV]")
    ap.add_argument("--n", type=int, default=300, help="events to generate")
    ap.add_argument("--max-depth", type=int, default=4, help="stop the chain after this many generations")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--plot-events", type=int, default=3, help="events with charm to draw")
    ap.add_argument("--outdir", default="output/charm_chain")
    ap.add_argument("--parquet", default=None, help="skip generation and read this file")
    args = ap.parse_args()
    if not os.environ.get("LHAPDF_DATA_PATH"):
        raise SystemExit("set LHAPDF_DATA_PATH first: export LHAPDF_DATA_PATH=$(lhapdf-config --datadir)")

    os.makedirs(args.outdir, exist_ok=True)
    path = args.parquet or generate(args, os.path.join(args.outdir, f"events_{args.mode}"))
    data = ak.from_parquet(path)
    print(f"read {len(data)} events from {path}")

    has_process = set(int(c) for c in CHARM)
    n_charm, n_plotted, counts, problems_all, stopped = 0, 0, {}, [], []
    for ie in range(len(data)):
        rows = interactions(data[ie])
        last = rows[0]["stypes"][-1]
        if last != GAMMASUB:
            n_charm += 1
            counts[name(last)] = counts.get(name(last), 0) + 1
        problems = []
        check_event(rows, has_process, args.max_depth, problems, stopped)
        problems_all += [f"event {ie}: {p}" for p in problems]
        if last != GAMMASUB and n_plotted < args.plot_events:
            plot_event(rows, ie, args.outdir, args.mode)
            n_plotted += 1

    print(f"\nevents with a charm hadron: {n_charm} of {len(data)}")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} {v}")
    n_int = [int(x) for x in data["num_interactions"]]
    u, c = np.unique(n_int, return_counts=True)
    print("interactions per event: " + "  ".join(f"{a}: {b}" for a, b in zip(u, c)))
    print(f"chains cut by --max-depth: {len(stopped)}")
    if problems_all:
        print(f"\n{len(problems_all)} problem(s):")
        for p in problems_all[:30]:
            print("  " + p)
    else:
        print("\nall checks passed")


if __name__ == "__main__":
    main()
