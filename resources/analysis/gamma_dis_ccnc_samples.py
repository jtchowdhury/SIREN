#!/usr/bin/env python3
"""
gamma_dis_ccnc_samples.py -- GammaDISFromSpline samples for the CC vs NC
event-shower plots (plot_gamma_dis_ccnc.py).

nu_e on isoscalar nucleons, IceCube, isotropic. In NC the outgoing lepton is the
neutrino (kept as a real, unshowered track), so there is no electron subshower.

  ccnc_mono_E<E>_{cc,nc}.npz   one fixed E_nu each   (spaghetti plot at fixed E_nu)
  ccnc_range_{cc,nc}.npz       E_nu ~ E^-1 over [emin, emax]
                               (spaghetti plot at fixed E_had by selection, and
                                L2/KS vs E_had)

Stored per event: E_nu, x, y, lepton 4-mom (lep), blob 4-mom (blob = had_*),
every final-state hadron (had_pid, had_p), the charm hadron kept as a real particle
(charm, charm_pid) and every real subshower (sub_amp, sub_alpha, sub_beta,
sub_parent; parent -1 = the electron, CC only).

Usage (compute node):
    export SIREN_ROOT=$HOME/SIREN
    python gamma_dis_ccnc_samples.py --n-mono 300 --n-range 20000
"""
import os
import argparse
import numpy as np
import siren
from siren._util import GenerateEvents

from gamma_dis_samples import MODEL, NUE, NUCLEON, GAMMASUB, make_injector, four

ITYPE = {"cc": 1, "nc": 2}   # DISFromSpline interaction_type_


def load_xs(channel):
    procs, _ = siren.utilities.load_processes(
        "CSMSDISSplines", primary_types=[NUE], target_types=[NUCLEON], isoscalar=True,
        process_types=[channel.upper()], shower_model_path=MODEL)
    xs = procs[NUE]
    for x in xs:
        # GammaDIS already detects NC from the file name; set it explicitly anyway
        if x.InteractionType() != ITYPE[channel]:
            print(f"  note: {channel}: GammaDIS reported type {x.InteractionType()}, "
                  f"setting {ITYPE[channel]}")
            x.SetInteractionType(ITYPE[channel])
    return xs


def extract(events, channel):
    c = {k: [] for k in ("E_nu", "x", "y", "lep", "blob", "muon", "charm", "charm_pid", "had_n",
                         "had_pid", "had_p", "had_ekin", "sub_n", "sub_amp", "sub_alpha",
                         "sub_beta", "sub_parent")}
    for i, ev in enumerate(events):
        rec = next(iter(ev.tree)).record
        ip = dict(rec.interaction_parameters)
        types = [int(t) for t in rec.signature.secondary_types]
        if i == 0:   # one-line sanity check of the signature
            real = [t for t in types if t != GAMMASUB]
            print(f"  {channel}: real (non-subshower) secondaries = {real}  "
                  f"(expect [] for CC nu_e, [{int(NUE)}] for NC, plus a charm hadron in some events)")
        c["E_nu"].append(rec.primary_momentum[0])
        c["x"].append(ip.get("bjorken_x", np.nan))
        c["y"].append(ip.get("bjorken_y", np.nan))
        c["lep"].append(four(ip, "lep"))
        c["blob"].append(four(ip, "had"))
        c["muon"].append(four(ip, "muon"))
        c["charm"].append(four(ip, "charm"))
        c["charm_pid"].append(ip.get("charm_pid", 0.0))
        n = 0
        while f"hadron{n}_E" in ip:
            c["had_pid"].append(int(ip[f"hadron{n}_pid"]))
            c["had_p"].append(four(ip, f"hadron{n}"))
            c["had_ekin"].append(ip[f"hadron{n}_Ekin"])
            n += 1
        c["had_n"].append(n)
        k = 0
        for j, t in enumerate(types):
            if t == GAMMASUB and f"sec{j}_amp" in ip:      # padding has no sec<j>_* keys
                c["sub_amp"].append(ip[f"sec{j}_amp"]); c["sub_alpha"].append(ip[f"sec{j}_alpha"])
                c["sub_beta"].append(ip[f"sec{j}_beta"]); c["sub_parent"].append(int(round(ip[f"sec{j}_parent"])))
                k += 1
        c["sub_n"].append(k)
        if channel == "nc" and k and min(c["sub_parent"][-k:]) < 0:
            raise RuntimeError("NC event has an electron subshower (parent -1): "
                               "the C++ NC handling is not active -- rebuild SIREN")
    out = {"channel": np.array(channel)}
    for key, v in c.items():
        if key in ("had_n", "sub_n"):
            out[key.replace("_n", "_off")] = np.concatenate([[0], np.cumsum(v)]).astype(np.int64)
        elif key in ("had_pid", "sub_parent"):
            out[key] = np.array(v, dtype=np.int64)
        else:
            out[key] = np.array(v, dtype=float)
    return out


def run(name, channel, edist, n, seed, outdir, detector):
    xs = load_xs(channel)
    inj = make_injector(xs, edist, n, detector, seed)
    print(f"\n== {name}: {n} events ({channel.upper()}) ==")
    events, _ = GenerateEvents(inj)
    path = os.path.join(outdir, name + ".npz")
    np.savez(path, **extract(events, channel))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=["mono", "range", "all"], default="mono",
                    help="mono (default) is enough for every plot vs E_nu; range is only "
                         "needed for the fixed-E_had plots and is slow (Pythia is set up "
                         "again for every event)")
    ap.add_argument("--energies", type=float, nargs="+", default=list(np.logspace(2, 6, 9)),
                    help="E_nu [GeV] for the fixed-E_nu samples (default 100 GeV-1 PeV, half decades)")
    ap.add_argument("--n-mono", type=int, default=300, help="events per fixed-E_nu sample")
    ap.add_argument("--n-range", type=int, default=20000,
                    help="events per range sample (fixed-E_had plots select a window from it)")
    ap.add_argument("--emin", type=float, default=1e2)
    ap.add_argument("--emax", type=float, default=1e6)
    ap.add_argument("--outdir", default="output/gamma_dis_samples")
    ap.add_argument("--channels", nargs="+", choices=["cc", "nc"], default=["cc", "nc"])
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    detector = siren.utilities.load_detector("IceCube")
    seed = 5000
    for ch in ("cc", "nc"):
        if ch not in args.channels:
            seed += (len(args.energies) if args.which in ("mono", "all") else 0) + \
                    (1 if args.which in ("range", "all") else 0)    # keep seeds stable
            continue
        if args.which in ("mono", "all"):
            for E in args.energies:
                seed += 1
                run(f"ccnc_mono_E{E:.0e}_{ch}", ch, siren.distributions.Monoenergetic(E),
                    args.n_mono, seed, args.outdir, detector)
        if args.which in ("range", "all"):
            seed += 1
            run(f"ccnc_range_{ch}", ch,
                siren.distributions.PowerLaw(1, args.emin, args.emax),
                args.n_range, seed, args.outdir, detector)


if __name__ == "__main__":
    main()
