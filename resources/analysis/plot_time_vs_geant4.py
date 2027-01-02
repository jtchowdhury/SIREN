#!/usr/bin/env python3
"""
plot_time_vs_geant4.py -- time per event vs neutrino energy: GammaDISFromSpline
compared with simulating the same event's showers in Geant4.

  GammaDIS   measured per-event time from time_gamma_dis.py (Pythia event + shower
             sampling), fixed-energy and spread-energy cases
  Geant4     estimated per event as  Pythia time (= the GammaDIS time)  +  the sum of
             the Geant4 single-shower times of every showered particle of the event
             (hadron<j> with its kinetic energy, and the electron in CC). The
             single-shower times come from the Geant4 jobs that built the shower
             library: job run time (sacct) / showers in its output file.

Geant4 single-shower times are interpolated in log-log between simulated energies
and scaled linearly with energy outside them.

    python plot_time_vs_geant4.py \
        --timing output/gamma_dis_timing_shared.npz \
        --g4-h5 ../../geant4_shower/output/data/h5 \
        --outdir output/gamma_dis_plots/timing_shared
"""
import os
import re
import glob
import argparse
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gamma_dis_common as G

NAME_TO_PID = {"pi0": 111, "pip": 211, "pim": -211, "Kp": 321, "Km": -321, "KS": 310,
               "KL": 130, "p": 2212, "n": 2112, "em": 11, "ph": 22, "pbar": -2212,
               "nbar": -2112}


def elapsed_seconds(s):
    days = 0
    if "-" in s:
        d, s = s.split("-")
        days = int(d)
    parts = [float(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def g4_job_times(since):
    """{(name, E): seconds} of the latest COMPLETED g4_<name>_E<E> job per point"""
    # the cluster limits how long a period one sacct query may cover, so ask in pieces
    import datetime as dt
    start = dt.date.fromisoformat(since)
    today = dt.date.today() + dt.timedelta(days=1)
    out, step = "", 30
    while start < today:
        end = min(start + dt.timedelta(days=step), today)
        res = subprocess.run(["sacct", "-X", "-n", "-P", "-S", start.isoformat(),
                              "-E", end.isoformat(), "--format=JobName,Elapsed,State,End"],
                             capture_output=True, text=True)
        if res.returncode != 0:
            if "Too wide" in res.stderr and step > 1:
                step = max(1, step // 2)
                continue
            raise SystemExit(f"sacct failed for {start} to {end}: {res.stderr.strip()}")
        out += res.stdout
        start = end
    times = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 4 or not parts[2].startswith("COMPLETED"):
            continue
        m = re.match(r"g4_(\w+)_E(\d+)$", parts[0].strip())
        if not m or m.group(1) not in NAME_TO_PID:
            continue
        key = (m.group(1), int(m.group(2)))
        if key not in times or parts[3] > times[key][1]:
            times[key] = (elapsed_seconds(parts[1]), parts[3])
    return {k: v[0] for k, v in times.items()}


def g4_per_shower(h5dir, since):
    """{pid: (energies, seconds per shower)}"""
    import h5py
    jobs = g4_job_times(since)
    table = {}
    for f in sorted(glob.glob(os.path.join(h5dir, "shower_*_E*GeV.h5"))):
        m = re.match(r"shower_(\w+)_E(\d+)GeV\.h5", os.path.basename(f))
        if not m or m.group(1) not in NAME_TO_PID:
            continue
        key = (m.group(1), int(m.group(2)))
        if key not in jobs:
            print(f"  no completed job found for {os.path.basename(f)}; skipped")
            continue
        with h5py.File(f, "r") as hf:
            n = int(hf.attrs["n_events"]) if "n_events" in hf.attrs else len(hf["profiles"])
        table.setdefault(NAME_TO_PID[key[0]], []).append((key[1], jobs[key] / n))
    out = {}
    for pid, rows in table.items():
        rows.sort()
        out[pid] = (np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], float))
        print(f"  {pid:>6}: " + "  ".join(f"{E:g} GeV {t:.3g} s" for E, t in rows))
    return out


def shower_time(table, pid, E):
    if pid not in table or E <= 0:
        return 0.0
    Eg, tg = table[pid]
    if E <= Eg[0]:
        return tg[0] * E / Eg[0]
    if E >= Eg[-1]:
        return tg[-1] * E / Eg[-1]
    return float(np.exp(np.interp(np.log(E), np.log(Eg), np.log(tg))))


def g4_event_times(table, sample, cc):
    s = G.load_sample(sample)
    off = s["had_off"]
    out = []
    for e in range(len(off) - 1):
        t = sum(shower_time(table, int(s["had_pid"][i]), float(s["had_ekin"][i]))
                for i in range(off[e], off[e + 1]))
        if cc:
            t += shower_time(table, 11, G.e_kin(11, float(s["lep"][e, 0])))
        out.append(t)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing", default="output/gamma_dis_timing_shared.npz")
    ap.add_argument("--samples", default="output/gamma_dis_samples")
    ap.add_argument("--g4-h5", default="../../geant4_shower/output/data/h5")
    ap.add_argument("--since", default="2026-01-01", help="sacct start date for the G4 jobs")
    ap.add_argument("--outdir", default="output/gamma_dis_plots/timing_shared")
    args = ap.parse_args()

    print("Geant4 time per shower (from sacct and the shower files):")
    table = g4_per_shower(args.g4_h5, args.since)
    if not table:
        raise SystemExit("no Geant4 job times found; check --since and that sacct still has the jobs")
    d = np.load(args.timing)
    E = d["energies"]

    for ch in ("cc", "nc"):
        med, lo, hi, used = [], [], [], []
        for k, Enu in enumerate(E):
            path = os.path.join(args.samples, f"ccnc_mono_E{Enu:.0e}_{ch}.npz")
            if not os.path.exists(path):
                print(f"  missing {path}; skipped")
                continue
            t = g4_event_times(table, path, ch == "cc") + d[f"{ch}_gamma_fixed"][k]
            med.append(np.median(t)); lo.append(np.percentile(t, 16)); hi.append(np.percentile(t, 84))
            used.append(k)
        used = np.array(used, int)
        med, lo, hi = np.array(med), np.array(lo), np.array(hi)
        gam = d[f"{ch}_gamma_fixed"][used]

        fig, (ax, rx) = plt.subplots(2, 1, figsize=(8.2, 7.6), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.05})
        ax.fill_between(E[used], lo, hi, color=G.COLORS["dis"], alpha=0.25)
        ax.plot(E[used], med, "o-", color=G.COLORS["dis"], lw=2,
                label="Pythia + Geant4 showers (median, 16–84%)")
        ax.plot(E[used], gam, "o-", color=G.COLORS["gamma"], lw=2,
                label="GammaDISFromSpline, fixed energy")
        if f"{ch}_gamma_spread_E" in d.files:
            edges = np.logspace(np.log10(E.min()), np.log10(E.max()), 9)
            Es, ts = d[f"{ch}_gamma_spread_E"], d[f"{ch}_gamma_spread_t"]
            ok = np.isfinite(Es)
            idx = np.digitize(Es[ok], edges) - 1
            c = [np.sqrt(edges[b] * edges[b + 1]) for b in range(len(edges) - 1) if (idx == b).sum() >= 3]
            m = [np.median(ts[ok][idx == b]) for b in range(len(edges) - 1) if (idx == b).sum() >= 3]
            ax.plot(c, m, "s--", color=G.COLORS["gamma"], lw=2,
                    label="GammaDISFromSpline, spread energy")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylabel("Time per event [s]", fontsize=15)
        G.title(ax, f"Event Generation Time ({ch.upper()} $\\nu_e$)")
        G.legend(ax, loc="upper left")
        G.style(ax)
        rx.plot(E[used], med / gam, "o-", color="#222222", lw=2)
        rx.set_xscale("log"); rx.set_yscale("log")
        rx.set_xlabel(r"Neutrino Energy  $E_\nu$  [GeV]", fontsize=15)
        rx.set_ylabel("Geant4 / GammaDIS", fontsize=12)
        G.style(rx)
        G.savefig(fig, args.outdir, f"time_gammadis_vs_geant4_{ch}.png")
        plt.close(fig)
        for k, Enu in enumerate(E[used]):
            print(f"  {ch} E_nu {Enu:9.3g} GeV: GammaDIS {gam[k]:.3g} s, Pythia+Geant4 {med[k]:.3g} s, "
                  f"ratio {med[k] / gam[k]:.3g}")


if __name__ == "__main__":
    main()
