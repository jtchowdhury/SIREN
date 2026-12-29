#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# batch_scan_highE.sh
# Submit SLURM G4 jobs for the energy points that are missing from the shower
# model, so every species reaches 100 TeV:
#
#     pi0 pip pim Kp Km      100 TeV            (have 10 GeV - 30 TeV)
#     em  ph  pbar nbar      30 TeV and 100 TeV (have 10 GeV - 10 TeV)
#
# KS, KL, p, n already reach 100 TeV. As for those, 100 TeV points use 500
# showers (the 3-day wall limit), the others 1000.
#
# Output goes straight into output/data/h5, next to the existing files, which is
# the directory build_shower_model.sh fits. Existing files are never overwritten
# unless --force is given, so the old points stay in the library.
#
# Usage (run from the geant4_shower/ directory):
#   bash macros/batch_scan_highE.sh --dryrun   # print, don't submit
#   bash macros/batch_scan_highE.sh            # submit only missing jobs
# ─────────────────────────────────────────────────────────────────────────────

DRYRUN=false
FORCE=false
for arg in "$@"; do
    case "$arg" in
        --dryrun) DRYRUN=true ;;
        --force)  FORCE=true  ;;
    esac
done

SIMBIN="$(pwd)/build/sim"
OUTDIR="$(pwd)/output/data/h5"
LOGDIR="$(pwd)/logs"
mkdir -p "$OUTDIR" "$LOGDIR"

PARTITION="shared"
declare -A WALLTIME=( [30000]="2-12:00:00" [100000]="3-00:00:00" )
declare -A NEVENTS=(  [30000]=1000          [100000]=500 )

# "PDG name energies"
JOBS=(
    "111 pi0 100000"
    "211 pip 100000"
    "-211 pim 100000"
    "321 Kp 100000"
    "-321 Km 100000"
    "11 em 30000 100000"
    "22 ph 30000 100000"
    "-2212 pbar 30000 100000"
    "-2112 nbar 30000 100000"
)

for line in "${JOBS[@]}"; do
    read -r PID NAME ENERGIES <<< "$line"
    for E in $ENERGIES; do
        OUTFILE="${OUTDIR}/shower_${NAME}_E${E}GeV.h5"
        JOB="g4_${NAME}_E${E}"

        if [[ -f "$OUTFILE" && "$FORCE" == false ]]; then
            echo "SKIP (exists): $OUTFILE"
            continue
        fi

        # sim has no baked-in RPATH, so the Geant4 libs (in the conda env) must be
        # on LD_LIBRARY_PATH at run time.
        WRAP="source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh && \
              conda activate siren-dev && \
              export LD_LIBRARY_PATH=\\\$CONDA_PREFIX/lib:\\\$LD_LIBRARY_PATH && \
              $SIMBIN --pid $PID --energy $E --nevents ${NEVENTS[$E]} --output $OUTFILE"

        CMD="sbatch \
            --job-name=${JOB} \
            --partition=${PARTITION} \
            --time=${WALLTIME[$E]} \
            --mem=4G \
            --cpus-per-task=1 \
            --output=${LOGDIR}/${JOB}_%j.out \
            --error=${LOGDIR}/${JOB}_%j.err \
            --wrap=\"${WRAP}\""

        if $DRYRUN; then
            echo "[DRYRUN] $CMD"
        else
            eval "$CMD"
            echo "Submitted: $JOB  (${NEVENTS[$E]} events, wall=${WALLTIME[$E]})"
        fi
    done
done
