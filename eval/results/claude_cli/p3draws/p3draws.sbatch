#!/bin/bash
#SBATCH -J glx-p3draws
#SBATCH -A coml-mlgh
#SBATCH -p short
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-28
#SBATCH -o logs/%x_%A_%a.log
set -uo pipefail
B=${GLX_BASE:?set to the working directory}; export GRAPH_BENCHMARK=${GRAPH_BENCHMARK:?} TU_ROOT=${TU_ROOT:-$B/tudata}
DS=(AIDS BZR COLLAB COLORS-3 COX2 Cuneiform DBLP_v1 DHFR ENZYMES FRANKENSTEIN Fingerprint IMDB-BINARY IMDB-MULTI KKI Letter-high MSRC_21 MSRC_9 MUTAG Mutagenicity NCI1 OHSU PROTEINS PTC_MR Peking_1 SYNTHETICnew Synthie deezer_ego_nets github_stargazers twitch_egos)
source $B/venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd $B
python p3draws/build_p3_draws.py $B/p3draws/out ${DS[$SLURM_ARRAY_TASK_ID]} 11,22,33,44,55,66,77,88 8
