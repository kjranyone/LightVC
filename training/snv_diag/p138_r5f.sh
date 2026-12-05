#!/usr/bin/env bash
set -uo pipefail
export OMP_NUM_THREADS=4 SNV_F0V4=1 SNV_DEV=cuda SNV_GUARD=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 SNV_F0V5=results/snv_p133_t5/last.pt SNV_F0V5_VETO=1 SNV_GATE_IF0=none P137_ARM=r5f
O=../results/snv_p137; R=../results/snv_p138r
uv run --no-sync python snv_diag/p133_make_ear.py arm=r5f > $R/make_r5f.log 2>&1; echo EAR_EXIT $?
uv run --no-sync python snv_diag/p137_out.py > $O/out_r5f.log 2>&1; echo DEV_EXIT $?
P137_SET=nv P137_NV_ALL=1 uv run --no-sync python snv_diag/p137_out.py > $O/out_nv_r5f.log 2>&1; echo NV_EXIT $?
env -u SNV_F0V5 -u SNV_F0V5_VETO uv run --no-sync python snv_diag/p137_out.py sel r5f > ../results/snv_p138/sel_r5f.log 2>&1; echo SEL_EXIT $?
bash snv_diag/p138_gates_r.sh > $R/gates.log 2>&1; echo CHAIN_EXIT $? >> $R/gates.log
