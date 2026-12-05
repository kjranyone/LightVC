#!/usr/bin/env bash
set -uo pipefail
CK=results/snv_p140_t6/last.pt
O=../results/snv_p140
export SNV_F0V4=1 SNV_WIN_CAP_MS=7.5 SNV_W_YIN=600 SNV_TAU_UV=500 SNV_GATE_IF0=none HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=4
P140_TAG=_t6 P140_CK=$CK SNV_DEV=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 uv run --no-sync python snv_diag/p140_org.py > $O/org_t6.log 2>&1; echo ORG_EXIT $?
SNV_F0V5=$CK uv run --no-sync python snv_diag/p108_lab.py v6 track=snv_f0v4:f0_net_track > $O/p108_v6.log 2>&1; echo P108_EXIT $?
SNV_F0V5=$CK SNV_F0V5_VETO=1 uv run --no-sync python snv_diag/p108_lab.py v6f track=snv_f0v4:f0_net_track > $O/p108_v6f.log 2>&1; echo P108F_EXIT $?
for arm in cand6 cand6f; do
  V=; [ $arm = cand6f ] && V=1
  export SNV_F0V5=$CK SNV_DEV=cuda SNV_GUARD=1 P137_ARM=$arm
  if [ -n "$V" ]; then export SNV_F0V5_VETO=1; else unset SNV_F0V5_VETO; fi
  uv run --no-sync python snv_diag/p133_make_ear.py arm=$arm > $O/make_$arm.log 2>&1; echo EAR_$arm $?
  P133_CK=$CK P133_CAND=$arm uv run --no-sync python snv_diag/p133_item8.py > $O/item8_$arm.log 2>&1; echo I8_$arm $?
  uv run --no-sync python snv_diag/p137_out.py > ../results/snv_p137/out_$arm.log 2>&1; echo DEV_$arm $?
  P137_SET=nv P137_NV_ALL=1 uv run --no-sync python snv_diag/p137_out.py > ../results/snv_p137/out_nv_$arm.log 2>&1; echo NV_$arm $?
  env -u SNV_F0V5 -u SNV_F0V5_VETO uv run --no-sync python snv_diag/p137_out.py sel $arm > $O/sel_$arm.log 2>&1; echo SEL_$arm $?
done
