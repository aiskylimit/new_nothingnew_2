#!/usr/bin/env bash
# Chi 2 phuong phap, cung cau hinh tung bo cua tac gia DiSPaT (bang PAPER trong src/run.py), cung SFT xuat phat:
#   GPU 0: dispat_paper  DiSPaT, nguyen code tac gia          GPU 1: arot_w  AROT cua thay, so hang phu dinh co trong so tung token
# Tam chua chay 20news (6 bo con, can file cua tac gia: job #d voi download_dispat_author.txt) va fakejob (20000 buoc).
export GPU_DISPAT="${GPU_DISPAT:-0}" GPU_AROT="${GPU_AROT:-1}" SHARE_IDLE_GPU="${SHARE_IDLE_GPU:-0}"
export SEEDS="${SEEDS:-42}" MIN_FREE_MB="${MIN_FREE_MB:-50000}"   # 1 seed; moi GPU chi 1 phuong phap nen can it bo nho hon ban 4 phuong phap
# Khi can thi them vao DATASETS: fakejob 20news-0 20news-1 ... 20news-5. Cac bo da xong khong chay lai.
export DATASETS="${DATASETS:-ecoli vifd seismic lymphography}" SMOKE_DATASETS="${SMOKE_DATASETS:-ecoli vifd}"
# Tham so rieng cua AROT: sua o day roi chay lai; ket qua cu duoc cat vao output/analyze/tried, DiSPaT khong phai chay lai.
export AROT_PUSH="${AROT_PUSH:-1.0}" AROT_KAPPA="${AROT_KAPPA:-20}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/project_commands.sh" "${1:-paper}"
