#!/bin/bash
# Full reproduction, CPU only (about 7 hours on 2 cores). First: python src/00_download.py
set -e
cd "$(dirname "$0")/src"; export PYTHONPATH=$PWD PYTHONUNBUFFERED=1 MEKAN_CACHE=${MEKAN_CACHE:-$PWD/../data}; L=../logs; mkdir -p $L ../out
python 00_download.py       | tee $L/00_download.log
python 01_encode.py         | tee $L/01_encode.log
python 02_channels.py       | tee $L/02_channels.log
python 03_select.py         | tee $L/03_select.log        # validation split C only
python 03b_select.py        | tee $L/03b_select.log       # validation split C only
python 02b_neural_baselines.py | tee $L/02b_neural.log
python 04_experiments.py main    | tee $L/04_main.log
python 05_ltr.py            | tee $L/05_ltr.log
python 07_cpcd.py           | tee $L/07_cpcd.log
python 07b_cpcd_relation.py | tee $L/07b_cpcd_relation.log
python 04_experiments.py shapley | tee $L/04_shapley.log
python 04_experiments.py robust  | tee $L/04_robust.log
python 06_openmodels.py ce  | tee $L/06_ce.log
python 04_experiments.py gru     | tee $L/04_gru.log
python 06_openmodels.py qwen | tee $L/06_qwen.log
python 03c_dropout_check.py | tee $L/03c_dropout_check.log
python 09_latency.py        | tee $L/09_latency.log
python 08_analysis.py       | tee $L/08_analysis.log
