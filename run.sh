#!/bin/bash
export OPENAI_API_KEY=""
# /usr/local/cuda/lib64 必須排在 conda env lib 之前：env 裡的 libcublas.so.12 (CUDA 12.9)
# 與 Jetson 系統 CUDA 不相容，排前面會造成 cublasCreate 失敗（CUBLAS_STATUS_ALLOC_FAILED）
export LD_LIBRARY_PATH=/home/cluster/miniforge3/envs/webapp_mongo_gpu/lib/python3.10/site-packages/torch/lib:/usr/local/cuda/lib64:/home/cluster/miniforge3/envs/webapp_mongo_gpu/lib:$LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
source /home/cluster/miniforge3/etc/profile.d/conda.sh && conda activate webapp_mongo_gpu && python web_app.py