#!/bin/bash
# 由 TPU VM 的启动元数据运行。控制器只传固定代号的私有归档与训练目录。
set -euo pipefail
set -- @BOOT_ARGS@
test "$#" = 4
if systemctl is-active --quiet haojie-train.service; then
    exit 0
fi
if ! id -u haojie-train >/dev/null 2>&1; then
    useradd --create-home --user-group --shell /usr/sbin/nologin haojie-train
fi
install -d -m 0700 -o haojie-train -g haojie-train /mnt/haojie

# 来自桶的归档只在普通用户下解压和执行。训练进程直接接收系统的终止信号。
worker=$(cat <<'TRAIN'
set -euo pipefail
umask 077
ulimit -c 0
cd /mnt/haojie
export HOME=/home/haojie-train PATH="/snap/bin:$PATH" CLOUDSDK_CORE_DISABLE_USAGE_REPORTING=true
if [ ! -x tpu-bench/venv/bin/python ]; then
    gcloud storage cp "$1" runtime.tar.zst --quiet
    tar --no-same-owner --zstd -xf runtime.tar.zst
    rm runtime.tar.zst
fi
cd tpu-bench
export UV_PYTHON_INSTALL_DIR="$PWD/python" UV_CACHE_DIR="$PWD/uv-cache"
export PATH="$PWD/tools/bin:$PWD/venv/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS=tpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1 HAOJIE_PROFILE=sample
uv pip install --python venv/bin/python 'google-cloud-storage==3.18.2' 'backports.zstd==1.9.0'
gcloud storage cp "$2" training.tar.gz --quiet
mkdir -p release
tar --no-same-owner -xzf training.tar.gz -C release
rm training.tar.gz
cd release
export PYTHONPATH="$PWD"
exec python -B -u -m training.haojie run --device tpu --hardware-preset auto \
    --directory "/mnt/haojie/runs/$4" --resume --backup-root "$3" \
    --save-seconds 300 --backup-interval 10
TRAIN
)
# 异常退出后冷却一分钟，同一小时内含首次启动最多三次，正常停训不重启。
exec systemd-run --unit=haojie-train --uid=haojie-train --gid=haojie-train \
    --property=LimitMEMLOCK=infinity --property=Restart=on-failure --property=RestartSec=60s \
    --property=StartLimitIntervalSec=1h --property=StartLimitBurst=3 \
    /bin/bash -c "$worker" -- "$@"
