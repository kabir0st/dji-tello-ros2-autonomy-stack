#!/bin/bash
# Download the two models the objects node needs (135 MB) into src/navigation/models.
# Run it once with internet, then: colcon build --symlink-install --packages-select navigation
set -e
models="$(dirname "$0")/../src/navigation/models"
mkdir -p "$models" && cd "$models"

get() {  # name, sha256, url
    if ! echo "$2  $1" | sha256sum --check --status 2>/dev/null; then
        curl -L --fail -o "$1" "$3"
        echo "$2  $1" | sha256sum --check
    fi
}
# Depth Anything V2 Metric Small, indoor (Apache 2.0)
get depth.onnx 573938dbaa0f3c8fb56bf32b89292821155f34ad0c8ed0dc256e49944058db03 \
    https://huggingface.co/k-okada/depth-anything-v2-metric-small-onnx/resolve/5494458701c7274fa82af484e2f2d226c948b54d/depth_anything_v2_metric_hypersim_vits_518.onnx
# YOLOX-S (Apache 2.0)
get pots.onnx c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
echo "models ready in $PWD"
