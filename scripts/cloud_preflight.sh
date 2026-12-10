#!/usr/bin/env bash
# 60-Second Hardware & NVLink Pre-Flight Check for Rented 8x H100 / B200 Cloud Nodes
set -euo pipefail

echo "=== [1/3] GPU Inventory & Driver Check ==="
nvidia-smi

echo "=== [2/3] NVLink / Interconnect Topology Check (Expect NV18 on 8x H100 SXM5) ==="
nvidia-smi topo -m

echo "=== [3/3] Local NVMe Sequential Write Speed Check (Expect > 1.5 GB/s) ==="
dd if=/dev/zero of=./_nvme_speed_test.tmp bs=64M count=16 oflag=direct 2>&1 || true
rm -f ./_nvme_speed_test.tmp

echo "Pre-flight check finished."
