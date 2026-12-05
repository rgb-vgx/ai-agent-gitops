#!/usr/bin/env bash
# Bootstrap NVIDIA Container Toolkit inside the k3d node and enable the
# standard Kubernetes GPU path (RuntimeClass + device plugin + time-slicing).
#
# The k3s node image is minimal: it ships busybox and statically linked Go
# binaries only, so the toolkit binaries cannot find a dynamic loader or glibc.
# This script copies the host loader/glibc and the toolkit into the node.
# On a production cluster the node image already contains the toolkit, so only
# the containerd drop-in and `kubectl apply -k apps/gpu` are needed.
#
# Usage: ./scripts/bootstrap-k3d-gpu.sh [k3d-node]
set -euo pipefail

NODE="${1:-k3d-meetily-server-0}"
TOOLKIT_BIN=(/usr/bin/nvidia-container-runtime /usr/bin/nvidia-container-runtime-hook /usr/bin/nvidia-container-cli)
GLIBC_LIBS=(ld-linux-x86-64.so.2 libc.so.6 libdl.so.2 libpthread.so.0 libresolv.so.2 librt.so.1 libm.so.6 libgcc_s.so.1)

for f in "${TOOLKIT_BIN[@]}" /usr/lib/x86_64-linux-gnu/libnvidia-container.so.1 \
         /usr/lib/x86_64-linux-gnu/libnvidia-container-go.so.1; do
  [[ -e "$f" ]] || { echo "missing $f (install nvidia-container-toolkit on the host)" >&2; exit 1; }
done

docker exec "$NODE" sh -c 'mkdir -p /lib/x86_64-linux-gnu /lib64 /usr/lib/x86_64-linux-gnu /etc/nvidia-container-runtime /var/lib/rancher/k3s/agent/etc/containerd/config-v3.toml.d'

for lib in "${GLIBC_LIBS[@]}"; do
  docker cp "/lib/x86_64-linux-gnu/$lib" "$NODE:/lib/x86_64-linux-gnu/$lib"
done
# Copy the resolved libraries under their sonames so the script is not tied to
# a specific toolkit/libseccomp/libcap patch version.
docker cp "$(readlink -f /usr/lib/x86_64-linux-gnu/libseccomp.so.2)" "$NODE:/lib/x86_64-linux-gnu/libseccomp.so.2"
docker cp "$(readlink -f /usr/lib/x86_64-linux-gnu/libcap.so.2)" "$NODE:/lib/x86_64-linux-gnu/libcap.so.2"
docker cp "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-container.so.1)" "$NODE:/usr/lib/x86_64-linux-gnu/libnvidia-container.so.1"
docker cp "$(readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-container-go.so.1)" "$NODE:/usr/lib/x86_64-linux-gnu/libnvidia-container-go.so.1"
for bin in "${TOOLKIT_BIN[@]}"; do
  docker cp "$bin" "$NODE:/usr/bin/$(basename "$bin")"
done
docker cp /usr/sbin/ldconfig.real "$NODE:/sbin/ldconfig.real"

docker exec "$NODE" sh -c '
ln -sf /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 /lib64/ld-linux-x86-64.so.2
ln -sf /usr/lib/x86_64-linux-gnu/libnvidia-container.so.1 /lib/x86_64-linux-gnu/libnvidia-container.so.1
ln -sf /usr/lib/x86_64-linux-gnu/libnvidia-container-go.so.1 /lib/x86_64-linux-gnu/libnvidia-container-go.so.1
ln -sf /sbin/ldconfig.real /sbin/ldconfig
chmod 755 /usr/bin/nvidia-container-runtime /usr/bin/nvidia-container-runtime-hook /usr/bin/nvidia-container-cli
'

cat <<'CONF' | docker exec -i "$NODE" sh -c 'cat > /etc/nvidia-container-runtime/config.toml'
disable-require = false
supported-driver-capabilities = "compat32,compute,display,graphics,ngx,utility,video"

[nvidia-container-cli]
environment = []
ldconfig = "@/sbin/ldconfig.real"
load-kmods = false

[nvidia-container-runtime]
log-level = "info"
mode = "legacy"
runtimes = ["runc", "crun"]
CONF

cat <<'TOML' | docker exec -i "$NODE" sh -c 'cat > /var/lib/rancher/k3s/agent/etc/containerd/config-v3.toml.d/99-nvidia.toml'
# NVIDIA runtime injected by scripts/bootstrap-k3d-gpu.sh (dev k3d cluster only).
[plugins.'io.containerd.cri.v1.runtime'.containerd.runtimes.nvidia]
  runtime_type = "io.containerd.runc.v2"

[plugins.'io.containerd.cri.v1.runtime'.containerd.runtimes.nvidia.options]
  BinaryName = "/usr/bin/nvidia-container-runtime"
  SystemdCgroup = false
TOML

docker exec "$NODE" /usr/bin/nvidia-container-cli info

echo "restarting $NODE so containerd picks up the nvidia runtime"
docker restart "$NODE" >/dev/null
for _ in $(seq 1 60); do
  kubectl get nodes >/dev/null 2>&1 && break
  sleep 5
done
kubectl wait --for=condition=Ready node --all --timeout=180s

kubectl apply -k "$(dirname "$0")/../apps/gpu"
kubectl -n nvidia-device-plugin rollout status ds/nvidia-device-plugin-daemonset --timeout=180s
kubectl get node -o custom-columns='NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
