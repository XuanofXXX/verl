#!/usr/bin/env bash
set +e

echo "========== SYSTEM =========="
id
cat /etc/os-release | head -6

echo "========== CONTAINER PERMISSIONS =========="
grep -E '^(CapEff|CapBnd|NoNewPrivs|Seccomp):' /proc/self/status

echo "========== AVAILABLE BINARIES =========="
for cmd in docker podman unshare; do
    command -v "$cmd" || echo "$cmd NOT FOUND"
done

echo "========== SOCKETS AND DEVICES =========="
ls -l /var/run/docker.sock \
      /run/podman/podman.sock \
      /dev/fuse 2>&1

echo "========== USER NAMESPACE =========="
if command -v unshare >/dev/null 2>&1; then
    unshare -Ur true 2>&1
    echo "unshare exit code: $?"
fi

echo "========== DOCKER =========="
if command -v docker >/dev/null 2>&1; then
    docker info 2>&1 | head -50
    docker compose version 2>&1
fi

echo "========== PODMAN =========="
if command -v podman >/dev/null 2>&1; then
    podman info 2>&1 | head -50
    podman compose version 2>&1
fi


echo "===== 1. UID/GID MAPPING ====="
cat /proc/self/uid_map
cat /proc/self/gid_map

echo "===== 2. SUBUID/SUBGID ====="
grep "^$(id -un):" /etc/subuid /etc/subgid 2>&1 || true
command -v newuidmap
command -v newgidmap

echo "===== 3. NAMESPACE AND MOUNT ====="

# 测试新 user namespace 中能否创建 mount namespace
unshare -Ur -m sh -c '
  echo "User + Mount namespace: OK"
  grep CapEff /proc/self/status
'

# 测试 PID namespace
unshare -Ur -p -f sh -c '
  echo "User + PID namespace: OK"
'

# 查看存储文件系统和剩余空间
df -Th "$HOME" /tmp

echo "===== MOUNT NAMESPACE ====="

unshare -Ur -m sh -c '
    echo "MOUNT_NS_OK"
    grep CapEff /proc/self/status
' 2>&1

echo "mount_namespace_exit=$?"

echo "===== TMPFS MOUNT ====="

unshare -Ur -m sh -c '
    d=$(mktemp -d /tmp/tb-mount.XXXXXX) || exit 1

    mount -t tmpfs -o size=4m tmpfs "$d"
    rc=$?

    echo "tmpfs_mount_exit=$rc"

    if [ "$rc" -eq 0 ]; then
        umount "$d"
    fi

    rmdir "$d"
    exit "$rc"
' 2>&1

echo "mount_test_exit=$?"

echo "===== SUBUID / SUBGID ====="

for f in /etc/subuid /etc/subgid; do
    if [ -r "$f" ]; then
        awk -F: -v user="$(id -un)" -v uid="$(id -u)" \
            '$1 == user || $1 == uid {print FILENAME ":" $0}' "$f"
    else
        echo "$f not readable or missing"
    fi
done