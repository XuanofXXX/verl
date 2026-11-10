# Appended to the per-allocation environment by prepare.py.
set -euo pipefail
umask 077
TASK_ID=${AFO_TASK_ID:-0}
[[ "$TASK_ID" =~ ^(0|[1-9][0-9]*)$ && "$TASK_ID" -lt "$WORKERS" ]] || exit 2
STATE="$INTERACTIVE_DIR/state"
KEYS="$INTERACTIVE_DIR/.secrets"
RUNTIME=$(mktemp -d "${TMPDIR:-/tmp}/hope_interactive_ssh.XXXXXXXX")
SSHD_PID= TUNNEL_PID= IDLE_PID=
RELAY_GENERATION=
status() {
    printf 'phase=%s\nupdated_at=%s\napp_id=%s\ntask_id=%s\nhost=%s\nrelay=%s:%s\nrelay_protocol=1\nrelay_generation=%s\n' \
        "$1" "$(date -Is)" "${AFO_APPID:-unknown}" "$TASK_ID" "$(hostname)" \
        "$RELAY_HOST" "$((PORT_BASE + TASK_ID))" "$RELAY_GENERATION" > "$STATE/worker-$TASK_ID.status.tmp"
    mv "$STATE/worker-$TASK_ID.status.tmp" "$STATE/worker-$TASK_ID.status"
}
cleanup() {
    trap - EXIT
    [[ -z "$TUNNEL_PID" ]] || kill "$TUNNEL_PID" 2>/dev/null || true
    [[ -z "$SSHD_PID" ]] || kill "$SSHD_PID" 2>/dev/null || true
    if [[ -n "$IDLE_PID" ]]; then
        kill "$IDLE_PID" 2>/dev/null || true
        wait "$IDLE_PID" 2>/dev/null || true
    fi
    rm -rf "$RUNTIME"
}
trap cleanup EXIT
trap 'status stopped; exit 0' INT TERM
status booting
if (( ${IDLE_GPU_UTIL:-0} > 0 )); then
    export RUN_V1_IDLE_SOCKET="$RUNTIME/idle.sock"
    export RUN_V1_IDLE_PYTHON
    RUN_V1_IDLE_PYTHON=$(command -v python3)
    "$RUN_V1_IDLE_PYTHON" "$INTERACTIVE_DIR/gpu_idle.py" serve \
        --socket "$RUN_V1_IDLE_SOCKET" --state "$STATE/worker-$TASK_ID.idle.json" \
        --target "$IDLE_GPU_UTIL" > "$STATE/worker-$TASK_ID.idle.log" 2>&1 &
    IDLE_PID=$!
fi
# sshd does not pass the scheduler environment into a new login shell.
ENV_FILE="$STATE/worker-$TASK_ID.env"
: > "$ENV_FILE.tmp"
for name in AFO_APPID AFO_TASK_ID AFO_ENV_CLUSTER_SPEC CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES \
    VERL_OUTPUT_DIR WORKERS RUN_V1_IDLE_SOCKET RUN_V1_IDLE_PYTHON; do
    if [[ -v "$name" ]]; then
        printf 'export %s=%q\n' "$name" "${!name}" >> "$ENV_FILE.tmp"
    fi
done
mv "$ENV_FILE.tmp" "$ENV_FILE"
SSHD=$(command -v sshd || true)
[[ -n "$SSHD" ]] || SSHD=/usr/sbin/sshd
if [[ ! -x "$SSHD" ]]; then
    status sshd_missing
    echo "Image must provide openssh-server; use a compatible image." >&2
    exit 1
fi
# Use a per-allocation port to avoid collisions if workers share a network namespace.
SSH_PORT=$((PORT_BASE + TASK_ID))
cp "$KEYS/host-$TASK_ID" "$RUNTIME/host_key"
cp "$KEYS/login.pub" "$RUNTIME/authorized_keys"
chmod 600 "$RUNTIME/host_key" "$RUNTIME/authorized_keys"
cat > "$RUNTIME/sshd_config" <<EOF
Port $SSH_PORT
ListenAddress 127.0.0.1
HostKey $RUNTIME/host_key
PidFile $RUNTIME/sshd.pid
AuthorizedKeysFile $RUNTIME/authorized_keys
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
PermitRootLogin no
StrictModes no
AllowUsers $RELAY_USER
AllowTcpForwarding yes
X11Forwarding no
UseDNS no
LogLevel VERBOSE
EOF
# Keep sshd alive across relay changes; only the outbound tunnel is replaced.
status starting_sshd
"$SSHD" -D -e -f "$RUNTIME/sshd_config" > "$STATE/worker-$TASK_ID.sshd.log" 2>&1 &
SSHD_PID=$!
sleep 2
read_relay() {
    local extra
    read -r NEXT_HOST NEXT_GENERATION extra < "$KEYS/relay.conf" || return 1
    [[ "$NEXT_HOST" =~ ^[0-9a-fA-F:.]+$ && "$NEXT_GENERATION" =~ ^[0-9a-f]{32}$ && -z "$extra" ]] || return 1
    [[ -s "$KEYS/relay_known_hosts.$NEXT_GENERATION" ]]
}
while true; do
    if ! kill -0 "$SSHD_PID" 2>/dev/null; then
        status sshd_failed
        exit 1
    fi
    if ! read_relay; then
        status waiting_relay_config
        sleep 10
        continue
    fi
    RELAY_HOST=$NEXT_HOST
    RELAY_GENERATION=$NEXT_GENERATION
    status connecting_tunnel
    ssh -F /dev/null -NT -i "$KEYS/tunnel" \
        -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$KEYS/relay_known_hosts.$RELAY_GENERATION" \
        -R "127.0.0.1:$((PORT_BASE + TASK_ID)):127.0.0.1:$SSH_PORT" \
        "$RELAY_USER@$RELAY_HOST" >> "$STATE/worker-$TASK_ID.tunnel.log" 2>&1 &
    TUNNEL_PID=$!
    sleep 3
    while kill -0 "$TUNNEL_PID" 2>/dev/null && kill -0 "$SSHD_PID" 2>/dev/null; do
        if read_relay && [[ "$NEXT_GENERATION" != "$RELAY_GENERATION" || "$NEXT_HOST" != "$RELAY_HOST" ]]; then
            break
        fi
        status tunnel_running
        sleep 10
    done
    status reconnecting
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=
    sleep 10
done
