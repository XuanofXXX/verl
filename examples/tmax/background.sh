# Invoked inside the task sandbox by the TMax bash tool.
set -eu
umask 077
mode=$1
if [[ $mode == start ]]; then
    dir=$(mktemp -d /tmp/tmax-bg-XXXXXXXXXXXX)
    # The supervisor owns a new process group. Detach all three streams so the
    # sandbox can finish this tool call while the service keeps running.
    setsid bash -c '
        dir=$1
        printf "%s\n" "$$" > "$dir/pid"
        bash -c "$2"
        code=$?
        printf "%s\n" "$code" > "$dir/result.tmp"
        mv "$dir/result.tmp" "$dir/result"
    ' tmax-background "$dir" "$2" </dev/null >"$dir/output" 2>&1 &
    for ((i=0; i<100; i++)); do
        if [[ -s $dir/pid ]]; then
            echo "task_id=${dir##*/}"
            exit 0
        fi
        sleep 0.02
    done
    echo "Failed to start background task" >&2
    exit 1
fi

dir=/tmp/$2
[[ -s $dir/pid ]] || { echo "Unknown task ID" >&2; exit 1; }
if [[ $mode == logs ]]; then
    tail -c 4096 -- "$dir/output"
    exit
fi
pid=$(cat "$dir/pid")
if [[ -f $dir/result ]]; then
    echo "completed exit_code=$(cat "$dir/result")"
elif [[ -f $dir/stopped ]]; then
    echo stopped
# Check the supervisor's argv before signaling a possibly reused PID.
elif [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/cmdline ]] &&
     grep -Fxzq -- "$dir" "/proc/$pid/cmdline"; then
    if [[ $mode == stop ]]; then
        kill -KILL -- "-$pid" || { [[ -f $dir/result ]] && cat "$dir/result"; exit 1; }
        touch "$dir/stopped"
        echo stopped
    else
        echo running
    fi
else
    echo "exited (status unavailable)"
fi
