#!/usr/bin/env bash
# One command from a fresh AWS GPU machine to results in S3. The machine trains its share of a batch
# (configs/batches/*.toml: which runs, how many per machine, where results go), uploads each run as it
# ends, then shuts itself down.
#
#   git clone https://github.com/TristanHodgson/ML_Research_with_G-Research.git instab && instab/scripts/aws_batch.sh configs/batches/dataset.toml
#
# First it checks the machine (GPU and driver, Python >= 3.11, disk, S3 access) and stops with a message
# if something is wrong. Then it carries on in the background and you can log out. The rest takes
# hours: install the environment (setup.sh gpu), fetch the data, check determinism, train, upload, shut down.
#
#   tail -f ~/instab-batch.log                                   # follow it on the machine
#   python scripts/batch.py status configs/batches/dataset.toml   # or from anywhere with access to the bucket
#
# Options, after the batch file:
#   key=value       change a batch setting for this machine, e.g. runs_per_machine=3 only='^A-'
#   --foreground    stay attached instead (Ctrl-C stops the batch and leaves the machine on)
#   --no-shutdown   leave the machine on at the end (same as shutdown=false)
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$SELF" | sed '$d; s/^# \{0,1\}//'; }
say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\nerror: %s\n' "$*" >&2; exit 1; }

# Absolute paths before the cd: the background stage relaunches this script by its own path.
CALLER_PWD="$PWD"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO="$(dirname "$(dirname "$SELF")")"
cd "$REPO"

BATCH="" FOREGROUND=0 ARGS=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --foreground) FOREGROUND=1 ;;
    --no-shutdown) ARGS+=("shutdown=false") ;;
    -*) die "unknown option $arg (see --help)" ;;
    *) if [[ -z "$BATCH" ]]; then BATCH="$arg"; else ARGS+=("$arg"); fi ;;
  esac
done
[[ -n "$BATCH" ]] || { usage; exit 2; }
if [[ "$BATCH" != /* ]]; then  # relative to where the command was typed, else to the repo
  if [[ -f "$CALLER_PWD/$BATCH" ]]; then BATCH="$CALLER_PWD/$BATCH"; else BATCH="$REPO/$BATCH"; fi
fi
[[ -f "$BATCH" ]] || die "no batch file $BATCH (they are in configs/batches/)"

# ---------------------------------------------------------------------------------------------------
# Background stage: everything slow. Started by the foreground stage below, detached from the terminal.

finish() {
  local rc=$?
  set +e
  say "batch ended (exit code $rc)"
  PYTHONPATH="$REPO" "$PY" scripts/batch.py publish-log "$BATCH" "${ARGS[@]}" \
      --log "$INSTAB_BATCH_LOG" --exit-code "$rc" || say "could not upload this log"
  if [[ "$SHUTDOWN" == 1 && "$ON_EC2" == 1 ]]; then
    say "shutting the machine down in 1 minute (to cancel: sudo shutdown -c)"
    sudo shutdown -h +1 "instab batch finished"
  elif [[ "$SHUTDOWN" == 1 ]]; then
    say "not an EC2 machine: leaving it on"
  fi
}

if [[ "${INSTAB_BATCH_STAGE:-}" == background ]]; then
  trap finish EXIT
  trap 'SHUTDOWN=0; say "interrupted: the machine stays on"; exit 130' INT
  say "machine $INSTAB_MACHINE ${INSTAB_INSTANCE_TYPE:+($INSTAB_INSTANCE_TYPE) }in $REPO, commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
  if .venv/bin/python -c 'import torch, instab' 2>/dev/null; then
    say "environment: .venv already set up"
  else
    say "environment: ./setup.sh $TARGET (a few minutes)"
    PYTHON="$PY" ./setup.sh "$TARGET"
  fi
  .venv/bin/python scripts/batch.py run "$BATCH" "${ARGS[@]}"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------
# Foreground stage: quick checks while you are still watching, then detach.

say "checking this machine for batch $(basename "$BATCH")"

# Is this EC2? (IMDSv2; no answer within 2 s means no)
imds() {
  local token
  token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token \
            -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null) || return 1
  curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null
}
INSTANCE_ID="" INSTANCE_TYPE=""
if command -v curl >/dev/null; then
  INSTANCE_ID=$(imds instance-id || true)
  INSTANCE_TYPE=$(imds instance-type || true)
fi
ON_EC2=0; [[ -n "$INSTANCE_ID" ]] && ON_EC2=1
host=$(hostname -s 2>/dev/null || true)
export INSTAB_MACHINE="${INSTANCE_ID:-${host:-${HOSTNAME:-machine}}}-$(date -u +%Y%m%d-%H%M%S)"
export INSTAB_INSTANCE_TYPE="$INSTANCE_TYPE"
# When the machine started: its boot time on EC2 (our machines are cut off 24 h after launch, and the
# batch setting deadline_hours counts from here), otherwise now. Set INSTAB_MACHINE_START (epoch seconds) to override.
if [[ -z "${INSTAB_MACHINE_START:-}" ]]; then
  if (( ON_EC2 )) && [[ -r /proc/uptime ]]; then
    INSTAB_MACHINE_START=$(( $(date +%s) - $(cut -d. -f1 /proc/uptime) ))
  else
    INSTAB_MACHINE_START=$(date +%s)
  fi
fi
export INSTAB_MACHINE_START

# Only one batch per machine.
if pgrep -f "scripts/batch.py run" >/dev/null; then
  die "a batch is already running on this machine (pgrep -af scripts/batch.py)"
fi

# GPU and driver.
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  TARGET=gpu
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  say "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) x $(nvidia-smi -L | wc -l), driver $driver"
  (( ${driver%%.*} >= 570 )) || die "NVIDIA driver $driver is too old: need >= 570 (CUDA 12.8). Use a newer GPU AMI."
elif (( ON_EC2 )); then
  die "no NVIDIA GPU or driver. Use a GPU instance (e.g. g6.xlarge) with an AMI that has the NVIDIA driver."
else
  TARGET=cpu
  say "no GPU: CPU environment (fine for rehearsing with configs/batches/tiny_cpu.toml)"
fi

# Python >= 3.11, with venv support (Debian/Ubuntu ship that separately).
find_python() {
  local c
  for c in python3.13 python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}
apt_install() { sudo apt-get -o DPkg::Lock::Timeout=600 -qq update && sudo apt-get -o DPkg::Lock::Timeout=600 -y -qq install "$@"; }
if ! PY=$(find_python); then
  say "Python >= 3.11 not found: installing python3.12"
  if command -v apt-get >/dev/null; then apt_install python3.12 python3.12-venv || true
  elif command -v dnf >/dev/null; then sudo dnf install -y -q python3.12 || true; fi
  PY=$(find_python) || die "could not install Python >= 3.11. Use an AMI with Python 3.11+ (e.g. Ubuntu 24.04)."
fi
PYVER=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
if ! "$PY" -c 'import ensurepip, venv' 2>/dev/null; then
  say "installing python$PYVER-venv"
  command -v apt-get >/dev/null && apt_install "python$PYVER-venv" >/dev/null
  "$PY" -c 'import ensurepip, venv' 2>/dev/null || die "$PY cannot create virtual environments"
fi
PY=$(command -v "$PY")
say "Python: $PY ($PYVER)"

# Disk: the environment (~8 GB), data (~2 GB) and the runs in flight (~11 GB each).
free_gb=$(df -Pk "$REPO" | awk 'NR==2 {print int($4 / 1048576)}')
if [[ "$TARGET" == gpu ]] && (( free_gb < 30 )); then
  die "only $free_gb GB free on $(df -P "$REPO" | awk 'NR==2 {print $6}'): need at least 30 GB (create the instance with a ~100 GB root volume)"
fi
say "disk: $free_gb GB free"

# The batch file, and access to S3 (installs the AWS CLI into .venv if it is missing or too old).
ENV_OUT=$(mktemp)
run_preflight() { PYTHONPATH="$REPO" "$PY" scripts/batch.py preflight "$BATCH" "${ARGS[@]}" --env-out "$ENV_OUT"; }
set +e; run_preflight; rc=$?; set -e
if (( rc == 3 )); then
  say "installing the AWS CLI into .venv"
  [[ -x .venv/bin/python ]] || "$PY" -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip awscli
  export INSTAB_AWS="$REPO/.venv/bin/aws"
  set +e; run_preflight; rc=$?; set -e
fi
(( rc == 0 )) || die "the checks above failed; nothing was started"
# shellcheck disable=SC1090
source "$ENV_OUT"; rm -f "$ENV_OUT"

if [[ "$SHUTDOWN" == 1 && "$ON_EC2" == 1 ]] && ! sudo -n true 2>/dev/null; then
  die "shutting down needs passwordless sudo (the default 'ubuntu'/'ec2-user' user has it); or pass --no-shutdown"
fi
git rev-parse --short HEAD >/dev/null 2>&1 || say "warning: not a git checkout; runs will not record a commit"

# Detach.
export INSTAB_BATCH_STAGE=background PY TARGET ON_EC2 SHUTDOWN
export INSTAB_BATCH_LOG="$HOME/instab-batch-${INSTAB_MACHINE}.log"
ln -sfn "$INSTAB_BATCH_LOG" "$HOME/instab-batch.log"
echo
if (( FOREGROUND )); then
  say "starting in the foreground; log: $INSTAB_BATCH_LOG"
  "$SELF" "$BATCH" "${ARGS[@]}" 2>&1 | (trap '' INT; exec tee "$INSTAB_BATCH_LOG")  # tee outlives Ctrl-C
  exit "${PIPESTATUS[0]}"
fi
setsid nohup "$SELF" "$BATCH" "${ARGS[@]}" >"$INSTAB_BATCH_LOG" 2>&1 </dev/null &
pid=$!
sleep 5  # setup takes minutes, so a background stage that has already exited failed to start
if ! kill -0 "$pid" 2>/dev/null && ! grep -q "environment:" "$INSTAB_BATCH_LOG"; then
  cat "$INSTAB_BATCH_LOG" >&2
  die "the background stage did not start (log above, in $INSTAB_BATCH_LOG)"
fi
say "started in the background (pid $pid). You can log out now."
echo "  follow it here:      tail -f ~/instab-batch.log"
echo "  or from anywhere:    python scripts/batch.py status configs/batches/$(basename "$BATCH")"
echo "  machine summary:     $UPLOAD_TO/_batches/$BATCH_NAME/$INSTAB_MACHINE/"
if [[ "$SHUTDOWN" == 1 && "$ON_EC2" == 1 ]]; then
  echo "  when it is done, the machine shuts itself down."
fi
