#!/usr/bin/env bash
# Runner for the ct*ct offset isolation test.  Argument: "on" / "off" to
# toggle BLB_DISABLE_RING2FIELD_OFFSET.

set -u
MODE=${1:-on}     # "on"  = offset enabled (default BLB), "off" = disabled.
PORT=${2:-9100}
XVAL=${3:-1.0}

case "$MODE" in
    on)
        OFFSET_ENV=""
        TAG=on
        ;;
    off)
        OFFSET_ENV="BLB_DISABLE_RING2FIELD_OFFSET=1"
        TAG=off
        ;;
    *)
        echo "Usage: $0 [on|off] [port] [xval]" >&2
        exit 1
        ;;
esac

BIN=/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/build/bin/test_ctct_offset
LOG=/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt

echo "[run_ctct.sh] mode=$MODE port=$PORT xval=$XVAL"
echo "[run_ctct.sh] log files: $LOG/ctct_${TAG}_alice.log  $LOG/ctct_${TAG}_bob.log"

# Launch BOB (server) in background.
env $OFFSET_ENV $BIN r=2 ip=127.0.0.1 p=$PORT xval=$XVAL \
    >"$LOG/ctct_${TAG}_bob.log" 2>&1 &
BOB_PID=$!
sleep 1
# Launch ALICE in foreground.
env $OFFSET_ENV $BIN r=1 ip=127.0.0.1 p=$PORT xval=$XVAL \
    >"$LOG/ctct_${TAG}_alice.log" 2>&1
wait $BOB_PID || true

echo "[run_ctct.sh] === ALICE log (tail) ==="
tail -n 60 "$LOG/ctct_${TAG}_alice.log"
echo "[run_ctct.sh] === BOB log (tail) ==="
tail -n 30 "$LOG/ctct_${TAG}_bob.log"
