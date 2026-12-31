ROOT="/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main"
cd "$ROOT/SCI/tests/bert_large_bolt"

killall -9 ckks_bert_large_main 2>/dev/null || true
rm -f block2_alice.log block2_bob.log block2_delta_slots.txt

EXE="$ROOT/SCI/build/bin/ckks_bert_large_main"
DATA="$ROOT/SCI/dataset/quantize/mrpc_uniform"

BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_BLOCK2=1 BLB_DISABLE_HALF_PACK=1 \
BLB_DELTA_WEIGHT=1 BLB_REPACK_BSGS=1 \
"$EXE" r=1 p=8912 N=128 ip=127.0.0.1 path="$DATA" id=0 \
> block2_alice.log 2>&1 &

sleep 3

BLB_CKKS_RUN_INFERENCE=1 BLB_CKKS_NUM_LAYERS=1 BLB_CKKS_DEBUG_DUMP=1 \
BLB_VERIFY_BLOCK2=1 BLB_DISABLE_HALF_PACK=1 \
BLB_DELTA_WEIGHT=1 BLB_REPACK_BSGS=1 \
BLB_DUMP_FULL_SLOTS="$PWD/block2_delta_slots.txt" \
"$EXE" r=2 p=8912 N=128 ip=127.0.0.1 path="$DATA" id=0 \
> block2_bob.log 2>&1 &

wait
