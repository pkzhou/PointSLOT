#!/usr/bin/env bash
# Headless PointSLOT demo on one KITTI tracking training sequence (default 0014).
# SLOT.MODE 4: GT 2D boxes + track ids from the KITTI labels replace the online
# YOLOv5/DeepSORT front end (as the README suggests); PointSLOT then does stereo
# ORB ego-localization, object motion probability, object BA and 3D object
# tracking.  Prints "[demo] RESULT: PASS|FAIL".
set -u
SEQ=${SEQ:-0014}
DATA=${DATA:-/data}
ROOT=/home/zpk/SLOT/ORB_SLAM2
SEQDIR=$DATA/kitti_tracking/$SEQ
OUT=$DATA/pointslot_out/$SEQ
TEMPLATE=${TEMPLATE:-$ROOT/Examples/Stereo/0014-0017.yaml}

echo "[demo] sequence $SEQ -> $SEQDIR"
python3 $ROOT/docker/fetch_kitti_tracking_seq.py "$SEQ" "$SEQDIR" || { echo "[demo] RESULT: FAIL (data download)"; exit 1; }
# files the code expects inside the sequence folder
cp -f "$SEQDIR/label_02.txt" "$SEQDIR/ObjectTracking.txt"
[ -f "$SEQDIR/0011.txt" ] || : > "$SEQDIR/0011.txt"   # offline camera poses (read, unused)
NIMG=$(ls "$SEQDIR/image_02" | grep -c '\.png$')

mkdir -p "$OUT"
python3 $ROOT/docker/make_yaml.py "$TEMPLATE" "$SEQDIR/calib.txt" "$OUT/settings.yaml"

cd "$OUT"
echo "[demo] running stereo_kitti on $NIMG stereo frames (SLOT.MODE 4)"
START=$(date +%s.%N)
timeout ${TIMEOUT:-1800} $ROOT/Examples/Stereo/stereo_kitti $ROOT/Vocabulary/ORBvoc.bin \
    "$OUT/settings.yaml" "$SEQDIR" Kitti_Tracking 0.1 > "$OUT/stereo_kitti.log" 2>&1
RC=$?
END=$(date +%s.%N)
grep -E "Images in the sequence|median tracking time|mean tracking time|New map created|Failed" "$OUT/stereo_kitti.log"
echo "[demo] stereo_kitti exit code $RC, wall time $(python3 -c "print('%.1f s'%($END-$START))")"
rm -rf "$OUT/test_tracking"; cp -r $ROOT/test_tracking "$OUT/test_tracking" 2>/dev/null

NTRAJ=$( [ -f CameraTrajectory.txt ] && wc -l < CameraTrajectory.txt || echo 0)
echo "[demo] CameraTrajectory.txt: $NTRAJ poses"
python3 $ROOT/docker/eval_kitti.py "$SEQDIR" "$OUT/CameraTrajectory.txt" "$OUT/test_tracking" || true

if [ "$RC" -eq 0 ] && [ "$NTRAJ" -eq "$NIMG" ] && python3 - "$OUT/eval.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
ok = r["ate_rmse_m"] < 0.05 * max(r["gt_path_m"], 1.0) + 0.5 and r.get("object_estimates_matched_to_gt", 0) > 0
sys.exit(0 if ok else 1)
PY
then
    echo "[demo] RESULT: PASS (seq $SEQ: $NTRAJ/$NIMG frames tracked, ATE/objects in $OUT/eval.json)"
else
    echo "[demo] RESULT: FAIL (rc=$RC, poses=$NTRAJ/$NIMG; see $OUT/stereo_kitti.log)"
    exit 1
fi
