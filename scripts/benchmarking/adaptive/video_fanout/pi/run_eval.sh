#!/bin/bash
# Stage-1 YOLO26n detections on the Pi for the four accuracy eval windows (engine runtime, 1 thread per process),
# one process per window, so 4 run in parallel. Models in order: int8 (mixed calibration), int8, fp32 (control).
cd ~/adaptive
one() {
  tag=$1
  for m in yolo26n_640x384_top32_int8_mixed yolo26n_640x384_top32_int8 yolo26n_640x384_top32; do
    out=data/eval/$tag/pi_$m.npz
    [ -f $out ] && continue
    echo "$tag $m start $(date -Is)"
    venv/bin/python scripts/reference_labels.py engine data/eval/$tag/pool data/model/$m.onnx $out 2>&1 | grep -v "^W12" | tail -1
    echo "$tag $m end $(date -Is) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
  done
}
export -f one
printf "%s\n" 0008 0708 1208 1808 | xargs -P 4 -I{} bash -c 'one {}'
echo all done $(date -Is)
