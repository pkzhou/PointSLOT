#!/usr/bin/env python3
"""Write a PointSLOT settings yaml for a KITTI tracking sequence from its calib
file, using an upstream yaml (Examples/Stereo/0014-0017.yaml) as template and
disabling the Pangolin/OpenCV viewer for headless runs.
Usage: make_yaml.py <template.yaml> <calib.txt> <out.yaml> [selected_obj_id]"""
import re, sys
tpl, calib, out = sys.argv[1:4]
P = {}
for line in open(calib):
    if ":" in line:
        k, v = line.split(":", 1)
        P[k.strip()] = [float(x) for x in v.split()]
P2, P3 = P["P2"], P["P3"]
fx, fy, cx, cy = P2[0], P2[5], P2[2], P2[6]
bf = P2[3] - P3[3]          # fx * baseline (P[0,3] = -fx * t_x)
s = open(tpl).read()
def setv(key, val):
    global s
    s, n = re.subn(r"^(%s:)\s*[^\n#]*" % re.escape(key), r"\g<1> %s " % val, s, flags=re.M)
    assert n == 1, key
setv("Camera.fx", "%.4f" % fx); setv("Camera.fy", "%.4f" % fy)
setv("Camera.cx", "%.4f" % cx); setv("Camera.cy", "%.4f" % cy)
setv("Camera.bf", "%.5f" % bf)
setv("Viewer.UseViewer", "0")
if len(sys.argv) > 4:
    setv("Object.EnSelectTrackedObjId", sys.argv[4])
open(out, "w").write(s)
print("[yaml] fx=%.4f cx=%.4f cy=%.4f bf=%.5f -> %s" % (fx, cx, cy, bf, out))
