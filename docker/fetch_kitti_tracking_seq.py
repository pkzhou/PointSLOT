#!/usr/bin/env python3
"""Fetch ONE KITTI tracking training sequence (left/right colour images, labels,
oxts) via HTTP range reads of the official KITTI zips, without downloading the
full 15 GB archives.  Usage: fetch_kitti_tracking_seq.py <seq e.g. 0014> <out_dir>
Produces <out_dir>/image_02/*.png, image_03/*.png, label_02.txt, calib.txt, oxts.txt
and Segmentation/*.png (KITTI MOTS instance masks, whose ids equal the KITTI
tracking track ids; PointSLOT mode 4 reads them)."""
import io, os, sys, time, zipfile, urllib.request
from remotezip import RemoteZip

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
seq, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def retry(fn, tries=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # connection resets from S3 happen on long runs
            if k == tries - 1:
                raise
            print(f"[fetch] retry {k + 1} after: {e}", flush=True)
            time.sleep(3 * (k + 1))

def fetch_dir(zipname, prefix, dst):
    retry(lambda: _fetch_dir(zipname, prefix, dst))

def _fetch_dir(zipname, prefix, dst):
    os.makedirs(dst, exist_ok=True)
    with RemoteZip(BASE + zipname) as z:
        names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".png"))
        todo = [n for n in names if not os.path.exists(os.path.join(dst, os.path.basename(n)))]
        print(f"[fetch] {zipname}:{prefix} {len(names)} files ({len(todo)} to download)", flush=True)
        for n in todo:
            data = z.read(n)
            tmp = os.path.join(dst, os.path.basename(n) + ".part")
            with open(tmp, "wb") as f:
                f.write(data)
            os.rename(tmp, os.path.join(dst, os.path.basename(n)))

def fetch_file(zipname, member, dst):
    if os.path.exists(dst):
        return
    def get():
        with RemoteZip(BASE + zipname) as z:
            return z.read(member)
    data = retry(get)
    with open(dst, "wb") as f:
        f.write(data)
    print(f"[fetch] {zipname}:{member} -> {dst}", flush=True)

fetch_file("data_tracking_label_2.zip", f"training/label_02/{seq}.txt", os.path.join(out, "label_02.txt"))
fetch_file("data_tracking_calib.zip", f"training/calib/{seq}.txt", os.path.join(out, "calib.txt"))
fetch_file("data_tracking_oxts.zip", f"training/oxts/{seq}.txt", os.path.join(out, "oxts.txt"))
fetch_dir("data_tracking_image_2.zip", f"training/image_02/{seq}/", os.path.join(out, "image_02"))
fetch_dir("data_tracking_image_3.zip", f"training/image_03/{seq}/", os.path.join(out, "image_03"))

# KITTI MOTS instance masks (22 MB zip, Voigtlaender et al. CVPR 2019)
MOTS = "https://www.vision.rwth-aachen.de/media/resource_files/instances.zip"
segdir = os.path.join(out, "Segmentation")
if len([f for f in os.listdir(segdir) if f.endswith(".png")] if os.path.isdir(segdir) else []) < len(os.listdir(os.path.join(out, "image_02"))):
    os.makedirs(segdir, exist_ok=True)
    data = retry(lambda: urllib.request.urlopen(MOTS, timeout=120).read())
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.startswith(f"instances/{seq}/") and n.endswith(".png")]
        for n in names:
            with open(os.path.join(segdir, os.path.basename(n)), "wb") as f:
                f.write(z.read(n))
    print(f"[fetch] KITTI MOTS instances/{seq}: {len(names)} masks -> {segdir}", flush=True)
