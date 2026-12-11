---
venue: RAL
year: 2023
repo: pkzhou__PointSLOT
url: https://github.com/pkzhou/PointSLOT
commit: 781d6a4
paper: "PointSLOT: Real-Time Simultaneous Localization and Object Tracking for Dynamic Environment"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/fetch_kitti_tracking_seq.py, docker/make_yaml.py, docker/eval_kitti.py
base_image: nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04
gpu_required: "no"
data: downloaded KITTI tracking training seq 0014 (stereo images, labels, calib, oxts; ~80 MB via ranged zip reads) + KITTI MOTS instance masks (22 MB zip)
demo: stereo_kitti in SLOT.MODE 4 (GT boxes/ids + MOTS masks) on KITTI tracking 0014, headless; ego ATE vs oxts GT and object 3D position error vs labels
run_command: docker build -t osrr/pkzhou__pointslot:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/pkzhou__pointslot:demo
result: partial
result_detail: "KITTI tracking 0014: 106/106 frames, 43-49 ms/frame, ATE 0.19 m over 49.5 m, 446 object estimates (median 3D err 0.75-0.85 m); seq 0000: 154/154 frames, ATE 1.37 m over 69.4 m, 243 object estimates (median err 0.46 m); PASS"
fixes: OpenCV 3.4.16+contrib tracking built from source; TensorRT 8.4.1 from CUDA apt repo (8.4.0.6 unavailable); libtorch 1.11 cu113 downloaded; Eigen symlinked into hard-coded /usr/local/include; repo placed at hard-coded /home/zpk/SLOT/ORB_SLAM2; -DEIGEN_MAX_STATIC_ALIGN_BYTES=16 to fix AVX alignment segfault; undocumented KITTI MOTS masks (Segmentation/) fetched; headless yaml generated from calib (Viewer off)
image_size: 14.7 GB
build_minutes: 25
work_minutes: 95
date: "2026-12-12"
---

## Summary

PointSLOT is a stereo SLOT system (simultaneous localization and object tracking) built on
ORB-SLAM2. It now builds in Docker together with all its declared dependencies: OpenCV 3.4 +
contrib, Pangolin, libtorch 1.11 cu113 and TensorRT 8.4. It runs headless on real KITTI tracking
sequences in the mode the README recommends for testing (`SLOT.MODE 4`). In that mode the KITTI
GT 2D boxes and track ids replace the YOLOv5/DeepSORT front end, and everything else is the
paper's pipeline: stereo ORB ego-localization, object motion probabilities, the camera-centric
object state and the object BA. On seq 0014 all 106 frames were tracked at about 45 ms/frame.
Against the oxts ground truth the ATE is 0.19 m over a 49.5 m path, and the per-frame object 3D
positions have a median error of 0.75-0.85 m against the labels. Seq 0000 also passes: 154/154
frames, ATE 1.37 m over 69 m, median object error 0.46 m.

Three things were needed beyond the README:
- An undocumented input: per-frame KITTI MOTS instance masks in `<seq>/Segmentation/`.
- An Eigen alignment compile flag. Without it the program segfaults on AVX hosts.
- Hard-coded paths (`/home/zpk/SLOT/ORB_SLAM2`, `/usr/local/include` for Eigen). These are
  handled by where the Dockerfile places the repo and by symlinks.

## Repository

- ORB-SLAM2 fork (`src/`, `include/`, `Thirdparty/DBoW2`, `Thirdparty/g2o`). The additions are
  `MapObject*`, `ObjectKeyFrame`, `ObjectLocalMapping`, `g2o_Object`, `DetectionObject`,
  `YOLOdetector` (libtorch) and `deepsort/` (TensorRT).
- Single executable `Examples/Stereo/stereo_kitti <voc> <yaml> <seq_dir> Kitti_Tracking 0.1`.
- Bundled: `Vocabulary/ORBvoc.bin`, KITTI yamls, and three DeepSORT TensorRT engines in
  `weights/`. Not bundled: libtorch, TensorRT, YOLOv5 torchscript weights, and any data.
- No Docker files and no ROS.

## Steps

1. **Reading the code.** Mode 4 (`Tracking.cc`) reads `<seq>/ObjectTracking.txt` (the KITTI
   `label_02` format) and `<seq>/0011.txt` (poses, read into `OfflineFramePoses`, never used).
   `stereo_kitti.cc` reads `image_02/` and `image_03/` and writes `CameraTrajectory.txt` plus
   per-frame object files to the hard-coded `/home/zpk/SLOT/ORB_SLAM2/test_tracking/`.
   - The yamls have `Viewer.UseViewer: 1`. `docker/make_yaml.py` generates a yaml from the
     sequence calib (P2/P3, giving fx/cx/cy/bf) using `Examples/Stereo/0014-0017.yaml` as
     template, with the viewer off. For 0014 the computed values match the upstream yaml exactly.
2. **Data.** The KITTI tracking image zips are 15 GB each. `docker/fetch_kitti_tracking_seq.py`
   uses `remotezip` (HTTP range reads; S3 supports them) to pull only one sequence's
   `image_02`/`image_03`, label, calib and oxts, which is about 80 MB for 0014. S3 reset the
   connection once mid-sequence (`ConnectionResetError(104)`), so I added retries. A first
   fresh-folder run failed because the output folder wasn't created; I added `os.makedirs`.
3. **Dockerfile.**
   - Base `nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04`, matching the README's "libtorch
     1.11.0 + cuda11.3".
   - TensorRT 8.4.0.6 is no longer in the apt repo, so I installed `libnvinfer*/libnvonnxparsers*
     8.4.1-1+cuda11.6` from the CUDA apt repo.
   - OpenCV 3.4.16 + contrib built from source. `cv::TrackerCSRT` needs >= 3.4.1 with contrib,
     and the `CV_LOAD_IMAGE_*` macros rule out OpenCV 4.
   - Pangolin v0.6.
   - libtorch 1.11.0+cu113 (cxx11 ABI), symlinked into `./libtorch`.
   - Eigen symlinked into `/usr/local/include`, because the CMakeLists hard-codes it.
   - The repo is copied to `/home/zpk/SLOT/ORB_SLAM2` so that the hard-coded weight and output
     paths resolve.
   - First build failure: `opencv/cv.h:65: fatal error: opencv2/photo/photo_c.h` (my OpenCV
     `BUILD_LIST` was too narrow). I added photo, objdetect, xfeatures2d and the other modules
     it pulls in.
4. **First run: segfault in `Frame::AssignFeatures` on frame 0 (gdb).** `mMaskImg` comes from
   `ReadKittiSegmentationImage(<seq>/Segmentation/%06d.png)`. That is a 16-bit KITTI MOTS
   instance PNG (`1000+id` = car, `10000` = ignore), which neither the README nor the code
   comments mention. KITTI MOTS `instances.zip` (22 MB, RWTH) has these for all 21 training
   sequences. I checked that the MOTS instance ids equal the KITTI tracking track ids: the mask
   bboxes coincide with the label bboxes of the same id. The fetcher now extracts
   `instances/<seq>/` into `Segmentation/`.
5. **Second run: segfault in `std::map<int,g2o::ObjectState>::operator[]` from
   `MapObject::SetInFrameObjState` (gdb).** `-march=native` turns on AVX, so Eigen requires
   32-byte alignment for `SE3Quat` and `Vector3d`. Those objects live in `std::map` nodes
   allocated by `std::allocator`, which only guarantees 16 bytes. The upstream header has the
   `aligned_allocator` variant commented out. Fix: build DBoW2, g2o and PointSLOT with
   `-DCMAKE_CXX_FLAGS=-DEIGEN_MAX_STATIC_ALIGN_BYTES=16`, set in the Dockerfile with no source
   edits.
6. **Third run: PASS.** After that I ran seq 0000 from an empty data folder (full download
   path), also PASS.
7. **Online mode 3 (GPU) check.** Loading the shipped DeepSORT engines with `trtexec` (TRT 8.4.1)
   on the RTX 3090 fails:
   - `deepsort8*.engine`: `expecting library version 8.4.1.5 got 8.4.0.6, please rebuild`.
   - `deepsort.engine`: `Version tag does not match ... Serialized Engine Version: 89`.

   The ONNX that the engines were built from and the YOLOv5 torchscript weights are not in the
   repo, so mode 3 was not attempted further.

## Result

Default run (seq 0014, final image):
```
[demo] running stereo_kitti on 106 stereo frames (SLOT.MODE 4)
Images in the sequence: 106
New map created with 384 static points   and   0   dynamic points
median tracking time: 0.0403538
mean tracking time: 0.0432891
[demo] stereo_kitti exit code 0, wall time 6.3 s
[demo] CameraTrajectory.txt: 106 poses
{
 "frames_gt": 106,
 "frames_est": 106,
 "ate_rmse_m": 0.18604874349271708,
 "gt_path_m": 49.49080329524022,
 "est_path_m": 50.35785032381254,
 "rpe_trans_rmse_m_1fr": 0.032186169651106926,
 "rpe_trans_rmse_m_10fr": 0.17265328326691026,
 "object_files": 106,
 "frames_with_tracked_objects": 102,
 "object_estimates": 446,
 "object_estimates_matched_to_gt": 446,
 "object_pos_err_median_m": 0.7479047307179651,
 "object_pos_err_mean_m": 4.738700397541744,
 "object_pos_err_lt1m_frac": 0.5986547085201793
}
[demo] RESULT: PASS (seq 0014: 106/106 frames tracked, ATE/objects in /data/pointslot_out/0014/eval.json)
```
Seq 0000 (`-e SEQ=0000`, fresh download):
```
median tracking time: 0.0368245
[demo] CameraTrajectory.txt: 154 poses
 "ate_rmse_m": 1.3673733272362838, "gt_path_m": 69.38976223606025, "est_path_m": 73.25811231367504,
 "object_estimates": 243, "object_pos_err_median_m": 0.4595695781271863, "object_pos_err_lt1m_frac": 0.7736625514403292
[demo] RESULT: PASS (seq 0000: 154/154 frames tracked, ...)
```
Object output sample (`test_tracking/000050.txt`, KITTI object format, location in the camera frame):
`Car 0 0 1.38153 0 169 110 277 1.5 1.58929 3.60351 -10.1591 1.4916 12.0924 0.739798 1`

PASS criteria in `run_demo.sh`:
- exit code 0;
- one pose per frame;
- ATE < 5 % of the GT path + 0.5 m;
- at least one object estimate matched to GT.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/pkzhou__PointSLOT.git
cd pkzhou__PointSLOT
docker build --progress=plain -t osrr/pkzhou__pointslot:demo .
mkdir -p <data>
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/pkzhou__pointslot:demo
# another KITTI tracking training sequence (0000-0020):
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -e SEQ=0000 -v <data>:/data osrr/pkzhou__pointslot:demo
```
Outputs go to `<data>/pointslot_out/<seq>/`: `CameraTrajectory.txt`, `test_tracking/`,
`eval.json`, `stereo_kitti.log` and `settings.yaml`. The downloaded data is cached in
`<data>/kitti_tracking/<seq>/`.

## Limitations / notes

- **Only the offline-detection mode (4) was run.** It uses GT boxes and ids plus KITTI MOTS
  masks. This is the mode the README recommends for quick testing, and one of the two modes the
  paper evaluated on KITTI tracking. The online mode 3 (YOLOv5 via libtorch + DeepSORT via
  TensorRT) compiles and links, but it can't run as shipped:
  - the YOLOv5 torchscript weights (`yolov5m6.torchscript`) are not in the repo;
  - the DeepSORT engines are serialized for TRT 8.4.0.6 (an EA build behind NVIDIA's developer
    login) and fail to deserialize on 8.4.1;
  - the source ONNX is not provided.

  So mode 4 doesn't use the GPU, and the demo runs CPU-only.
- **The masks were inferred, not documented.** The need for `<seq>/Segmentation/` masks and
  their source (KITTI MOTS) come from reading the code, not from the authors' docs. The ids match
  the KITTI tracking ids (checked on seq 0014).
- **Not compared with the paper's numbers.** The paper's tables (object/ego errors per
  sequence) were not reproduced number-for-number. The demo reports its own metrics: ATE against
  oxts-derived GT poses with rigid SE3 alignment (stereo, no scale), and the object 3D position
  error against the label locations, matched by 2D box. Mean object errors are inflated by a few
  far or partly visible cars; the median is more representative.
- **Run-to-run variation.** Results vary slightly between runs because of the threaded mapping
  (e.g. ATE on 0014 was 0.186-0.197 m across 3 runs).
- **The image is not portable.** It is compiled with the upstream `-march=native`, so it should
  be rebuilt on the target CPU. The Eigen alignment cap is needed for any AVX host.
- **Image size.** 14.7 GB, mostly CUDA/cuDNN devel and libtorch with its bundled CUDA libraries.

**Result note (reviewer):** recorded as *partial*, not *success*: the offline-detection mode (ground-truth boxes and MOTS masks) runs on two KITTI tracking sequences with plausible ego and object errors, but the online detection mode cannot run as shipped (missing YOLOv5 weights, TensorRT engines tied to an EA build), and the paper's per-sequence tables were not compared.
