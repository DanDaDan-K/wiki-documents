---
description: Build a fully local voice-controlled grasping system on the reBot Arm B601-DM with a reSpeaker XVF3800 microphone array, an Orbbec Gemini 2 depth camera, and TensorRT-accelerated perception on the reComputer J4012. Covers the shape-aware grasp routing algorithm, hand-eye calibration, per-class tuning, and troubleshooting from real deployments.
title: Voice-Controlled Multi-Object Grasping on reBot Arm B601-DM
keywords:
  - reBot Arm
  - B601-DM
  - reSpeaker
  - XVF3800
  - Orbbec Gemini 2
  - Voice Control
  - Grasping
  - Jetson
  - TensorRT
  - Physical AI
image: https://media-cdn.seeedstudio.com/media/catalog/product/cache/bb49d3ec4ee05b6f018e93f896b8a25d/1/-/1-e26052001-rebot-arm-b601-dm-bundle-with-jetson-thor.jpg
slug: /rebot_arm_b601_dm_voice_grasping_respeaker
sku: E26051901 | 114993700
last_update:
  date: 08/18/2026
  author: Zafar Khidoyatov
---

# Voice-Controlled Multi-Object Grasping on reBot Arm B601-DM

This tutorial shows how to build a voice-controlled grasping system that runs entirely on-device: you say *"Hey Jarvis, grab the orange"*, and the reBot Arm B601-DM finds the object with a depth camera, chooses a grasp strategy suited to the object's shape, and picks it up. No cloud services are involved — speech recognition, language understanding, and perception all run on a reComputer J4012 (Jetson Orin NX 16GB).

The system was developed and hardened on real hardware over several weeks. The results below are from the deployed system:

| Object | Grasp route | Result | Notes |
| --- | --- | --- | --- |
| Cardboard box (tall) | `side_face` | ✅ | Handles straight-on and moderately angled placements |
| Water bottle (standing) | `cylinder` | ✅ | Opaque bottles only — depth cameras cannot see transparent bodies |
| Banana (lying) | `elongated` | ✅ | Distance-adaptive top-down descent |
| Cup | `side_face` | ✅ | Per-class height floor, spill-safe tilt cap |
| Orange | `round` | ✅ | Adaptive force for soft objects |

End-to-end grasp time is roughly 11 seconds with GPU perception (about 22 seconds on CPU). Object detection runs at 0.15–0.17 s per frame with TensorRT, versus ~1.4 s on CPU.

<!-- IMG_1: hero shot — arm grasping an object on the table, reSpeaker and camera visible -->

## Introduction

Two related wikis cover neighboring ground: [GraspNet Visual Grasping on Jetson with reBot-DM](https://wiki.seeedstudio.com/rebot_arm_b601_dm_graspnet_visual_grasping/) (learning-based grasp pose prediction, web UI driven) and [Voice Control reBot Arm B601 by Nvidia Jetson Thor](https://wiki.seeedstudio.com/voice_control_rebot_arm/) (Whisper + Ollama on Jetson Thor). This tutorial takes a different route: a compact **geometric, shape-aware grasp planner** that classifies each detected object by its point-cloud shape and routes it to a matching grasp strategy. The approach is fast, debuggable line-by-line in the logs, and runs comfortably on an Orin NX alongside a full local voice stack.

The tutorial focuses on how the grasping algorithm works and how to tune it for your own objects. All source code is open:

- [openvoicestream](https://github.com/suharvest/openvoicestream) — the voice agent and the `voice_rebot_arm` application (perception, grasp planning, arm control)
- Open-vocabulary detection model: [yoloe-26s-seg-multi.onnx on Hugging Face](https://huggingface.co/Dan-Da-Dan/yoloe-26s-seg-multi)

## Hardware

| Component | Role |
| --- | --- |
| [reBot Arm B601-DM](https://www.seeedstudio.com/reBot-Arm-B601-DM-Bundle.html) | 6-DoF arm + gripper, force-controlled close |
| [reComputer J4012](https://www.seeedstudio.com/reComputer-J4012-p-5586.html) (Jetson Orin NX 16GB) | Runs the full stack: ASR, LLM, perception, control |
| [reSpeaker XVF3800](https://www.seeedstudio.com/ReSpeaker-XVF3800-4-Mic-Array-With-XIAO-ESP32S3-p-6489.html) | 4-mic array with on-chip echo cancellation and beamforming |
| Orbbec Gemini 2 | RGB-D camera, mounted on the wrist (eye-in-hand) |
| USB speaker | Voice feedback |

Connections: the arm connects to the Jetson over USB serial (`/dev/ttyACM0`), the camera and reSpeaker over USB 3.0. The camera is mounted on the wrist looking roughly 20° downward from the tool axis — the scan poses account for this tilt.

<!-- IMG_2: hardware wiring photo — Jetson, arm base, reSpeaker, camera mount -->

:::note eye-in-hand blind zone
The wrist-mounted Gemini 2 cannot resolve objects closer than ~30–35 cm. The practical workspace for grasping is the mid-range band around 40–55 cm in front of the arm base.
:::

## System Architecture

<!-- IMG_3: pipeline diagram — wake word → ASR → LLM intent → detection → point cloud → shape descriptor → grasp route → IK/execution -->

A spoken command flows through the system like this:

1. **Wake word + ASR** — the reSpeaker's DSP output feeds a local speech-recognition model; "Hey Jarvis, grab the cup" becomes text.
2. **Intent resolution** — a local LLM maps the utterance onto a tool call with the target object class, resolved against the detection catalog (so "grab the kombucha" can map to "water bottle" if that is the nearest catalog entry).
3. **Scan + detection** — the arm moves through scan poses; each RGB frame goes through an open-vocabulary YOLOE segmentation model (ONNX, TensorRT-accelerated). The class vocabulary is baked at export time, so you can re-export for your own objects.
4. **Shape analysis** — the segmentation mask is combined with the aligned depth frame into a metric point cloud; a PCA-based shape descriptor classifies the object's geometry.
5. **Grasp routing** — the planner picks a strategy (`side_face`, `cylinder`, `elongated`, `round`, …), producing a 6-DoF grasp pose plus jaw width.
6. **Execution** — pre-grasp, approach, force-controlled close, lift, carry home. Every stage validates against the arm's inverse kinematics before moving; an unreachable pose produces a spoken decline instead of a bad motion.

The whole stack ships as a Docker Compose project (speech, LLM, agent, and arm containers) — if you want a turnkey install, follow the deployment instructions in the [openvoicestream repository](https://github.com/suharvest/openvoicestream) and return here for the algorithm and tuning sections. To build the GPU-enabled arm image on Jetson, drop the Jetson `onnxruntime-gpu` wheel into `agent/wheels/` and build with `--build-arg REQUIRE_GPU=1` — the build fails loudly if TensorRT support did not make it into the image, instead of silently falling back to CPU perception.

## How the Grasp Planner Works

This section is the core of the tutorial. The planner lives in the `voice_rebot_arm` app's `perception/` module (`ordinary_grasp.py`, `grasp_geometry.py`) and the orchestration in `grasp_service.py`.

### From mask to point cloud

The segmentation mask is eroded (to drop boundary bleed), back-projected through the camera intrinsics with the depth frame, and cleaned with a depth band-pass around the median object depth. One detail matters a lot for small objects: the band width is **scaled to the object's own bounding-box diagonal** (clamped to 0.04–0.12 m). A fixed ±12 cm band works for boxes but reaches past a 6 cm orange into the table and neighboring objects — with the adaptive band, the descriptor numbers below become stable frame-to-frame.

Multiple frames are captured and the grasp candidates are **median-aggregated component-wise across at least 3 frames**. Per-frame depth jitter of a few millimeters is enough to turn a reliable grasp into an intermittent one; the median makes the same placement produce the same grasp every attempt.

### The shape descriptor

A PCA over the cleaned point cloud yields eigenvalues λ1 ≥ λ2 ≥ λ3 and eigenvectors (the object's principal axes). From these the planner computes:

| Field | Meaning | Typical values |
| --- | --- | --- |
| `elongation` = λ1/λ2 | rod-likeness | bottle 7–9, banana ≥ 2.6, orange ≈ 1.2 |
| `planarity` = λ3/Σλ | flatness | orange cap 0.036–0.040 |
| `spine_bend` | straightness of the major-axis spine | straight rod ~0, banana large |
| `extent_major/mid/minor` | metric 5–95% extents along each axis | bottle 0.155/0.054/0.025 m |
| `top_align` | alignment of the major axis with gravity | standing bottle ≈ 1, lying ≈ 0 |

### Route selection

Grasp planning is a waterfall with the descriptor as the arbiter:

1. **Planar face fits first** — RANSAC tries to fit a top face and side faces. Boxes have faces; a clean side-face fit produces a `side_face` grasp across the box, and this same route also handles cups (short, locally flat sides).
2. **Descriptor routes** — if the object has no usable faces, the descriptor routes it: `cylinder` (high elongation, straight spine), `elongated` (high elongation, curved — banana), `round` (low elongation — orange), each gripping across the **narrow cross-section** (minor axis), which is orientation-agnostic: it works whether the object stands or lies.
3. **Decline beats a bad dive** — if no route produces a reachable, plausible pose, the arm says so ("I couldn't grasp the cup") instead of attempting a grasp into the table. Several guards enforce this: a universal TCP height floor, per-class side-grasp floors, and a jaw-width sanity check.

An escape hatch handles the case where both worlds meet: a **standing bottle** trips the "tall object" guards meant for boxes and would be misrouted to a table-level side grasp. The discriminator is the top face: a box has a RANSAC-fittable top plane, a bottle does not. `top is None` plus high elongation routes the object to the descriptor path before the box guards fire.

### Standing vs. lying, and the approach vector

The single most instructive bug class in this project was the **approach vector**. The naive approach direction — straight along the camera ray — inherits the camera's downward tilt. That is correct for objects lying flat (camera ray ≈ top-down onto the body) but drives the gripper into the table for standing objects.

The fix is a standing gate: `standing = |major_axis · up| ≥ 0.7`.

- **Standing rods** (bottle upright): the approach is flattened into the horizontal plane — grip the side, level. The grasp height is pinned to a fraction of the object's height (`REBOT_STAND_HEIGHT_FRAC`, default 0.45) so the gripper lands mid-body rather than on the base taper.
- **Lying rods** (banana): a top-down descent, with the descent angle chosen by distance — steeper close to the base (where the arm's IK envelope allows near-vertical), shallower far out. The insertion depth's vertical component is compensated so the fingers land mid-body instead of overshooting a 2 cm object into the table.
- **Round objects**: horizontal approach at the equator; the wrist roll is forced to match the `side_face` convention (`roll = 0`). One diagnostic worth remembering: a roll/pitch/yaw in the logs suspiciously close to π/2 (1.571) almost always means a swapped basis vector in the pose construction, not sensor noise.

### Force-controlled close

The gripper close is force-controlled — the commanded jaw width does not determine clamp strength. By default an **adaptive ramp** increases force until the jaw stops creeping, which is right for soft objects (an orange at 0.35 ceiling is held without bruising). But a rigid object never compresses, so the ramp settles at its starting force — a baby grip that drops the object during carry. Rigid classes are therefore listed in `REBOT_FORCE_FIXED_CLASSES` and closed at a fixed force (boxes, bottles). This split — adaptive for compliant, fixed for rigid — is the difference between "grasped" and "held all the way home".

## Hand-Eye Calibration

The camera-to-gripper transform is calibrated with a printed ArUco GridBoard (5×7, DICT_4X4_50) laid flat on the table while the arm captures board observations from a spread of poses, then solved with the PARK method. Two hard-won practical notes:

- **Measure the printed marker size with calipers.** The board was *nominally* 30 mm; the print measured **28.5 mm**. That 5.6% scale error produced a systematic ~11 mm grasp offset at 20 cm working distance — enough to intermittently miss a narrow box, and small enough to be misdiagnosed for weeks as "the arm being a bit off". After correcting the measured size, the calibration residual came down to 4.7 mm mean / 9.9 mm max, and a compensating hand-tuned forward offset that had crept into the config could be deleted.
- If your grasps land with a **constant few-millimeter offset that scales with distance**, suspect the calibration scale before touching any grasp-code knob.

## Run It

Place an opaque object 40–55 cm in front of the arm, then speak:

> "Hey Jarvis, grab the orange."

Watch the grasp decision in the agent log:

```bash
docker logs voice-rebot-arm --since 5m 2>&1 | grep -iE "SHAPEDBG|GDBG|grasp result|num_detections|method="
```

You should see the shape descriptor and the routed grasp:

```
SHAPEDBG elong=1.18 planar=0.038 round=0.85 spine=0.02 extents(maj/mid/min)=0.062/0.055/0.048 top_align=0.93 npts=1240
GDBG method=round grasp6d=[0.5105 -0.0002 0.0780 0.000 0.000 0.012] jaw=0.065 conf=0.82 open=0.090
grasp result: success: True, lifted: True, holding: True
```

<!-- VERIFY: replace with a freshly captured log excerpt from the arm before submitting -->

At startup, confirm perception is actually on the GPU — ONNX Runtime silently drops failing providers, so check the session log line rather than assuming:

```
session create requested providers ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

<!-- IMG_4: grasp sequence photo strip or dashboard screenshot -->

### Detecting your own objects

The detection vocabulary is baked into the ONNX export. YOLOE is open-vocabulary, so adding a class is a re-export, not a retrain:

```bash
python tools/export_yoloe_seg_model.py \
  --weights yoloe-26s-seg.pt \
  --classes box "cardboard box" "yellow banana" orange "water bottle" cup \
  --out yoloe-26s-seg-multi.onnx
```

Point `REBOT_GRASP_MODEL` at the new file. Choose class phrases the way a person would describe the object ("brown box", "yellow banana") — synonyms materially improve recall.

## Tuning Guide

Every knob below is an environment variable read by the arm container. Tune one at a time and watch the `GDBG` line.

| Symptom | Knob | Guidance |
| --- | --- | --- |
| Fingertips push the box instead of enclosing it | `REBOT_GRASP_OPEN_DIST` | Open to mechanical max (0.09) on approach so tips clear the object and only contact on close |
| Grabs only the tips of the object / pushes it away | `REBOT_SIDE_INSERT` | Deeper side insertion seats the object in the jaw; raise if tips, lower if it pushes |
| Rigid object slips out during carry | `REBOT_FORCE_FIXED_CLASSES`, `REBOT_GRASP_FORCE_<CLASS>` | Move the class off the adaptive ramp to a fixed close force |
| Object not detected although visible | `REBOT_GRASP_CONF` | Lower the confidence floor (we run 0.06 for marginal classes); watch for false positives |
| Gripper scrapes the table on low objects | `REBOT_Z_FLOOR_M`, `REBOT_SIDE_ZMIN_BY_CLASS` | Universal TCP floor plus per-class side-grasp floors (e.g. cup 0.055) |
| Standing object gripped too low on the base taper | `REBOT_STAND_HEIGHT_FRAC` | Fraction of object height for the grasp point (default 0.45) |
| Liquid container tilted during grasp | `REBOT_SPILL_SAFE_CLASSES`, `REBOT_SPILL_MAX_TILT` | Cap the reach-vs-level trade for cups/bottles (≈8°); beyond the cap the arm declines and asks you to move the object closer |
| Fingers land above/below mid-body on approach | `REBOT_GRASP_INSERT` | TCP advance past the grasp point; note the vertical component on tilted approaches affects small objects strongly |

## Resources

- [openvoicestream — source code](https://github.com/suharvest/openvoicestream)
- [reBot Arm B601-DM product page](https://www.seeedstudio.com/reBot-Arm-B601-DM-Bundle.html)
- [reBot-DevArm — open hardware files](https://github.com/Seeed-Projects/reBot-DevArm)
- [reSpeaker XVF3800 wiki](https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/)
- [GraspNet Visual Grasping on Jetson with reBot-DM](https://wiki.seeedstudio.com/rebot_arm_b601_dm_graspnet_visual_grasping/)
- [Voice Control reBot Arm B601 by Nvidia Jetson Thor](https://wiki.seeedstudio.com/voice_control_rebot_arm/)

## Tech Support & Product Discussion

Thank you for choosing our products! We are here to provide you with different support to ensure that your experience with our products is as smooth as possible. We offer several communication channels to cater to different preferences and needs.

<div class="button_tech_support_container">
<a href="https://forum.seeedstudio.com/" class="button_forum"></a>
<a href="https://www.seeedstudio.com/contacts" class="button_email"></a>
</div>

<div class="button_tech_support_container">
<a href="https://discord.gg/eWkprNDMU7" class="button_discord"></a>
<a href="https://github.com/Seeed-Studio/wiki-documents/discussions/69" class="button_discussion"></a>
</div>
