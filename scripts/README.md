# Scripts

- `build/build_v038_gmr_motions.py`: use the external GMR environment and its automatic calibration helpers to generate exactly two small V038 reference clips.
- `eval/check_v038_pipeline.py`: check finite zero/random simulation and numerical sensor/reward agreement with the differentiable path.
- `train/run_v038.sh`: start the recorded two-clip experiment, with stdout and checkpoints inside its run.

The package also exposes `src/supermimic/scripts/record_reference.py` for kinematic
reference videos and local `play.py --checkpoint-file ... --motion-file ...` playback.
