# Baseball Analysis Project

## Introduction
This project applies computer vision and machine learning to analyze baseball broadcast footage. It automatically detects and tracks players, umpires, and the ball frame-by-frame, then extracts a range of analytical metrics — including player movement speed, field coverage, team possession, and pitch characteristics.

The pipeline estimates real-world distances by transforming pixel coordinates into field coordinates using perspective mapping calibrated to standard MLB diamond dimensions. Camera movement between frames is compensated using optical flow so that player displacement measurements remain accurate even during panning shots.

A dedicated pitch analysis module tracks the ball trajectory across frames, estimates pitch velocity in mph, and classifies the pitch type (Fastball, Curveball, Slider, Sinker, Changeup) based on the shape of the detected trajectory. Team assignment is handled by clustering uniform colors with KMeans segmentation.

![Screenshot](output_videos/pitcheranalyz.png)

## Pipeline Overview
1. Read input video and run YOLO detection on every frame
2. Track detected objects (players, umpires, ball) using ByteTrack
3. Compensate for camera pan using Lucas-Kanade optical flow
4. Apply perspective transform to convert pixel positions to field meters
5. Calculate per-player speed and total distance covered
6. Assign players to teams via KMeans uniform color clustering
7. Analyze ball trajectory — velocity estimation and pitch type classification
8. Render annotated output video with all overlays

## Modules
| Module | Description |
|---|---|
| `player_tracker` | YOLO-based detection and ByteTrack object tracking |
| `camera_movement_estimator` | Optical flow camera stabilization |
| `field_transformer` | Perspective mapping to real-world diamond coordinates |
| `team_assigner` | KMeans uniform color clustering for team separation |
| `pitch_detector` | Ball-to-pitcher assignment and pitch type classification |
| `pitch_trajectory` | Trajectory trail rendering and mph speed overlay |
| `speed_and_distance_estimator` | Per-player speed and total distance metrics |
| `development_and_analysis` | Jupyter notebooks and analysis scripts |

## Requirements
- Python 3.x
- ultralytics
- supervision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- scikit-learn
