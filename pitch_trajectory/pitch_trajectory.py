import cv2
import numpy as np
import sys
sys.path.append('../')
from utils import get_center_of_bbox, measure_distance


class PitchTrajectoryAnalyzer():
    def __init__(self):
        self.trajectory_buffer = []
        self.max_buffer_size = 30
        self.pitch_speed_mph = 0.0

    def analyze_pitch_trajectory(self, ball_tracks, video_frames, frame_rate=30):
        pitch_data = {
            'trajectory_points': [],
            'estimated_speed_mph': [],
            'pitch_type': 'Unknown',
            'release_frame': None,
            'contact_frame': None,
        }

        trajectory_points = []
        for frame_num, ball_frame in enumerate(ball_tracks):
            ball_info = ball_frame.get(1, {})
            if 'bbox' in ball_info:
                center = get_center_of_bbox(ball_info['bbox'])
                trajectory_points.append((frame_num, center))
            else:
                trajectory_points.append((frame_num, None))

        pitch_data['trajectory_points'] = trajectory_points

        speeds = []
        for i in range(1, len(trajectory_points)):
            prev_frame, prev_pos = trajectory_points[i - 1]
            curr_frame, curr_pos = trajectory_points[i]
            if prev_pos is None or curr_pos is None:
                speeds.append(None)
                continue

            pixel_dist = measure_distance(prev_pos, curr_pos)
            # rough pixel-to-meter calibration: ~0.03 m/px at mound distance
            meter_dist = pixel_dist * 0.03
            time_delta = (curr_frame - prev_frame) / frame_rate
            if time_delta > 0:
                speed_ms = meter_dist / time_delta
                speed_mph = speed_ms * 2.237
                speeds.append(round(speed_mph, 1))
            else:
                speeds.append(None)

        valid_speeds = [s for s in speeds if s is not None]
        if valid_speeds:
            self.pitch_speed_mph = np.mean(valid_speeds)

        pitch_data['estimated_speed_mph'] = speeds
        pitch_data['pitch_type'] = self._classify_trajectory(trajectory_points)

        return pitch_data

    def _classify_trajectory(self, trajectory_points):
        valid_points = [p[1] for p in trajectory_points if p[1] is not None]
        if len(valid_points) < 6:
            return 'Unknown'

        ys = [p[1] for p in valid_points]
        xs = [p[0] for p in valid_points]

        vertical_drop = ys[-1] - ys[0]
        horizontal_break = max(xs) - min(xs)

        if horizontal_break < 12 and vertical_drop < 25:
            return 'Fastball'
        elif vertical_drop > 55:
            return 'Curveball'
        elif horizontal_break > 35:
            return 'Slider'
        elif vertical_drop > 35:
            return 'Sinker'
        else:
            return 'Changeup'

    def draw_pitch_info(self, frames, pitch_data):
        output_frames = []

        trajectory_points = pitch_data.get('trajectory_points', [])
        pitch_type = pitch_data.get('pitch_type', 'Unknown')

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            # Draw pitch trail (last N positions)
            trail = []
            for t_frame, t_pos in trajectory_points:
                if t_pos is not None and t_frame <= frame_num:
                    trail.append(t_pos)

            trail = trail[-15:]
            for i in range(1, len(trail)):
                alpha = i / len(trail)
                color = (int(255 * alpha), int(165 * alpha), 0)
                cv2.line(frame, trail[i - 1], trail[i], color, 2)

            # Draw pitch info box
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, frame.shape[0] - 110), (380, frame.shape[0]), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            cv2.putText(frame, f"Pitch Type: {pitch_type}",
                        (10, frame.shape[0] - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(frame, f"Est. Speed: {self.pitch_speed_mph:.1f} mph",
                        (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

            output_frames.append(frame)

        return output_frames
