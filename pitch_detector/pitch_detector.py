import sys
sys.path.append('../')
from utils import get_center_of_bbox, measure_distance


class PitchDetector():
    def __init__(self):
        self.max_pitcher_ball_distance = 80
        self.pitch_velocity_history = []
        self.pitch_type_labels = {
            0: 'Fastball',
            1: 'Curveball',
            2: 'Slider',
            3: 'Changeup',
            4: 'Sinker',
        }

    def assign_ball_to_pitcher(self, players, ball_bbox):
        ball_position = get_center_of_bbox(ball_bbox)

        minimum_distance = 99999
        assigned_pitcher = -1

        for player_id, player in players.items():
            player_bbox = player['bbox']

            distance_left = measure_distance((player_bbox[0], player_bbox[-1]), ball_position)
            distance_right = measure_distance((player_bbox[2], player_bbox[-1]), ball_position)
            distance = min(distance_left, distance_right)

            if distance < self.max_pitcher_ball_distance:
                if distance < minimum_distance:
                    minimum_distance = distance
                    assigned_pitcher = player_id

        return assigned_pitcher

    def estimate_pitch_velocity(self, ball_positions, frame_rate=30):
        velocities = []
        for i in range(1, len(ball_positions)):
            prev = ball_positions[i - 1].get(1, {}).get('bbox')
            curr = ball_positions[i].get(1, {}).get('bbox')

            if prev is None or curr is None:
                velocities.append(None)
                continue

            prev_center = get_center_of_bbox(prev)
            curr_center = get_center_of_bbox(curr)

            pixel_distance = measure_distance(prev_center, curr_center)
            velocity_px_per_frame = pixel_distance * frame_rate
            velocities.append(velocity_px_per_frame)

        self.pitch_velocity_history = velocities
        return velocities

    def classify_pitch_type(self, trajectory_points):
        if len(trajectory_points) < 5:
            return 'Unknown'

        xs = [p[0] for p in trajectory_points if p is not None]
        ys = [p[1] for p in trajectory_points if p is not None]

        if len(xs) < 3:
            return 'Unknown'

        vertical_drop = ys[-1] - ys[0] if len(ys) > 1 else 0
        horizontal_break = max(xs) - min(xs) if len(xs) > 1 else 0

        if horizontal_break < 10 and vertical_drop < 30:
            return 'Fastball'
        elif vertical_drop > 60:
            return 'Curveball'
        elif horizontal_break > 40:
            return 'Slider'
        elif vertical_drop > 40:
            return 'Sinker'
        else:
            return 'Changeup'
