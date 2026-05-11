from utils import read_video, save_video
from player_tracker import Tracker
import cv2
import numpy as np
from team_assigner import TeamAssigner
from pitch_detector import PitchDetector
from camera_movement_estimator import CameraMovementEstimator
from field_transformer import FieldTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from pitch_trajectory import PitchTrajectoryAnalyzer


def main():
    # Read Video
    video_frames = read_video('input_videos/baseball_game.mp4')

    # Initialize Tracker
    tracker = Tracker('models/best.pt')

    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=True,
                                       stub_path='stubs/track_stubs.pkl')
    # Get object positions
    tracker.add_position_to_tracks(tracks)

    # Camera movement estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames,
                                                                               read_from_stub=True,
                                                                               stub_path='stubs/camera_movement_stub.pkl')
    camera_movement_estimator.add_adjust_positions_to_tracks(tracks, camera_movement_per_frame)

    # Field Transformer
    field_transformer = FieldTransformer()
    field_transformer.add_transformed_position_to_tracks(tracks)

    # Interpolate Ball (pitch) positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Speed and distance estimator
    speed_and_distance_estimator = SpeedAndDistance_Estimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    # Pitch trajectory analysis
    pitch_analyzer = PitchTrajectoryAnalyzer()
    pitch_data = pitch_analyzer.analyze_pitch_trajectory(tracks["ball"], video_frames)

    # Assign Player Teams
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0],
                                    tracks['players'][0])

    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # Detect pitch and assign to pitcher
    pitch_detector = PitchDetector()
    pitcher_ball_control = []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num].get(1, {}).get('bbox', None)
        if ball_bbox is not None:
            assigned_pitcher = pitch_detector.assign_ball_to_pitcher(player_track, ball_bbox)
            if assigned_pitcher != -1:
                tracks['players'][frame_num][assigned_pitcher]['has_ball'] = True
                pitcher_ball_control.append(tracks['players'][frame_num][assigned_pitcher]['team'])
            else:
                pitcher_ball_control.append(pitcher_ball_control[-1] if pitcher_ball_control else 1)
        else:
            pitcher_ball_control.append(pitcher_ball_control[-1] if pitcher_ball_control else 1)
    pitcher_ball_control = np.array(pitcher_ball_control)

    # Draw output
    output_video_frames = tracker.draw_annotations(video_frames, tracks, pitcher_ball_control)

    ## Draw Camera movement
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)

    ## Draw Speed and Distance
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)

    ## Draw pitch trajectory overlay
    output_video_frames = pitch_analyzer.draw_pitch_info(output_video_frames, pitch_data)

    # Save video
    save_video(output_video_frames, 'output_videos/output_video.avi')


if __name__ == '__main__':
    main()
