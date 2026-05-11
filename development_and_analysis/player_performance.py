import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import sys
sys.path.append('../')
from utils import measure_distance


def load_tracks(stub_path='../stubs/track_stubs.pkl'):
    if not os.path.exists(stub_path):
        raise FileNotFoundError(f"Stub file not found: {stub_path}")
    with open(stub_path, 'rb') as f:
        return pickle.load(f)


def compute_player_distances(tracks):
    records = []
    player_tracks = tracks.get('players', [])
    num_frames = len(player_tracks)

    total_distance = {}

    for frame_num in range(1, num_frames):
        prev_frame = player_tracks[frame_num - 1]
        curr_frame = player_tracks[frame_num]

        for player_id in curr_frame:
            if player_id not in prev_frame:
                continue

            prev_pos = prev_frame[player_id].get('position_transformed')
            curr_pos = curr_frame[player_id].get('position_transformed')

            if prev_pos is None or curr_pos is None:
                continue

            dist = measure_distance(prev_pos, curr_pos)
            total_distance[player_id] = total_distance.get(player_id, 0) + dist

    for player_id, dist in total_distance.items():
        records.append({
            'player_id': player_id,
            'total_distance_m': round(dist, 2),
        })

    return pd.DataFrame(records).sort_values('total_distance_m', ascending=False).reset_index(drop=True)


def compute_player_speeds(tracks, frame_rate=30):
    player_tracks = tracks.get('players', [])
    num_frames = len(player_tracks)

    speed_records = {}

    for frame_num in range(1, num_frames):
        prev_frame = player_tracks[frame_num - 1]
        curr_frame = player_tracks[frame_num]

        for player_id in curr_frame:
            if player_id not in prev_frame:
                continue

            prev_pos = prev_frame[player_id].get('position_transformed')
            curr_pos = curr_frame[player_id].get('position_transformed')

            if prev_pos is None or curr_pos is None:
                continue

            dist = measure_distance(prev_pos, curr_pos)
            speed_ms = dist * frame_rate
            speed_kmh = speed_ms * 3.6

            if player_id not in speed_records:
                speed_records[player_id] = []
            speed_records[player_id].append(speed_kmh)

    results = []
    for player_id, speeds in speed_records.items():
        results.append({
            'player_id': player_id,
            'avg_speed_kmh': round(np.mean(speeds), 2),
            'max_speed_kmh': round(np.max(speeds), 2),
            'frames_active': len(speeds),
        })

    return pd.DataFrame(results).sort_values('max_speed_kmh', ascending=False).reset_index(drop=True)


def plot_distance_bar(distance_df, output_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(distance_df['player_id'].astype(str), distance_df['total_distance_m'], color='steelblue')
    ax.set_xlabel('Player ID')
    ax.set_ylabel('Total Distance (m)')
    ax.set_title('Total Distance Covered per Player')
    plt.xticks(rotation=45)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
    else:
        plt.show()


def plot_speed_histogram(speed_df, output_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(speed_df['max_speed_kmh'], bins=15, color='tomato', edgecolor='black')
    ax.set_xlabel('Max Speed (km/h)')
    ax.set_ylabel('Number of Players')
    ax.set_title('Distribution of Maximum Player Speeds')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
    else:
        plt.show()


if __name__ == '__main__':
    tracks = load_tracks()

    distance_df = compute_player_distances(tracks)
    speed_df = compute_player_speeds(tracks)

    print("=== Player Distances ===")
    print(distance_df.to_string(index=False))

    print("\n=== Player Speeds ===")
    print(speed_df.to_string(index=False))

    plot_distance_bar(distance_df, output_path='../output_videos/player_distances.png')
    plot_speed_histogram(speed_df, output_path='../output_videos/player_speeds.png')
