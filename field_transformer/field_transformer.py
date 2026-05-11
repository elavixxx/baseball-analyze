import numpy as np
import cv2


class FieldTransformer():
    def __init__(self):
        # Standard MLB baseball diamond: 90ft between bases = ~27.43m
        # Pitcher's mound is 60.5ft from home plate = ~18.44m
        field_width = 27.43   # meters (base path)
        field_depth = 27.43

        self.pixel_vertices = np.array([
            [95, 980],
            [210, 310],
            [860, 295],
            [1580, 960]
        ])

        self.target_vertices = np.array([
            [0, field_width],
            [0, 0],
            [field_depth, 0],
            [field_depth, field_width]
        ])

        self.pixel_vertices = self.pixel_vertices.astype(np.float32)
        self.target_vertices = self.target_vertices.astype(np.float32)

        self.perspective_transformer = cv2.getPerspectiveTransform(
            self.pixel_vertices, self.target_vertices
        )

    def transform_point(self, point):
        p = (int(point[0]), int(point[1]))
        is_inside = cv2.pointPolygonTest(self.pixel_vertices, p, False) >= 0
        if not is_inside:
            return None

        reshaped_point = point.reshape(-1, 1, 2).astype(np.float32)
        transform_point = cv2.perspectiveTransform(reshaped_point, self.perspective_transformer)
        return transform_point.reshape(-1, 2)

    def add_transformed_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info['position_adjusted']
                    position = np.array(position)
                    position_transformed = self.transform_point(position)
                    if position_transformed is not None:
                        position_transformed = position_transformed.squeeze().tolist()
                    tracks[object][frame_num][track_id]['position_transformed'] = position_transformed
