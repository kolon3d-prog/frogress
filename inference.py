import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from mediapipe.python.solutions import drawing_utils
from mediapipe.python.solutions import drawing_styles
from mediapipe.python.solutions import pose
from mediapipe.framework.formats import landmark_pb2


def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in pose_landmarks_list:
        pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        pose_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z, visibility=landmark.visibility, presence=landmark.presence)
            for landmark in pose_landmarks
        ])
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks_proto,
            connections=pose.POSE_CONNECTIONS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style)

    return annotated_image

def getLandmarksPositionsOnScreen(model_asset_path, imagePath, landmark_indices):
    base_options = python.BaseOptions(model_asset_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False)
    detector = vision.PoseLandmarker.create_from_options(options)

    image = mp.Image.create_from_file(imagePath)

    detection_result = detector.detect(image)

    all_poses_landmarks = []

    if detection_result.pose_landmarks:
        img_h, img_w, _ = image.numpy_view().shape
        for pose_idx, pose_landmarks in enumerate(detection_result.pose_landmarks):
            pose_coords = []
            print(f"--- Pose {pose_idx} ---")
            for idx in landmark_indices:
                if idx < len(pose_landmarks):
                    landmark = pose_landmarks[idx]
                    pixel_x = int(landmark.x * img_w)
                    pixel_y = int(landmark.y * img_h)
                    pose_coords.append((pixel_x, pixel_y))
                    print(f"Landmark {idx}: pixel=({pixel_x}, {pixel_y}), normalized=(x={landmark.x:.4f}, y={landmark.y:.4f})")
            all_poses_landmarks.append(pose_coords)
            
    return all_poses_landmarks

# This returns a list of lists of coordinates, e.g. [[(454, 184), (296, 200)]]
a = getLandmarksPositionsOnScreen("pose_landmarker_lite.task", "girl-4051811_960_720.jpg", [11, 12])
print("Returned list:", a)