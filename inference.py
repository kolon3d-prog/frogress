import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from mediapipe.python.solutions import drawing_utils
from mediapipe.python.solutions import drawing_styles
from mediapipe.python.solutions import pose
from mediapipe.framework.formats import landmark_pb2
import os

valid_extensions = (".jpg", ".jpeg", ".png")

base_options = python.BaseOptions("pose_landmarker_heavy.task")
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)
detector = vision.PoseLandmarker.create_from_options(options)

def getLandmarksPositionsOnScreen(imagePath, landmark_indices):
    image = mp.Image.create_from_file(imagePath)

    detection_result = detector.detect(image)

    all_poses_landmarks = []

    if detection_result.pose_landmarks:
        img_h, img_w, _ = image.numpy_view().shape
        for pose_idx, pose_landmarks in enumerate(detection_result.pose_landmarks):
            pose_coords = []
            for idx in landmark_indices:
                if idx < len(pose_landmarks):
                    landmark = pose_landmarks[idx]
                    pixel_x = int(landmark.x * img_w)
                    pixel_y = int(landmark.y * img_h)
                    pose_coords.append((pixel_x, pixel_y))
            all_poses_landmarks.append(pose_coords)
    else:
        print("unluko")
    return all_poses_landmarks

# parentImg = getLandmarksPositionsOnScreen("pose_landmarker_heavy.task", "assets/girl-4051811_960_720.jpg", [11, 12])
# childImg = getLandmarksPositionsOnScreen("pose_landmarker_heavy.task", "assets/alex4663-runner-942109.jpg", [11, 12])

def transformImage(parentImgPath, childImgPath, parentImgPixel, childImgPixel, transformedName):
    img1 = cv2.imread(childImgPath)
    img2 = cv2.imread(parentImgPath)
    img2_height, img2_width, _ = img2.shape

    img1Points = np.array(childImgPixel, dtype=np.float32)
    img2Points = np.array(parentImgPixel, dtype=np.float32)
    
    matrix, _ = cv2.estimateAffinePartial2D(img1Points, img2Points)

    warpedImg2 = cv2.warpAffine(img1, matrix, (img2_width, img2_height))

    cv2.imwrite(transformedName, warpedImg2)

# transformImage("assets/girl-4051811_960_720.jpg", "assets/alex4663-runner-942109.jpg", parentImg, childImg, "transformImage1.jpg")

parentPath = input("what's the path for your first image:")
childPath = input("what's the path for your next images folder:")
outputPath = input("where do you want your pictures:")
landmarks = input("which 2 landmarks do you want? enter them separated by a space:")

landmarksList = [int(x) for x in landmarks.split()]


folderContent = os.listdir(childPath)
image_files = [f for f in folderContent if f.lower().endswith(valid_extensions)]
print(image_files)
print(len(image_files))

parentImg = getLandmarksPositionsOnScreen(parentPath, landmarksList)

for filename in image_files:
    childImg = getLandmarksPositionsOnScreen(childPath + filename, landmarksList)
    transformImage(parentPath, childPath + filename, parentImg, childImg, f"{outputPath}{filename}modified.jpg")