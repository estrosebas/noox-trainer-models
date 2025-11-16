import os
import csv
import cv2
import mediapipe as mp

def extract_pose_keypoints_to_csv(base_dir, folders, output_csv=None, min_detection_confidence=0.5):
    """Extract pose keypoints from images in folders (dict folder_name->label) and save to CSV.

    folders: dict of folder_name -> label (e.g. {"SI-RCP":1, "NO-RCP":0})
    base_dir: parent directory containing the folders
    output_csv: path to write CSV (defaults to base_dir/keypoints.csv)
    """
    if output_csv is None:
        output_csv = os.path.join(base_dir, 'keypoints.csv')

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=min_detection_confidence)

    num_keypoints = 33
    header = []
    for i in range(num_keypoints):
        header += [f"x{i}", f"y{i}", f"z{i}", f"v{i}"]
    header.append('label')

    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for folder_name, label in folders.items():
            folder_path = os.path.join(base_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue
            for filename in os.listdir(folder_path):
                if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                img_path = os.path.join(folder_path, filename)
                image = cv2.imread(img_path)
                if image is None:
                    continue
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = pose.process(image_rgb)
                if results.pose_landmarks:
                    row = []
                    for lm in results.pose_landmarks.landmark:
                        row += [lm.x, lm.y, lm.z, lm.visibility]
                    row.append(label)
                    writer.writerow(row)

    return output_csv
