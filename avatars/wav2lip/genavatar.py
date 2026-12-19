from os import listdir, path
import numpy as np
import scipy, cv2, os, sys, argparse
import json, subprocess, random, string
from tqdm import tqdm
from glob import glob
import torch
import pickle
from avatars.wav2lip import face_detection


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using {} for inference.'.format(device))

def osmakedirs(path_list):
    for path in path_list:
        os.makedirs(path) if not os.path.exists(path) else None

def video2imgs(vid_path, save_path, ext = '.png',cut_frame = 10000000):
    cap = cv2.VideoCapture(vid_path)
    count = 0
    while True:
        if count > cut_frame:
            break
        ret, frame = cap.read()
        if ret:
            cv2.putText(frame, "LiveTalking", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128,128,128), 1)
            cv2.imwrite(f"{save_path}/{count:08d}.png", frame)
            count += 1
        else:
            break

def read_imgs(img_list):
    frames = []
    print('reading images...')
    for img_path in tqdm(img_list):
        frame = cv2.imread(img_path)
        frames.append(frame)
    return frames

def get_smoothened_boxes(boxes, T):
	for i in range(len(boxes)):
		if i + T > len(boxes):
			window = boxes[len(boxes) - T:]
		else:
			window = boxes[i : i + T]
		boxes[i] = np.mean(window, axis=0)
	return boxes

def generate_avatar(video_path, avatar_id, save_path='./data/avatars', img_size=96, pads=[0, 10, 0, 0], nosmooth=False, face_det_batch_size=16, progress_callback=None):
    """
    Core logic for generating an avatar

    Args:
        video_path: Input video path
        avatar_id: Avatar ID
        save_path: Root output directory
        img_size: Resized image size
        pads: Face bounding box padding [top, bottom, left, right]
        nosmooth: Whether to disable smoothing
        face_det_batch_size: Face detection batch size
        progress_callback: Progress callback receiving an integer from 0 to 100
    """
    avatar_path = os.path.join(save_path, avatar_id)
    full_imgs_path = os.path.join(avatar_path, "full_imgs")
    face_imgs_path = os.path.join(avatar_path, "face_imgs")
    coords_path = os.path.join(avatar_path, "coords.pkl")

    osmakedirs([avatar_path, full_imgs_path, face_imgs_path])

    if progress_callback: progress_callback(5)

    print(f"Processing video: {video_path}")
    video2imgs(video_path, full_imgs_path, ext='png')

    if progress_callback: progress_callback(20)

    input_img_list = sorted(glob(os.path.join(full_imgs_path, '*.[jpJP][pnPN]*[gG]')))
    frames = read_imgs(input_img_list)

    if progress_callback: progress_callback(40)

    print('Detecting faces...')
    detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
                                            flip_input=False, device=device)

    batch_size = face_det_batch_size
    predictions = []

    while 1:
        predictions = []
        try:
            for i in range(0, len(frames), batch_size):
                predictions.extend(detector.get_detections_for_batch(np.array(frames[i:i + batch_size])))
                if progress_callback:
                    progress = 40 + int((i + batch_size) / len(frames) * 40)
                    progress_callback(min(progress, 80))
        except RuntimeError:
            if batch_size == 1:
                raise RuntimeError('Image too big to run face detection on GPU.')
            batch_size //= 2
            print('Recovering from OOM error; New batch size: {}'.format(batch_size))
            continue
        break

    results = []
    pady1, pady2, padx1, padx2 = pads
    for rect, image in zip(predictions, frames):
        if rect is None:
            rect = [0, 0, image.shape[1], image.shape[0]]

        y1 = max(0, rect[1] - pady1)
        y2 = min(image.shape[0], rect[3] + pady2)
        x1 = max(0, rect[0] - padx1)
        x2 = min(image.shape[1], rect[2] + padx2)
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not nosmooth:
        boxes = get_smoothened_boxes(boxes, T=5)

    if progress_callback: progress_callback(85)

    coord_list = []
    print(f"Saving face images and coordinates...")
    for idx, (rect, frame) in enumerate(zip(boxes, frames)):
        face_frame = frame[int(rect[1]):int(rect[3]), int(rect[0]):int(rect[2])]
        resized_crop_frame = cv2.resize(face_frame, (img_size, img_size))
        cv2.imwrite(f"{face_imgs_path}/{idx:08d}.png", resized_crop_frame)
        coord_list.append((int(rect[1]), int(rect[3]), int(rect[0]), int(rect[2])))

        if progress_callback:
            progress = 85 + int((idx + 1) / len(boxes) * 15)
            progress_callback(progress)

    print(f"Writing data to coordinates file: {coords_path}")
    with open(coords_path, 'wb') as f:
        pickle.dump(coord_list, f)

    del detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if progress_callback: progress_callback(100)
    print("Avatar generation completed!")


def extract_faces_for_frames(
    img_dir,
    face_imgs_dir=None,
    coords_path=None,
    img_size=256,
    pads=(0, 10, 0, 0),
    nosmooth=False,
    face_det_batch_size=4,
):
    """
    Detect faces and save cropped face_imgs + coords.pkl for an existing folder
    of numbered action frames (e.g. 0.png, 1.png, ...), enabling real-time Wav2Lip
    lip-sync directly on custom action clips.

    Returns:
        int: number of processed frames (0 if no frames found or no face detected at all).
    """
    input_img_list = glob(os.path.join(img_dir, '*.[jpJP][pnPN]*[gG]'))
    if not input_img_list:
        return 0
    input_img_list = sorted(
        input_img_list,
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0]),
    )
    frames = [cv2.imread(p) for p in input_img_list]
    frames = [f for f in frames if f is not None]
    if not frames:
        return 0

    face_imgs_dir = face_imgs_dir or os.path.join(img_dir, 'face_imgs')
    coords_path = coords_path or os.path.join(img_dir, 'coords.pkl')
    osmakedirs([face_imgs_dir])

    detector = face_detection.FaceAlignment(
        face_detection.LandmarksType._2D,
        flip_input=False,
        device=device,
    )
    try:
        batch_size = max(1, int(face_det_batch_size))
        predictions = []
        while True:
            predictions = []
            try:
                for i in range(0, len(frames), batch_size):
                    predictions.extend(
                        detector.get_detections_for_batch(np.array(frames[i:i + batch_size]))
                    )
            except RuntimeError:
                if batch_size == 1:
                    raise RuntimeError('Image too big to run face detection on GPU.')
                batch_size //= 2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            break
    finally:
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    first_valid = next((r for r in predictions if r is not None), None)
    if first_valid is None:
        return 0

    pady1, pady2, padx1, padx2 = pads
    results = []
    last_rect = first_valid
    for rect, image in zip(predictions, frames):
        if rect is None:
            rect = last_rect
        else:
            last_rect = rect
        y1 = max(0, int(rect[1]) - pady1)
        y2 = min(image.shape[0], int(rect[3]) + pady2)
        x1 = max(0, int(rect[0]) - padx1)
        x2 = min(image.shape[1], int(rect[2]) + padx2)
        if y2 <= y1 or x2 <= x1:
            y1, y2, x1, x2 = 0, image.shape[0], 0, image.shape[1]
        results.append([x1, y1, x2, y2])

    boxes = np.array(results, dtype=np.float32)
    if not nosmooth and len(boxes) >= 5:
        boxes = get_smoothened_boxes(boxes, T=5)

    # Clear any stale face frames before writing new ones
    for old_f in glob(os.path.join(face_imgs_dir, '*.[jpJP][pnPN]*[gG]')):
        try:
            os.remove(old_f)
        except OSError:
            pass

    coord_list = []
    for idx, (rect, frame) in enumerate(zip(boxes, frames)):
        y1 = max(0, int(rect[1]))
        y2 = min(frame.shape[0], int(rect[3]))
        x1 = max(0, int(rect[0]))
        x2 = min(frame.shape[1], int(rect[2]))
        face_frame = frame[y1:y2, x1:x2]
        resized_crop_frame = cv2.resize(face_frame, (img_size, img_size))
        cv2.imwrite(os.path.join(face_imgs_dir, f"{idx:08d}.png"), resized_crop_frame)
        coord_list.append((y1, y2, x1, x2))

    with open(coords_path, 'wb') as f:
        pickle.dump(coord_list, f)

    return len(coord_list)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')
    parser.add_argument('--img_size', default=96, type=int)
    parser.add_argument('--avatar_id', default='wav2lip_avatar1', type=str)
    parser.add_argument('--save_path', default='data/avatars', type=str)
    parser.add_argument('--video_path', default='', type=str)
    parser.add_argument('--nosmooth', default=False, action='store_true',
                        help='Prevent smoothing face detections over a short temporal window')
    parser.add_argument('--pads', nargs='+', type=int, default=[0, 10, 0, 0],
                        help='Padding (top, bottom, left, right). Please adjust to include chin at least')
    parser.add_argument('--face_det_batch_size', type=int,
                        help='Batch size for face detection', default=16)
    args = parser.parse_args()

    generate_avatar(
        video_path=args.video_path,
        avatar_id=args.avatar_id,
        save_path=args.save_path,
        img_size=args.img_size,
        pads=args.pads,
        nosmooth=args.nosmooth,
        face_det_batch_size=args.face_det_batch_size
    )
