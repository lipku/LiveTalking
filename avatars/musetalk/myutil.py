import numpy as np
import cv2

def get_image_blending(image, face, face_box, mask_array, crop_box):
    """Blend predicted face back into frame, tolerating crop boxes outside frame bounds."""
    body = image
    H, W = body.shape[:2]
    x, y, x1, y1 = [int(v) for v in face_box]
    x_s, y_s, x_e, y_e = [int(v) for v in crop_box]
    w = x_e - x_s
    h = y_e - y_s
    if w <= 0 or h <= 0:
        return body

    mask = mask_array
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[0] != h or mask.shape[1] != w:
        mask = cv2.resize(mask, (w, h))
    mask_f = (mask.astype(np.float32) / 255.0)

    fh, fw = face.shape[:2]
    th, tw = y1 - y, x1 - x
    if th > 0 and tw > 0 and (fh, fw) != (th, tw):
        face = cv2.resize(face, (tw, th))

    face_large = np.zeros((h, w, 3), dtype=np.uint8)
    bg_patch = np.zeros((h, w, 3), dtype=np.uint8)

    # visible intersection of crop_box with the frame
    ix_s, iy_s = max(x_s, 0), max(y_s, 0)
    ix_e, iy_e = min(x_e, W), min(y_e, H)
    if ix_e > ix_s and iy_e > iy_s:
        bg_patch[iy_s - y_s:iy_e - y_s, ix_s - x_s:ix_e - x_s] = body[iy_s:iy_e, ix_s:ix_e]

    # place predicted face into crop-box coordinate frame
    bx_s, by_s = max(x - x_s, 0), max(y - y_s, 0)
    bx_e, by_e = min(x1 - x_s, w), min(y1 - y_s, h)
    if bx_e > bx_s and by_e > by_s:
        f_sx = bx_s - (x - x_s)
        f_sy = by_s - (y - y_s)
        face_large[by_s:by_e, bx_s:bx_e] = face[f_sy:f_sy + (by_e - by_s), f_sx:f_sx + (bx_e - bx_s)]

    blended = cv2.blendLinear(face_large, bg_patch, mask_f, 1.0 - mask_f)

    if ix_e > ix_s and iy_e > iy_s:
        body[iy_s:iy_e, ix_s:ix_e] = blended[iy_s - y_s:iy_e - y_s, ix_s - x_s:ix_e - x_s]
    return body
