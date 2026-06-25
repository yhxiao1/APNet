import argparse
import os
import struct

import cv2
import numpy as np
from PIL import Image


SUPPORTED_EXTS = {".obj", ".stl"}


def find_model_files(root):
    model_files = []
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_EXTS:
                model_files.append(os.path.join(dirpath, filename))
    return sorted(model_files)


def load_obj(path):
    vertices = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                raw = line.strip().split()[1:]
                face = []
                for item in raw:
                    idx = item.split("/")[0]
                    if not idx:
                        continue
                    vid = int(idx)
                    if vid < 0:
                        vid = len(vertices) + vid + 1
                    face.append(vid - 1)
                if len(face) >= 3:
                    for i in range(1, len(face) - 1):
                        faces.append([face[0], face[i], face[i + 1]])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def load_binary_stl(path):
    with open(path, "rb") as f:
        f.seek(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
        expected = 84 + tri_count * 50
        if expected != os.path.getsize(path):
            raise ValueError("not binary STL")
        vertices = []
        faces = []
        for _ in range(tri_count):
            data = f.read(50)
            pts = struct.unpack("<12fH", data)[3:12]
            base = len(vertices)
            vertices.extend([[pts[0], pts[1], pts[2]], [pts[3], pts[4], pts[5]], [pts[6], pts[7], pts[8]]])
            faces.append([base, base + 1, base + 2])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def load_ascii_stl(path):
    vertices = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        tri = []
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4 and parts[0].lower() == "vertex":
                tri.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(tri) == 3:
                    base = len(vertices)
                    vertices.extend(tri)
                    faces.append([base, base + 1, base + 2])
                    tri = []
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def load_stl(path):
    try:
        return load_binary_stl(path)
    except Exception:
        return load_ascii_stl(path)


def load_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        vertices, faces = load_obj(path)
    elif ext == ".stl":
        vertices, faces = load_stl(path)
    else:
        raise ValueError("unsupported model extension: %s" % ext)
    if vertices.size == 0 or faces.size == 0:
        raise ValueError("empty mesh: %s" % path)
    return normalize_vertices(vertices), faces


def sample_faces(faces, max_faces):
    if max_faces <= 0 or len(faces) <= max_faces:
        return faces
    indices = np.linspace(0, len(faces) - 1, max_faces).round().astype(np.int64)
    return faces[indices]


def normalize_vertices(vertices):
    vertices = vertices - vertices.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(vertices, axis=1))
    if scale > 0:
        vertices = vertices / scale
    return vertices.astype(np.float32)


def rotation_matrix(azimuth_deg, elevation_deg, roll_deg):
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    ro = np.deg2rad(roll_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0],
                   [np.sin(az), np.cos(az), 0],
                   [0, 0, 1]], dtype=np.float32)
    rx = np.array([[1, 0, 0],
                   [0, np.cos(el), -np.sin(el)],
                   [0, np.sin(el), np.cos(el)]], dtype=np.float32)
    ry = np.array([[np.cos(ro), 0, np.sin(ro)],
                   [0, 1, 0],
                   [-np.sin(ro), 0, np.cos(ro)]], dtype=np.float32)
    return rz @ rx @ ry


def project_mask(vertices, faces, azimuth, elevation, roll, image_size, padding):
    rotated = vertices @ rotation_matrix(azimuth, elevation, roll).T
    xy = rotated[:, :2]
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    usable = image_size - 2 * padding
    scale = usable / np.max(span)
    xy = (xy - (min_xy + max_xy) / 2.0) * scale + image_size / 2.0
    xy[:, 1] = image_size - 1 - xy[:, 1]

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    pts = np.rint(xy).astype(np.int32)
    for face in faces:
        tri = pts[face]
        cv2.fillConvexPoly(mask, tri, 255)
    return mask


def solidify_mask(mask):
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    flood = mask.copy()
    flood = cv2.copyMakeBorder(flood, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(flood, None, (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    mask = cv2.bitwise_or(mask, holes)

    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count <= 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8) * 255


def trim_and_resize(mask, image_size, padding):
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return mask
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = mask[y0:y1 + 1, x0:x1 + 1]
    out = np.zeros((image_size, image_size), dtype=np.uint8)
    h, w = crop.shape
    scale = float(image_size - 2 * padding) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    top = (image_size - nh) // 2
    left = (image_size - nw) // 2
    out[top:top + nh, left:left + nw] = crop
    return out


def make_preview(mask):
    img = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    img[mask > 0] = (255, 255, 255)
    return img


def save_contact_sheet(paths, out_path, thumb_size=128, cols=8):
    if not paths:
        return
    imgs = [Image.open(path).convert("L").resize((thumb_size, thumb_size), Image.NEAREST) for path in paths]
    rows = int(np.ceil(len(imgs) / float(cols)))
    sheet = Image.new("L", (cols * thumb_size, rows * thumb_size), 0)
    for i, img in enumerate(imgs):
        sheet.paste(img, ((i % cols) * thumb_size, (i // cols) * thumb_size))
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_root", default="3d")
    parser.add_argument("--out_dir", default=os.path.join("result", "plane_projections"))
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--padding", default=18, type=int)
    parser.add_argument("--azimuth_step", default=15, type=int)
    parser.add_argument("--elevations", default="0,15,30,45,60")
    parser.add_argument("--rolls", default="0")
    parser.add_argument("--trim", action="store_true")
    parser.add_argument("--no_solidify", action="store_true")
    parser.add_argument("--max_faces", default=120000, type=int,
                        help="Uniformly sample faces for heavy meshes. Use 0 to keep all faces.")
    args = parser.parse_args()

    mask_dir = os.path.join(args.out_dir, "masks")
    preview_dir = os.path.join(args.out_dir, "preview")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    elevations = [float(v) for v in args.elevations.split(",") if v.strip()]
    rolls = [float(v) for v in args.rolls.split(",") if v.strip()]
    azimuths = list(range(0, 360, args.azimuth_step))

    model_files = find_model_files(args.model_root)
    saved = []
    for model_index, model_path in enumerate(model_files):
        name = os.path.splitext(os.path.basename(model_path))[0]
        try:
            vertices, faces = load_mesh(model_path)
        except Exception as exc:
            print("skip %s: %s" % (model_path, exc), flush=True)
            continue
        faces = sample_faces(faces, args.max_faces)
        print("projecting %s vertices:%d faces:%d" % (model_path, len(vertices), len(faces)), flush=True)
        for elevation in elevations:
            for azimuth in azimuths:
                for roll in rolls:
                    mask = project_mask(vertices, faces, azimuth, elevation, roll, args.image_size, args.padding)
                    if not args.no_solidify:
                        mask = solidify_mask(mask)
                    if args.trim:
                        mask = trim_and_resize(mask, args.image_size, args.padding)
                    out_name = "%02d_%s_az%03d_el%03d_ro%03d.png" % (
                        model_index, name, int(azimuth), int(elevation), int(roll))
                    out_path = os.path.join(mask_dir, out_name)
                    Image.fromarray(mask).save(out_path)
                    saved.append(out_path)
                    if len(saved) <= 40:
                        Image.fromarray(make_preview(mask)).save(os.path.join(preview_dir, out_name))

    save_contact_sheet(saved[:64], os.path.join(args.out_dir, "contact_sheet.png"))
    print("models: %d saved_masks: %d out_dir: %s" % (len(model_files), len(saved), os.path.abspath(args.out_dir)))


if __name__ == "__main__":
    main()
