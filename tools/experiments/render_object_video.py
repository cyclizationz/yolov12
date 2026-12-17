#!/usr/bin/env python3
"""Headless Blender 5 renderer for one object-video clip.

The first clip places one Kenney weapon, one Kenney car, and one Kenney
ship, moves the camera, and writes RGB plus an instance mask in the same
frame-index layout as the detector masks: ``rgb/{index:06d}.png``,
``masks/{index:06d}.png``, ``counts.npy``, and ``clip.json``.

Run:
  blender --background --python tools/experiments/render_object_video.py -- \\
      --asset-root /home/tiehangz/proj/datasets/object_video/assets/kenney \\
      --out /home/tiehangz/proj/datasets/object_video/rendered/kenney_00 \\
      --frames 12 --width 640 --height 352

Kenney Weapon Pack, Blaster Kit, Car Kit, and Space Kit are the first shelf
(CC0). The weapon in this clip is Blaster Kit: kenney.nl/assets/weapon-pack
is no longer published. Quaternius CC0 GLB is the second shelf; pass
``--shelf quaternius`` only when that pack is already on disk. This script
does not download Google Scanned Objects, Objaverse, or Quaternius.
Poly Haven HDRIs are lighting: pass ``--hdri`` for a local CC0 environment.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import bpy
from mathutils import Vector

CLASS_NAMES = {0: "background", 1: "weapon", 2: "car", 3: "ship"}
KENNEY_PACKS = {
    1: ("blaster-kit", "blaster-a.glb", "Blaster Kit", "https://kenney.nl/assets/blaster-kit"),
    2: ("car-kit", "sedan.glb", "Car Kit", "https://kenney.nl/assets/car-kit"),
    3: ("space-kit", "craft_racer.glb", "Space Kit", "https://kenney.nl/assets/space-kit"),
}
QUATERNIUS_URL = "https://huggingface.co/datasets/rxr1/quaternius-glb"
WEAPON_PACK_NOTE = (
    "Kenney Weapon Pack is CC0 and was listed at "
    "https://kenney.nl/assets/weapon-pack and "
    "https://opengameart.org/content/weapon-pack. "
    "kenney.nl returns 404 for that slug, and OpenGameArt denied the fetch. "
    "The weapon in this clip is Blaster Kit, which is on the same CC0 shelf."
)


def _args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Render one object-video clip in Blender.")
    parser.add_argument("--asset-root", type=Path, default=Path("/home/tiehangz/proj/datasets/object_video/assets/kenney"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shelf", choices=("kenney", "quaternius"), default="kenney")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--hdri", type=Path, default=None)
    return parser.parse_args(argv)


def _unzip_pack(root: Path, pack: str) -> Path:
    dest = root / pack
    if any(dest.rglob("*.glb")) or any(dest.rglob("*.gltf")):
        return dest
    archive = root / f"{pack}.zip"
    if not archive.exists():
        raise SystemExit(f"Missing {archive}. Download the CC0 Kenney pack into the asset root.")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(dest)
    return dest


def _find_mesh(pack_dir: Path, name: str) -> Path:
    matches = sorted(pack_dir.rglob(name))
    if not matches:
        raise SystemExit(f"No {name} under {pack_dir}")
    return matches[0]


def _resolve_assets(args: argparse.Namespace) -> list[dict]:
    if args.shelf == "quaternius":
        root = args.asset_root
        if not root.exists():
            raise SystemExit(
                f"Quaternius CC0 GLB is the second shelf ({QUATERNIUS_URL}). "
                f"{root} is not on disk. This pass does not download it, and it "
                "does not download Google Scanned Objects or Objaverse."
            )
        found = []
        for class_id, role in ((1, "weapon"), (2, "car"), (3, "ship")):
            matches = [path for path in root.rglob("*.glb") if role in path.name.lower()]
            if not matches:
                raise SystemExit(f"No CC0 GLB with '{role}' in the name under {root}")
            found.append({"class_id": class_id, "role": role, "path": matches[0], "pack": "quaternius", "url": QUATERNIUS_URL})
        return found
    assets = []
    for class_id, (pack, filename, title, url) in KENNEY_PACKS.items():
        pack_dir = _unzip_pack(args.asset_root, pack)
        assets.append({
            "class_id": class_id,
            "role": CLASS_NAMES[class_id],
            "path": _find_mesh(pack_dir, filename),
            "pack": title,
            "url": url,
        })
    return assets


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _import_joined(path: Path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh in {path}")
    for obj in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if obj.parent is not None:
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    leftover = []
    for obj in imported:
        try:
            leftover.append(obj.name)
        except ReferenceError:
            continue
    for name in leftover:
        if name != joined.name and name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    return joined


def _world_bounds(obj):
    points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return low, high


def _place(obj, target_size: float, location: Vector, rotation) -> None:
    bpy.context.view_layer.update()
    low, high = _world_bounds(obj)
    size = max(high[axis] - low[axis] for axis in range(3))
    if size <= 1e-8:
        raise RuntimeError(f"{obj.name} has no extent")
    obj.scale = tuple(axis * (target_size / size) for axis in obj.scale)
    obj.rotation_euler = rotation
    bpy.context.view_layer.update()
    low, high = _world_bounds(obj)
    center = (low + high) * 0.5
    obj.location = obj.location + Vector((
        location.x - center.x,
        location.y - center.y,
        location.z - low.z,
    ))
    bpy.context.view_layer.update()


def _look_at(camera, target: Vector) -> None:
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _emission(name: str, class_id: int):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (float(class_id), 0.0, 0.0, 1.0)
    emission.inputs["Strength"].default_value = 1.0
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _assign_id_materials(materials: dict[int, object]) -> None:
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        class_id = int(obj.get("class_id", 0))
        obj.data.materials.clear()
        obj.data.materials.append(materials[class_id])


def _write_npy(path: Path, rows: list[list[int]]) -> None:
    count = len(rows)
    width = len(rows[0])
    header = "{{'descr': '<i8', 'fortran_order': False, 'shape': ({0}, {1}), }}".format(count, width)
    pad = (64 - ((10 + len(header) + 1) % 64)) % 64
    header = header + (" " * pad) + "\n"
    encoded = header.encode("ascii")
    payload = b"".join(struct.pack("<" + "q" * width, *row) for row in rows)
    path.write_bytes(b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(encoded)) + encoded + payload)


def _write_gray_png(path: Path, width: int, height: int, rows_top_down: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(rows_top_down[y * width:(y + 1) * width])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def _mask_from_exr(exr_path: Path, png_path: Path) -> list[int]:
    image = bpy.data.images.load(str(exr_path))
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    buffer = [0.0] * (width * height * image.channels)
    image.pixels.foreach_get(buffer)
    channels = image.channels
    # Blender pixel 0 is the bottom row. The RGB PNG is top-down, so flip.
    top_down = bytearray(width * height)
    counts = [0, 0, 0, 0]
    bad = 0
    for y in range(height):
        src_y = height - 1 - y
        for x in range(width):
            red = buffer[(src_y * width + x) * channels]
            nearest = int(round(red))
            if abs(red - nearest) > 0.05 or nearest < 0 or nearest > 255:
                bad += 1
                nearest = 0
            top_down[y * width + x] = nearest
            if nearest < len(counts):
                counts[nearest] += 1
    if bad:
        raise RuntimeError(f"{bad} mask pixels were not a hard instance id in {exr_path.name}")
    _write_gray_png(png_path, width, height, bytes(top_down))
    bpy.data.images.remove(image)
    return counts


def _camera_pose(index: int, frames: int) -> tuple[Vector, Vector]:
    span = 0 if frames <= 1 else index / (frames - 1)
    angle = math.radians(-22.0 + 44.0 * span)
    radius = 6.6
    height = 2.15 + 0.35 * math.sin(angle * 2.0)
    location = Vector((radius * math.sin(angle), -radius * math.cos(angle) * 0.72, height))
    target = Vector((0.15, 0.35, 0.75))
    return location, target


def render(args: argparse.Namespace) -> None:
    if args.width % 16 or args.height % 16:
        raise SystemExit("width and height must be multiples of 16 so the macroblock grid has no partial edge")
    if args.frames < 1:
        raise SystemExit("frames must be positive")
    assets = _resolve_assets(args)
    out = args.out
    rgb_dir = out / "rgb"
    mask_dir = out / "masks"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    _clear_scene()
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = int(round(args.fps))
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.eevee.use_raytracing = False
    scene.eevee.taa_render_samples = 16
    scene.render.filter_size = 1.5
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    if args.hdri:
        environment = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        environment.image = bpy.data.images.load(str(args.hdri))
        world.node_tree.links.new(environment.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = 1.0
    else:
        background.inputs["Color"].default_value = (0.45, 0.5, 0.55, 1.0)
        background.inputs["Strength"].default_value = 1.0

    layout = {
        1: (0.75, Vector((-1.15, -0.85, 0.0)), (1.25, 0.2, 0.6)),
        2: (2.3, Vector((1.35, 0.15, 0.0)), (0.0, 0.0, 0.4)),
        3: (1.7, Vector((-0.15, 2.15, 1.55)), (0.3, 0.2, -0.5)),
    }
    for asset in assets:
        obj = _import_joined(asset["path"])
        class_id = asset["class_id"]
        size, location, rotation = layout[class_id]
        _place(obj, size, location, rotation)
        obj["class_id"] = class_id
        obj.name = CLASS_NAMES[class_id]
        asset["path"] = str(asset["path"])

    bpy.ops.mesh.primitive_plane_add(size=28, location=(0.0, 0.4, 0.0))
    ground = bpy.context.active_object
    ground.name = "ground"
    ground["class_id"] = 0
    ground_material = bpy.data.materials.new("ground")
    ground_material.use_nodes = True
    principled = ground_material.node_tree.nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = (0.32, 0.34, 0.36, 1.0)
        principled.inputs["Roughness"].default_value = 0.85
    ground.data.materials.append(ground_material)

    bpy.ops.object.light_add(type="SUN", location=(4.0, -3.0, 8.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.rotation_euler = (0.7, 0.2, 0.4)
    bpy.ops.object.light_add(type="AREA", location=(-3.0, -2.0, 4.0))
    fill = bpy.context.active_object
    fill.data.energy = 250
    fill.data.size = 4

    bpy.ops.object.camera_add()
    camera = bpy.context.active_object
    scene.camera = camera
    camera.data.lens = 35

    poses = []
    for index in range(args.frames):
        location, target = _camera_pose(index, args.frames)
        camera.location = location
        _look_at(camera, target)
        poses.append((camera.location.copy(), camera.rotation_euler.copy()))
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.filepath = str(rgb_dir / f"{index:06d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[rgb] {index + 1}/{args.frames}", flush=True)

    id_materials = {class_id: _emission(f"id-{class_id}", class_id) for class_id in CLASS_NAMES}
    _assign_id_materials(id_materials)
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 1.0
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.eevee.taa_render_samples = 1
    scene.render.filter_size = 0.0
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_management = "OVERRIDE"
    scene.render.image_settings.linear_colorspace_settings.name = "Non-Color"

    counts = []
    for index, (location, rotation) in enumerate(poses):
        camera.location = location
        camera.rotation_euler = rotation
        exr_path = out / f"_mask_{index:06d}.exr"
        scene.render.filepath = str(exr_path)
        bpy.ops.render.render(write_still=True)
        counts.append(_mask_from_exr(exr_path, mask_dir / f"{index:06d}.png"))
        exr_path.unlink()
        print(f"[mask] {index + 1}/{args.frames} {counts[-1]}", flush=True)

    _write_npy(out / "counts.npy", counts)
    record = {
        "clip_id": out.name,
        "game": "kenney" if args.shelf == "kenney" else "quaternius",
        "title": "kenney" if args.shelf == "kenney" else "quaternius",
        "source": "rendered",
        "shelf": args.shelf,
        "license": "CC0",
        "weapon_pack_note": WEAPON_PACK_NOTE,
        "second_shelf": QUATERNIUS_URL,
        "hdri": str(args.hdri) if args.hdri else None,
        "lighting": "Poly Haven HDRI" if args.hdri else "sun and area light; Poly Haven HDRIs are lighting when --hdri is set",
        "blender": bpy.app.version_string,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "classes": {str(key): value for key, value in CLASS_NAMES.items()},
        "assets": assets,
        "rgb_dir": str(rgb_dir),
        "mask_dir": str(mask_dir),
        "counts": str(out / "counts.npy"),
    }
    (out / "clip.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"[clip] {out}", flush=True)


if __name__ == "__main__":
    render(_args())
