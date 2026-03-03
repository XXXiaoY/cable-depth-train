import bpy, os, random, math, json
from mathutils import Vector
import numpy as np

# =========================================================
# Mask QC
# =========================================================
def _load_exr_as_array(exr_path):
    img = bpy.data.images.load(exr_path, check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    bpy.data.images.remove(img)
    return px, w, h

def mask_quality_ok(mask_exr_path,
                    min_fg_frac=0.005,
                    min_bbox_frac=0.06,
                    margin_frac=0.01):
    px, w, h = _load_exr_as_array(mask_exr_path)
    m = px[..., 0]          # R
    fg = m > 0.5            # class id 1/2/3

    fg_cnt = int(fg.sum())
    if fg_cnt <= 0:
        return False, {"reason": "no_fg"}

    fg_frac = fg_cnt / float(w * h)
    if fg_frac < min_fg_frac:
        return False, {"reason": "fg_too_small", "fg_frac": fg_frac}

    ys, xs = np.where(fg)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    bw = (x1 - x0 + 1) / float(w)
    bh = (y1 - y0 + 1) / float(h)
    if bw < min_bbox_frac or bh < min_bbox_frac:
        return False, {"reason": "bbox_too_small", "bw": bw, "bh": bh}

    margin_x = int(margin_frac * w)
    margin_y = int(margin_frac * h)
    if (x0 <= margin_x or x1 >= (w - 1 - margin_x) or
        y0 <= margin_y or y1 >= (h - 1 - margin_y)):
        return False, {"reason": "touch_border", "bbox": [int(x0), int(y0), int(x1), int(y1)]}

    return True, {
        "fg_frac": fg_frac,
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "bw": bw, "bh": bh
    }

# =========================================================
# CONFIG
# =========================================================
OUT_DIR   = "/Users/yangxiao/Desktop/cable_dataset_xy"
N_SAMPLES = 10
ENGINE    = "BLENDER_EEVEE"

BASE_OBJ  = "Outer_Sheath"
END_SIGN  = +1

HDRI_DIR  = "/Users/yangxiao/Desktop/hdri_pool"
HDRI_EXTS = (".hdr", ".exr")

# ---- Phone-like camera ----
PHONE_SENSOR_WIDTH_MM = 7.2
PHONE_LENS_RANGE_MM   = (3.8, 6.0)   # mm
DIST_RANGE_M          = (0.5, 2.0)   # m
OFFSET_FRAC           = 0.01

FACE_PITCH_DEG = (-8, 8)
FACE_YAW_DEG   = (-8, 8)
ROLL_DEG       = (-3, 3)

HDRI_ROT_Z_DEG_RANGE = (0, 360)
HDRI_STRENGTH_RANGE  = (0.10, 1.30)
EXPOSURE_RANGE       = (0.3, 1.7)

# Geometry scale jitter per sample（更大范围以生成不同物理尺寸的电缆）
SCALE_RANGE = (0.70, 1.30)

# Physical diameter anchors (mm) for outer/insulation/conductor layers
# If your model geometry changes, update these to match actual specs.
OUTER_DIAMETER_MM      = 32.0
INSULATION_DIAMETER_MM = 26.0
CONDUCTOR_DIAMETER_MM  = 18.0

RGB_DISABLE_EXTRA_LIGHT = False

CLASS_ID = {
    "Conductor": 1,
    "XLPE_Insulation": 2,
    "Outer_Sheath": 3,
}

WORLD_UNIT_TO_METER = 1.0
META_NAME = "meta.jsonl"

EEVEE_SAMPLES_RGB  = 64
EEVEE_SAMPLES_DATA = 1

ENDCAP_THICKNESS_M = 0.010
ENDCAP_ANGLE_DEG   = 30

ENABLE_ROUGHNESS_VARIATION = True
ROUGH_BASE_RANGE = (0.18, 0.55)
ROUGH_NOISE_SCALE_RANGE = (80.0, 220.0)
ROUGH_NOISE_DETAIL_RANGE = (2.0, 10.0)
ROUGH_VARIATION_STRENGTH_RANGE = (0.08, 0.30)

MAX_TRIES = 200

# =========================================================
# Utils
# =========================================================
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def _set_if(obj, attr, val):
    if hasattr(obj, attr):
        try:
            setattr(obj, attr, val); return True
        except Exception:
            return False
    return False

def list_hdris(hdri_dir):
    files = [os.path.join(hdri_dir, fn) for fn in os.listdir(hdri_dir)
             if fn.lower().endswith(HDRI_EXTS)]
    if not files:
        raise RuntimeError(f"No HDRIs found in: {hdri_dir}")
    return sorted(files)

def make_hdri_plan(hdri_files, n_samples):
    plan = (hdri_files * (n_samples // len(hdri_files) + 1))[:n_samples]
    random.shuffle(plan)
    return plan

def set_color_management_rgb():
    scn = bpy.context.scene
    scn.view_settings.view_transform = 'Filmic'
    try:
        scn.view_settings.look = 'Medium High Contrast'
    except Exception:
        pass
    scn.view_settings.gamma = 1.0
    scn.view_settings.exposure = random.uniform(*EXPOSURE_RANGE)

def set_color_management_data():
    scn = bpy.context.scene
    scn.view_settings.view_transform = 'Standard'
    scn.view_settings.look = 'None'
    scn.view_settings.exposure = 0.0
    scn.view_settings.gamma = 1.0

def setup_render_settings():
    scn = bpy.context.scene
    scn.render.engine = ENGINE
    scn.render.resolution_x = 1024
    scn.render.resolution_y = 1024
    scn.render.resolution_percentage = 100
    try:
        scn.render.dither_intensity = 0.0
    except Exception:
        pass
    scn.render.use_motion_blur = False

    if ENGINE == "BLENDER_EEVEE":
        ee = scn.eevee
        _set_if(ee, "use_gtao", True)
        _set_if(ee, "gtao_factor", 0.8)
        _set_if(ee, "use_ssr", True)
        _set_if(ee, "use_ssr_refraction", True)
        _set_if(ee, "ssr_thickness", 0.1)
        _set_if(ee, "use_bloom", True)
        _set_if(ee, "bloom_intensity", 0.25)
        _set_if(ee, "bloom_threshold", 1.0)

def set_eevee_samples(n):
    scn = bpy.context.scene
    if scn.render.engine != "BLENDER_EEVEE":
        return
    ee = scn.eevee
    if not _set_if(ee, "taa_render_samples", int(n)):
        _set_if(ee, "taa_samples", int(n))

def setup_world_hdri(hdri_path):
    scn = bpy.context.scene
    world = scn.world or bpy.data.worlds.new("World")
    scn.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    mapping = nt.nodes.new("ShaderNodeMapping")
    texcoord = nt.nodes.new("ShaderNodeTexCoord")

    # load once
    img_name = os.path.basename(hdri_path)
    img = bpy.data.images.get(img_name)
    if img is None:
        img = bpy.data.images.load(hdri_path)
    env.image = img

    nt.links.new(texcoord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return bg, mapping, env

def set_hdri_image(env_node, hdri_path):
    img_name = os.path.basename(hdri_path)
    img = bpy.data.images.get(img_name)
    if img is None:
        img = bpy.data.images.load(hdri_path)
    env_node.image = img

def randomize_hdri(bg_node, mapping_node, env_node, hdri_path):
    set_hdri_image(env_node, hdri_path)
    strength = random.uniform(*HDRI_STRENGTH_RANGE)
    rotz = math.radians(random.uniform(*HDRI_ROT_Z_DEG_RANGE))
    bg_node.inputs["Strength"].default_value = strength
    mapping_node.inputs["Rotation"].default_value[2] = rotz
    return {
        "hdri": os.path.basename(hdri_path),
        "hdri_strength": float(strength),
        "hdri_rot_z_deg": float(math.degrees(rotz)),
    }

def ensure_camera_and_light():
    scn = bpy.context.scene
    cam = scn.camera or bpy.data.objects.get("Camera")
    if cam is None:
        bpy.ops.object.camera_add()
        cam = bpy.context.active_object
        scn.camera = cam

    cam.data.sensor_width = float(PHONE_SENSOR_WIDTH_MM)

    light = next((o for o in bpy.data.objects if o.type == 'LIGHT'), None)
    if light is None:
        bpy.ops.object.light_add(type='AREA')
        light = bpy.context.active_object
        light.data.energy = 200
    return cam, light

def ensure_root_empty(name="CableRoot", base_obj=None):
    scn = bpy.context.scene
    root = bpy.data.objects.get(name)
    if root is None:
        root = bpy.data.objects.new(name, None)
        scn.collection.objects.link(root)
    if base_obj:
        root.location = base_obj.location
        root.rotation_euler = base_obj.rotation_euler
    return root

def parent_to_root(root, objs):
    for o in objs:
        if o and o != root:
            o.parent = root

def store_root_scale(root): return root.scale.copy()
def restore_root_scale(root, sc): root.scale = sc.copy()

def store_original_materials(objs):
    store = {}
    for o in objs:
        if o and o.type == 'MESH':
            store[o.name] = [slot.material for slot in o.material_slots]
    return store

def restore_materials(store):
    for obj_name, mats in store.items():
        o = bpy.data.objects.get(obj_name)
        if not o or o.type != 'MESH':
            continue
        while len(o.material_slots) < len(mats):
            o.data.materials.append(None)
        for i, m in enumerate(mats):
            o.material_slots[i].material = m

def assign_single_material(obj, mat):
    if obj.type != 'MESH':
        return
    if len(obj.material_slots) == 0:
        obj.data.materials.append(mat)
    for s in obj.material_slots:
        s.material = mat

def render_png(path):
    scn = bpy.context.scene
    scn.render.image_settings.file_format = 'PNG'
    scn.render.image_settings.color_depth = '8'
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True)

def render_exr(path):
    scn = bpy.context.scene
    scn.render.image_settings.file_format = 'OPEN_EXR'
    scn.render.image_settings.color_depth = '32'
    if hasattr(scn.render.image_settings, "exr_codec"):
        scn.render.image_settings.exr_codec = 'ZIP'
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True)

def get_camera_intrinsics(cam, scn):
    w = scn.render.resolution_x * scn.render.resolution_percentage / 100.0
    h = scn.render.resolution_y * scn.render.resolution_percentage / 100.0
    focal_mm = cam.data.lens
    sensor_w_mm = cam.data.sensor_width
    cx = w / 2.0
    cy = h / 2.0
    fx = (focal_mm / sensor_w_mm) * w
    fy = fx
    return {
        "w": int(w), "h": int(h),
        "focal_mm": float(focal_mm),
        "sensor_width_mm": float(sensor_w_mm),
        "fx": float(fx), "fy": float(fy),
        "cx": float(cx), "cy": float(cy),
        "clip_start": float(cam.data.clip_start),
        "clip_end": float(cam.data.clip_end),
    }

def mat4_to_R_t_opencv(cam):
    import mathutils
    B2CV = mathutils.Matrix(((1,  0,  0),
                             (0, -1,  0),
                             (0,  0, -1)))
    Twc = cam.matrix_world
    Rwc = Twc.to_3x3()
    twc = Twc.to_translation()
    Rcw_bl = Rwc.transposed()
    tcw_bl = -(Rcw_bl @ twc)
    Rcw_cv = B2CV @ Rcw_bl
    tcw_cv = B2CV @ tcw_bl
    R = [[float(Rcw_cv[r][c]) for c in range(3)] for r in range(3)]
    t = [float(tcw_cv.x), float(tcw_cv.y), float(tcw_cv.z)]
    return R, t

def K_from_cam_and_scene(cam, scn):
    w = scn.render.resolution_x * scn.render.resolution_percentage / 100.0
    h = scn.render.resolution_y * scn.render.resolution_percentage / 100.0
    focal_mm = cam.data.lens
    sensor_w_mm = cam.data.sensor_width
    fx = (focal_mm / sensor_w_mm) * w
    fy = fx
    cx = w / 2.0
    cy = h / 2.0
    return [
        [float(fx), 0.0, float(cx)],
        [0.0, float(fy), float(cy)],
        [0.0, 0.0, 1.0],
    ]

def randomize_key_light(light, target):
    r = random.uniform(0.25, 0.80)
    az = math.radians(random.uniform(0, 360))
    el = math.radians(random.uniform(15, 75))
    x = r * math.cos(el) * math.cos(az)
    y = r * math.cos(el) * math.sin(az)
    z = r * math.sin(el)
    light.location = target + Vector((x, y, z))
    d = (target - light.location).normalized()
    light.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    light.data.energy = random.uniform(50, 800)

# =========================================================
# Roughness variation
# =========================================================
def apply_roughness_variation_to_material(mat, base_rough, noise_scale, noise_detail, var_strength):
    if not mat:
        return None
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return None

    def nget(name, ntype):
        n = nodes.get(name)
        if n is None:
            n = nodes.new(ntype)
            n.name = name
            n.label = name
        return n

    texc  = nget("XY_Rough_TexCoord", "ShaderNodeTexCoord")
    noise = nget("XY_Rough_Noise", "ShaderNodeTexNoise")
    mapr  = nget("XY_Rough_MapRange", "ShaderNodeMapRange")
    addn  = nget("XY_Rough_Add", "ShaderNodeMath")
    clamp = nget("XY_Rough_Clamp", "ShaderNodeClamp")
    addn.operation = 'ADD'

    for n in [noise, mapr, addn, clamp]:
        for inp in n.inputs:
            while inp.is_linked:
                links.remove(inp.links[0])

    links.new(texc.outputs["Object"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value  = float(noise_scale)
    noise.inputs["Detail"].default_value = float(noise_detail)

    links.new(noise.outputs["Fac"], mapr.inputs["Value"])
    mapr.inputs["From Min"].default_value = 0.0
    mapr.inputs["From Max"].default_value = 1.0
    mapr.inputs["To Min"].default_value   = -float(var_strength)
    mapr.inputs["To Max"].default_value   =  float(var_strength)
    mapr.clamp = False

    addn.inputs[0].default_value = float(base_rough)
    links.new(mapr.outputs["Result"], addn.inputs[1])

    links.new(addn.outputs[0], clamp.inputs["Value"])
    clamp.inputs["Min"].default_value = 0.0
    clamp.inputs["Max"].default_value = 1.0

    if bsdf.inputs["Roughness"].is_linked:
        links.remove(bsdf.inputs["Roughness"].links[0])
    links.new(clamp.outputs["Result"], bsdf.inputs["Roughness"])

    return {
        "base_rough": float(base_rough),
        "noise_scale": float(noise_scale),
        "noise_detail": float(noise_detail),
        "var_strength": float(var_strength),
    }

def randomize_roughness_variation_for_objs(objs):
    info = {}
    base_rough   = random.uniform(*ROUGH_BASE_RANGE)
    noise_scale  = random.uniform(*ROUGH_NOISE_SCALE_RANGE)
    noise_detail = random.uniform(*ROUGH_NOISE_DETAIL_RANGE)
    var_strength = random.uniform(*ROUGH_VARIATION_STRENGTH_RANGE)

    for o in objs:
        if not o or o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat:
                k = f"{o.name}:{mat.name}"
                info[k] = apply_roughness_variation_to_material(mat, base_rough, noise_scale, noise_detail, var_strength)

    info["_global"] = {
        "base_rough": float(base_rough),
        "noise_scale": float(noise_scale),
        "noise_detail": float(noise_detail),
        "var_strength": float(var_strength),
    }
    return info

# =========================================================
# Axis / camera pose
# =========================================================
def detect_length_axis_local(obj):
    d = obj.dimensions
    if d.x >= d.y and d.x >= d.z:
        return 0
    if d.y >= d.x and d.y >= d.z:
        return 1
    return 2

def axis_unit_vector_local(axis):
    if axis == 0: return Vector((1,0,0))
    if axis == 1: return Vector((0,1,0))
    return Vector((0,0,1))

def endcap_center_world_axis(obj, axis, sign=+1):
    M = obj.matrix_world
    coords = [v[axis] for v in obj.bound_box]
    target = max(coords) if sign > 0 else min(coords)
    pts_local = [Vector(v) for v in obj.bound_box if abs(v[axis] - target) < 1e-6]
    if not pts_local:
        pts_local = [Vector(v) for v in obj.bound_box]
    center_local = sum(pts_local, Vector()) / len(pts_local)
    return M @ center_local

def endcap_radius_world_axis(obj, axis):
    dims = obj.dimensions
    if axis == 0: return 0.5 * max(dims.y, dims.z)
    if axis == 1: return 0.5 * max(dims.x, dims.z)
    return 0.5 * max(dims.x, dims.y)

def sample_biased_deg(a, b, power=0.7):
    u = random.random() ** power
    val = a + (b - a) * u
    return val if random.random() < 0.5 else (a + b - val)

def random_camera_pose_axis(cam, obj, axis, end_sign):
    try:
        cam.constraints.clear()
    except Exception:
        pass

    target = endcap_center_world_axis(obj, axis, end_sign)

    ax_local = axis_unit_vector_local(axis)
    ax_world = (obj.matrix_world.to_3x3() @ ax_local).normalized()

    lens_mm = random.uniform(*PHONE_LENS_RANGE_MM)
    cam.data.lens = float(lens_mm)
    dist = random.uniform(*DIST_RANGE_M)

    # in-plane jitter
    r0 = endcap_radius_world_axis(obj, axis)
    off = float(OFFSET_FRAC) * float(r0)

    up_guess = Vector((0,0,1))
    u = ax_world.cross(up_guess)
    if u.length < 1e-8:
        up_guess = Vector((0,1,0))
        u = ax_world.cross(up_guess)
    u.normalize()
    v = u.cross(ax_world).normalized()

    theta = random.uniform(0, 2*math.pi)
    tgt = target + (u * math.cos(theta) + v * math.sin(theta)) * off

    # small yaw/pitch
    yaw   = math.radians(sample_biased_deg(*FACE_YAW_DEG, power=0.7))
    pitch = math.radians(sample_biased_deg(*FACE_PITCH_DEG, power=0.7))

    view_dir = ax_world * float(end_sign)

    up = Vector((0,0,1))
    right = view_dir.cross(up)
    if right.length < 1e-6:
        up = Vector((0,1,0))
        right = view_dir.cross(up)
    right.normalize()
    up = right.cross(view_dir).normalized()

    dir_jitter = (view_dir + right * math.tan(yaw) + up * math.tan(pitch)).normalized()

    cam.location = tgt + dir_jitter * float(dist)

    look = (tgt - cam.location).normalized()
    cam.rotation_euler = look.to_track_quat('-Z', 'Y').to_euler()
    cam.rotation_euler.rotate_axis('Z', math.radians(random.uniform(*ROLL_DEG)))

    cam.data.clip_start = 0.001
    cam.data.clip_end   = 10.0

    return {
        "lens_mm": float(lens_mm),
        "dist_m": float(dist),
        "target": [float(tgt.x), float(tgt.y), float(tgt.z)],
        "axis_world": [float(ax_world.x), float(ax_world.y), float(ax_world.z)],
        "end_sign": int(end_sign),
    }

# =========================================================
# Materials
# =========================================================
def make_depth_material(name="MAT_DEPTH_Z_METERS"):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    cam = nt.nodes.new("ShaderNodeCameraData")
    em  = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(cam.outputs["View Z Depth"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

def make_endcap_only_mask_material(name, cid, obj, axis, end_sign, thickness_m=0.01, angle_deg=30):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    links = nt.links

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em  = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0

    texc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    vtx = nt.nodes.new("ShaderNodeVectorTransform")
    vtx.vector_type = 'NORMAL'
    vtx.convert_from = 'WORLD'
    vtx.convert_to   = 'OBJECT'
    links.new(geom.outputs["Normal"], vtx.inputs["Vector"])

    sepN = nt.nodes.new("ShaderNodeSeparateXYZ")
    sepP = nt.nodes.new("ShaderNodeSeparateXYZ")
    links.new(vtx.outputs["Vector"], sepN.inputs["Vector"])
    links.new(texc.outputs["Object"], sepP.inputs["Vector"])

    if axis == 0:
        ncomp = sepN.outputs["X"]; pcomp = sepP.outputs["X"]
    elif axis == 1:
        ncomp = sepN.outputs["Y"]; pcomp = sepP.outputs["Y"]
    else:
        ncomp = sepN.outputs["Z"]; pcomp = sepP.outputs["Z"]

    cos_th = math.cos(math.radians(angle_deg))
    absN = nt.nodes.new("ShaderNodeMath"); absN.operation = 'ABSOLUTE'
    links.new(ncomp, absN.inputs[0])

    cmpN = nt.nodes.new("ShaderNodeMath"); cmpN.operation = 'GREATER_THAN'
    cmpN.inputs[1].default_value = float(cos_th)
    links.new(absN.outputs[0], cmpN.inputs[0])

    coords = [v[axis] for v in obj.bound_box]
    target = max(coords) if end_sign > 0 else min(coords)
    half_th = 0.5 * float(thickness_m)

    sub = nt.nodes.new("ShaderNodeMath"); sub.operation = 'SUBTRACT'
    links.new(pcomp, sub.inputs[0])
    sub.inputs[1].default_value = float(target)

    absP = nt.nodes.new("ShaderNodeMath"); absP.operation = 'ABSOLUTE'
    links.new(sub.outputs[0], absP.inputs[0])

    cmpP = nt.nodes.new("ShaderNodeMath"); cmpP.operation = 'LESS_THAN'
    cmpP.inputs[1].default_value = float(half_th)
    links.new(absP.outputs[0], cmpP.inputs[0])

    gate = nt.nodes.new("ShaderNodeMath"); gate.operation = 'MULTIPLY'
    links.new(cmpN.outputs[0], gate.inputs[0])
    links.new(cmpP.outputs[0], gate.inputs[1])

    val_id = nt.nodes.new("ShaderNodeValue"); val_id.outputs[0].default_value = float(cid)
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = 'MULTIPLY'
    links.new(val_id.outputs[0], mul.inputs[0])
    links.new(gate.outputs[0], mul.inputs[1])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    links.new(mul.outputs[0], comb.inputs["X"])
    links.new(mul.outputs[0], comb.inputs["Y"])
    links.new(mul.outputs[0], comb.inputs["Z"])

    links.new(comb.outputs["Vector"], em.inputs["Color"])
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

# =========================================================
# MAIN
# =========================================================
def main():
    random.seed()

    ensure_dir(OUT_DIR)
    rgb_dir      = os.path.join(OUT_DIR, "rgb_png");    ensure_dir(rgb_dir)
    mask_dir     = os.path.join(OUT_DIR, "mask_exr");   ensure_dir(mask_dir)
    depth_dir    = os.path.join(OUT_DIR, "depth_exr");  ensure_dir(depth_dir)
    depth_npy_dir = os.path.join(OUT_DIR, "depth_npy"); ensure_dir(depth_npy_dir)

    meta_path = os.path.join(OUT_DIR, META_NAME)
    with open(meta_path, "w") as f:
        f.write("")

    setup_render_settings()

    hdri_files = list_hdris(HDRI_DIR)
    hdri_plan  = make_hdri_plan(hdri_files, N_SAMPLES)
    bg_node, mapping_node, env_node = setup_world_hdri(hdri_plan[0])

    base = bpy.data.objects.get(BASE_OBJ)
    if base is None:
        raise RuntimeError(f"Missing base object: {BASE_OBJ}")

    axis = detect_length_axis_local(base)
    axis_name = ["X", "Y", "Z"][axis]
    print(f"✅ Detected cable length axis (local): {axis_name}")

    cam, light = ensure_camera_and_light()

    # collect objects: only those needed
    cable_objs = []
    for n in set(list(CLASS_ID.keys()) + [BASE_OBJ]):
        o = bpy.data.objects.get(n)
        if o and o.type == "MESH":
            cable_objs.append(o)
    if not cable_objs:
        raise RuntimeError("No cable mesh objects found. Check names in CLASS_ID / BASE_OBJ.")

    root = ensure_root_empty("CableRoot", base_obj=base)
    parent_to_root(root, cable_objs)
    root_scale_store = store_root_scale(root)
    if base.parent != root:
        raise RuntimeError("BASE_OBJ is not parented to CableRoot -> scaling will break alignment.")

    mask_mats = {}
    for obj_name, cid in CLASS_ID.items():
        o = bpy.data.objects.get(obj_name)
        if o is None:
            print("⚠️ Missing object for mask:", obj_name)
            continue
        mask_mats[obj_name] = make_endcap_only_mask_material(
            name=f"MAT_MASK_{cid:03d}",
            cid=float(cid),
            obj=o,
            axis=axis,
            end_sign=END_SIGN,
            thickness_m=ENDCAP_THICKNESS_M,
            angle_deg=ENDCAP_ANGLE_DEG
        )

    depth_mat = make_depth_material()
    orig_store = store_original_materials(cable_objs)
    scn = bpy.context.scene

    for i in range(N_SAMPLES):
        ok = False
        debug_last = {}
        tries = 0
        s = 1.0
        cam_info = {}
        hdri_info = {}

        for t in range(MAX_TRIES):
            tries = t + 1
            restore_root_scale(root, root_scale_store)
            s = random.uniform(*SCALE_RANGE)
            root.scale = (s, s, s)

            cam_info  = random_camera_pose_axis(cam, base, axis, END_SIGN)
            hdri_info = randomize_hdri(bg_node, mapping_node, env_node, hdri_plan[i])

            # ---- MASK first ----
            set_eevee_samples(EEVEE_SAMPLES_DATA)
            set_color_management_data()
            scn.render.film_transparent = True
            light.hide_render = True

            for o in cable_objs:
                if o.name in mask_mats:
                    o.hide_render = False
                    assign_single_material(o, mask_mats[o.name])
                else:
                    o.hide_render = True

            mask_path = os.path.join(mask_dir, f"mask_{i:04d}.exr")
            render_exr(mask_path)

            for o in cable_objs:
                o.hide_render = False

            ok, debug_last = mask_quality_ok(
                mask_path,
                min_fg_frac=0.01,
                min_bbox_frac=0.08,
                margin_frac=0.03
            )

            if ok:
                break
            else:
                try:
                    os.remove(mask_path)
                except Exception:
                    pass

        if not ok:
            print(f"⚠️ sample {i} failed after {MAX_TRIES} tries, last={debug_last}")
            continue

        # ---- RGB ----
        set_eevee_samples(EEVEE_SAMPLES_RGB)
        set_color_management_rgb()
        scn.render.film_transparent = False

        if not RGB_DISABLE_EXTRA_LIGHT:
            light.hide_render = False
            tgt = endcap_center_world_axis(base, axis, END_SIGN)
            randomize_key_light(light, tgt)
        else:
            light.hide_render = True

        restore_materials(orig_store)

        rough_info = {}
        if ENABLE_ROUGHNESS_VARIATION:
            rough_info = randomize_roughness_variation_for_objs(cable_objs)

        render_png(os.path.join(rgb_dir, f"rgb_{i:04d}.png"))

        # ---- DEPTH (BASE only) ----
        set_eevee_samples(EEVEE_SAMPLES_DATA)
        set_color_management_data()
        scn.render.film_transparent = True
        light.hide_render = True

        for o in cable_objs:
            o.hide_render = (o.name != BASE_OBJ)
            if o.name == BASE_OBJ:
                assign_single_material(o, depth_mat)

        depth_exr_path = os.path.join(depth_dir, f"depth_{i:04d}.exr")
        depth_npy_path = os.path.join(depth_npy_dir, f"depth_{i:04d}.npy")
        render_exr(depth_exr_path)

        # save a npy copy for downstream without needing EXR deps
        # clip far values to 0 to drop background/invalid depths (configurable via DEPTH_CLIP_MAX meters)
        try:
            clip_max = float(os.getenv("DEPTH_CLIP_MAX", "5.0"))
            d_px, _, _ = _load_exr_as_array(depth_exr_path)
            d_ch = d_px[..., 0] if d_px.ndim == 3 else d_px
            if clip_max > 0:
                d_ch = np.where(d_ch > clip_max, 0.0, d_ch)
            np.save(depth_npy_path, d_ch.astype(np.float32))
        except Exception as e:
            print(f"⚠️ failed to convert depth exr to npy: {depth_exr_path} -> {e}")

        for o in cable_objs:
            o.hide_render = False

        # ---- META ----
        camK = get_camera_intrinsics(cam, scn)
        K_cv = K_from_cam_and_scene(cam, scn)
        R_cv, t_cv = mat4_to_R_t_opencv(cam)

        cam_pos = cam.matrix_world.to_translation()
        cam_rot = cam.matrix_world.to_euler()
        cam_mat = cam.matrix_world

        rec = {
            "idx": i,
            "rgb":   f"rgb_png/rgb_{i:04d}.png",
            "mask":  f"mask_exr/mask_{i:04d}.exr",
            "depth": f"depth_exr/depth_{i:04d}.exr",
            "root_scale": float(s),
            "tries": int(tries),
            "mask_qc": debug_last,

            "end_sign": int(END_SIGN),
            "axis_local": axis_name,

            "camera": camK,
            "camera_sample": cam_info,

            "opencv": {"K": K_cv, "R": R_cv, "t": t_cv},

            "camera_pose_blender": {
                "position": [float(cam_pos.x), float(cam_pos.y), float(cam_pos.z)],
                "rotation_euler_rad": [float(cam_rot.x), float(cam_rot.y), float(cam_rot.z)],
                "matrix_world_4x4": [[float(v) for v in row] for row in cam_mat],
            },

            "phone_camera": {
                "sensor_width_mm": float(PHONE_SENSOR_WIDTH_MM),
                "lens_range_mm": [float(PHONE_LENS_RANGE_MM[0]), float(PHONE_LENS_RANGE_MM[1])],
                "dist_range_m": [float(DIST_RANGE_M[0]), float(DIST_RANGE_M[1])],
            },

            "endcap_mask": {
                "thickness_m": float(ENDCAP_THICKNESS_M),
                "angle_deg": float(ENDCAP_ANGLE_DEG),
            },

            "rgb_roughness_variation": rough_info,
            **hdri_info,

            # Physical diameter anchors (mm)
            "outer_diameter_mm": float(OUTER_DIAMETER_MM),
            "insulation_diameter_mm": float(INSULATION_DIAMETER_MM),
            "conductor_diameter_mm": float(CONDUCTOR_DIAMETER_MM),
        }

        with open(meta_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        print(f"✅ {i+1}/{N_SAMPLES} done (tries={tries})")

    restore_materials(orig_store)
    restore_root_scale(root, root_scale_store)
    light.hide_render = False
    set_eevee_samples(EEVEE_SAMPLES_RGB)
    print("🎉 Done:", OUT_DIR)
    print("📝 Meta:", meta_path)

main()