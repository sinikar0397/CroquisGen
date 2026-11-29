"""Bridge from the app's PerceptionResult to this package's PoseFrame.

The S1-S4 pipeline was written for photographs: S1 detects keypoints with
RTMPose, S2 fits a metric 3D skeleton, S3 solves the static load, and S4 turns
the result into strokes. S1 and S2 are far too slow for a webcam frame, and this
module is what lets S3 and S4 run there without them - MediaPipe already supplies
what S1 and S2 were there to produce.

**3D mode from MediaPipe's own metres.** MediaPipe gives metric landmarks
(pose_world) alongside the 2D ones, but centred on the hips, while
BodyView.proj divides by z as a distance from the camera. The only unknown is
therefore the translation that puts the body at its true depth: three
parameters, fitted here by _place_in_camera, not S2's full solve over bone
lengths, depth signs and joint limits. With joints3d filled, s3_load.static_load
runs on it and S4 gets the terms that read as zero in 2D mode - effort, support,
the muscle-side bow on the rhythm lines, and the depth-ordered line weights
(near, front/behind accents).

What this still is not S2: the bone lengths are MediaPipe's, not fitted to a
height prior, and nothing searches depth flips or label swaps. A pose the network
reads inside-out stays inside-out. The guard is reprojection - when the fitted
translation does not put the metric skeleton back on the 2D landmarks, the frame
drops to 2D mode rather than drawing a confident wrong depth order.

**What that guard does not cover.** It catches a placement that failed, not a
depth that is wrong. Mirroring every depth about the hips reprojects just as well
(measured: 3.4 px against 5.9 px for the unmirrored one on the same pose), since
the translation fit absorbs most of the difference. We take MediaPipe's
convention at face value - +z away from the camera, matching the sign of the 2D
landmarks' own z and PoseFrame's "z forward". If the front/behind accents come
out backwards on a real webcam, that assumption is where to look, and the fix is
one sign here rather than anything in S4.

Confidences below config.MIN_VISIBILITY are zeroed rather than passed through.
S4 treats a zero-confidence joint as missing and leaves it out, which is the
house rule: a limb the model invented draws an angle the subject never made.
"""
from __future__ import annotations

import numpy as np

from core import config
from core.landmarks import (
    L_EAR, L_EYE, L_HEEL, L_INDEX, L_PINKY, NOSE, R_EAR, R_EYE, R_HEEL, R_INDEX, R_PINKY,
)
from core.types import PerceptionResult

from .poseframe import PoseFrame
from .skeleton import IDX, J

# MediaPipe pose index -> canonical joint name. Imported from core.landmarks so
# the two layouts stay described in one place each.
_DIRECT: dict[int, str] = {
    NOSE: "nose", L_EYE: "leye", R_EYE: "reye", L_EAR: "lear", R_EAR: "rear",
    11: "lsho", 12: "rsho", 13: "lelb", 14: "relb", 15: "lwri", 16: "rwri",
    23: "lhip", 24: "rhip", 25: "lknee", 26: "rknee", 27: "lank", 28: "rank",
    L_HEEL: "lheel", R_HEEL: "rheel", 31: "lbigtoe", 32: "rbigtoe",
}
# The canonical hand point is the middle-finger MCP, which the pose model does
# not have; the midpoint of its index and pinky extremities sits close enough for
# a 5 cm bone.
_HAND_FROM = {"lhand": (L_INDEX, L_PINKY), "rhand": (R_INDEX, R_PINKY)}
# No small toe in MediaPipe's 33 points, and no joint between the face points and
# the crown. Both are derived or left missing.
_FACE = ("nose", "leye", "reye", "lear", "rear")
# A placed skeleton has to reproject onto the 2D landmarks within this fraction of
# the figure's height in the image, or the frame stays in 2D mode. Generous: the
# point is to catch a placement that failed, not to grade MediaPipe's metres.
_MAX_REPROJ_FRAC = 0.08


def _canonical_conf(visibility: np.ndarray | None, n: int) -> np.ndarray:
    """MediaPipe's per-landmark visibility -> canonical (J,) conf, 0 = missing."""
    conf = (np.ones(n, dtype=np.float32) if visibility is None
            else np.asarray(visibility, dtype=np.float32))
    conf = np.where(conf >= config.MIN_VISIBILITY, conf, 0.0)

    c = np.zeros(J, dtype=np.float32)
    for source, name in _DIRECT.items():
        c[IDX[name]] = conf[source]
    for name, (a, b) in _HAND_FROM.items():
        c[IDX[name]] = min(conf[a], conf[b])
    c[IDX["neck"]] = min(c[IDX["lsho"]], c[IDX["rsho"]])
    c[IDX["pelvis"]] = min(c[IDX["lhip"]], c[IDX["rhip"]])
    c[IDX["head"]] = 0.5 * float(np.mean(c[[IDX[n] for n in _FACE]]))  # derived: lower trust
    return c


def _remap(values: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """MediaPipe's 33 rows -> canonical J rows. Dimension-agnostic, so the 2D
    pixels and the metric 3D landmarks get the same joint layout and the same
    derived centres.

    Centres the way skeleton._derive_centres does it for the RTMPose layouts.
    Repeated here rather than called because that helper also fills the slots
    this layout has no source for.
    """
    out = np.zeros((J, values.shape[1]), dtype=np.float32)
    for source, name in _DIRECT.items():
        out[IDX[name]] = values[source]
    for name, (a, b) in _HAND_FROM.items():
        out[IDX[name]] = (values[a] + values[b]) / 2

    out[IDX["neck"]] = (out[IDX["lsho"]] + out[IDX["rsho"]]) / 2
    out[IDX["pelvis"]] = (out[IDX["lhip"]] + out[IDX["rhip"]]) / 2

    face = [IDX[n] for n in _FACE]
    weights = conf[face][:, None] + 1e-6
    centre = (out[face] * weights).sum(0) / weights.sum()
    out[IDX["head"]] = centre + (centre - out[IDX["neck"]]) * 0.35  # push toward the crown
    return out


def to_canonical(pose: np.ndarray, visibility: np.ndarray | None,
                 size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """MediaPipe's 33 normalised landmarks -> canonical (J,2) px and (J,) conf."""
    width, height = size
    conf = _canonical_conf(visibility, len(pose))
    px = pose[:, :2] * np.array([width, height], dtype=np.float32)
    return _remap(px, conf), conf


def _place_in_camera(hip_centred: np.ndarray, uv: np.ndarray, weight: np.ndarray,
                     K: np.ndarray) -> tuple[np.ndarray, float]:
    """Hip-centred metric joints -> camera frame, by fitting the translation only.

    u = fx*(X+tx)/(Z+tz) + cx, and the same in v: three unknowns against 2J
    weighted reprojection residuals. Gauss-Newton from a scale-ratio start,
    which is already close enough that this converges in a handful of steps.

    Returns the placed joints and the median reprojection error in px, which is
    the caller's only way to tell a good placement from a bad one.
    """
    X = np.asarray(hip_centred, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    f = np.array([K[0, 0], K[1, 1]])
    c = K[:2, 2]

    # Start: the metre-to-pixel ratio about the weighted centroid gives tz, and
    # the centroid's own camera ray then gives tx and ty.
    total = w.sum()
    Xc = (X * w[:, None]).sum(0) / total
    uc = (uv * w[:, None]).sum(0) / total
    spread_m = float((np.linalg.norm(X - Xc, axis=1) * w).sum() / total)
    spread_px = float((np.linalg.norm(uv - uc, axis=1) * w).sum() / total)
    tz = f[0] * spread_m / max(spread_px, 1e-6)
    t = np.r_[(uc - c) / f * tz - Xc[:2], tz - Xc[2]]

    zero = np.zeros(len(X))
    for _ in range(8):
        P = X + t
        z = np.maximum(P[:, 2], 0.1)
        proj = P[:, :2] / z[:, None] * f + c
        jac = np.vstack([
            np.stack([f[0] / z, zero, -(proj[:, 0] - c[0]) / z], 1) * w[:, None],
            np.stack([zero, f[1] / z, -(proj[:, 1] - c[1]) / z], 1) * w[:, None],
        ])
        residual = np.r_[(proj[:, 0] - uv[:, 0]) * w, (proj[:, 1] - uv[:, 1]) * w]
        step = np.linalg.lstsq(jac, -residual, rcond=None)[0]
        t = t + step
        if np.abs(step).max() < 1e-4:
            break

    P = X + t
    proj = P[:, :2] / np.maximum(P[:, 2], 0.1)[:, None] * f + c
    err = np.linalg.norm(proj - uv, axis=1)[w > 0]
    return P, float(np.median(err)) if len(err) else np.inf


def _add_3d(frame: PoseFrame, pose_world: np.ndarray) -> None:
    """Fill the S2 and S3 fields from MediaPipe's metres, or leave 2D mode alone.

    Imported here rather than at module scope because the app imports this module
    eagerly and the placeholder engine must not pay for loading S3 and S4.
    """
    from .s3_load import static_load
    from .s4_gesture import default_K

    conf = frame.conf
    valid = conf > 0.0
    if valid.sum() < 6:  # too little to fit a translation against
        return

    K = default_K(frame.img_hw)
    # shortcut: MediaPipe's depth sign is taken as given (+z away from the camera) and the
    # reprojection gate below cannot detect a mirrored one. Check the front/behind accents on a
    # real webcam; if they are inverted, negate the z column here.
    joints3d, err = _place_in_camera(_remap(np.asarray(pose_world, np.float32), conf),
                                     frame.kpts2d, np.where(valid, conf, 0.0), K)
    body_px = float(np.ptp(frame.kpts2d[valid, 1])) or float(frame.img_hw[0])
    if (not np.isfinite(joints3d).all() or joints3d[valid, 2].min() < 0.2
            or err > _MAX_REPROJ_FRAC * body_px):
        return  # a bad placement draws a confident wrong depth order; 2D is honest

    frame.joints3d = joints3d.astype(np.float32)
    frame.valid3d = valid
    frame.camera_K = K
    frame.s2_backend = "mediapipe_world"
    frame.s2_info = {"reproj_px_median": round(err, 2)}
    try:
        static_load(frame)
    except Exception as exc:  # noqa: BLE001 - 3D S4 is still worth drawing without S3
        frame.spine3d = None  # S4 interpolates the spine itself; effort and support stay 0
        frame.s2_info["s3_error"] = f"{type(exc).__name__}: {exc}"


def pose_frame(result: PerceptionResult, size: tuple[int, int],
               body_height_m: float = config.BODY_HEIGHT_M,
               pose_world: np.ndarray | None = None) -> PoseFrame | None:
    """A PoseFrame for S4, or None when there is nobody to draw.

    img_hw follows the requested render size, not the capture size, so the
    strokes come back in the canvas's own pixels and need no rescaling.

    3D mode needs metric landmarks: `pose_world` overrides result.pose_world so
    the caller can hand over a temporally smoothed copy (MediaPipe's raw depth
    jitters enough to flicker the front/behind accents). Pass config.S4_USE_3D
    as False to stay in 2D mode.
    """
    if result.pose is None:
        return None
    kpts2d, conf = to_canonical(result.pose, result.pose_visibility, size)
    if conf[IDX["neck"]] <= 0.0 or conf[IDX["pelvis"]] <= 0.0:
        return None  # no trunk, so no spine and no line of action
    frame = PoseFrame(
        img_hw=(size[1], size[0]),
        kpts2d=kpts2d,
        conf=conf,
        s1_layout="mediapipe33",
        body_height_m=body_height_m,
    )
    world = result.pose_world if pose_world is None else pose_world
    if config.S4_USE_3D and world is not None:
        _add_3d(frame, world)
    return frame
