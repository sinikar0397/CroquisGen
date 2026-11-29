"""The S4 gesture-croquis engine in the live loop, and the adapter feeding it.

No camera, no models: synthetic MediaPipe landmarks go through
gesture_croquis.realtime into s4_gesture.build_croquis.

    python -m pytest tests -q -k croquis
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import config  # noqa: E402
from core.landmarks import L_ELBOW, L_SHOULDER, L_WRIST, NOSE  # noqa: E402
from core.types import PerceptionResult, Style, Target  # noqa: E402
from gesture_croquis import realtime  # noqa: E402
from gesture_croquis.skeleton import IDX  # noqa: E402
from render.registry import get_renderer  # noqa: E402

from test_pipeline import make_pose  # noqa: E402  (same directory)

SIZE = (320, 240)


@pytest.fixture
def s4_engine(monkeypatch):
    monkeypatch.setattr(config, "GESTURE_CROQUIS_ENGINE", "s4")


@pytest.fixture(autouse=True)
def flat_paper(monkeypatch):
    """Paper grain differs every call by design, so two renders of the same pose
    are never pixel-equal. These tests are about what gets drawn, not the page;
    render.base has the grain's own tests."""
    monkeypatch.setattr(config, "PAPER_GRAIN", 0)


def body(visibility=None) -> PerceptionResult:
    return PerceptionResult(
        width=SIZE[0], height=SIZE[1], timestamp_ms=0, pose=make_pose(),
        pose_visibility=np.ones(33, dtype=np.float32) if visibility is None else visibility)


def _world_from(pose: np.ndarray, distance_m: float = 2.7) -> np.ndarray:
    """Hip-centred metres that project exactly onto the 2D landmarks of `pose`.

    One flat figure at a single depth - enough to exercise the adapter, and it
    makes the expected reprojection error zero. MediaPipe's own output is not flat.
    """
    from gesture_croquis.s4_gesture import default_K

    K = default_K((SIZE[1], SIZE[0]))
    px = pose[:, :2] * np.array(SIZE, dtype=np.float32)
    xy = (px - K[:2, 2]) / np.array([K[0, 0], K[1, 1]]) * distance_m
    world = np.c_[xy, np.zeros(len(pose))].astype(np.float32)
    return (world - world[[23, 24]].mean(0)).astype(np.float32)  # MediaPipe centres on the hips


def _with_world(world: np.ndarray) -> PerceptionResult:
    result = body()
    result.pose_world = world
    return result


def _mask() -> np.ndarray:
    """Person probability covering the fixture's body, big enough to pass the
    1%-of-frame area filter in silhouette_contours."""
    mask = np.zeros((SIZE[1], SIZE[0]), dtype=np.float32)
    x0, x1 = int(0.34 * SIZE[0]), int(0.66 * SIZE[0])
    y0, y1 = int(0.14 * SIZE[1]), int(0.97 * SIZE[1])
    mask[y0:y1, x0:x1] = 1.0
    return mask


def _ink(image: np.ndarray) -> int:
    """Pixels that differ from blank paper, i.e. how much was drawn."""
    off_paper = np.abs(image.astype(int) - np.array(config.PAPER_COLOR)).sum(2)
    return int((off_paper > 12).sum())


def _render(result: PerceptionResult) -> np.ndarray:
    """One render with the hysteresis state reset, so two calls are comparable."""
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    renderer._loa_name = None
    return renderer.render(result, Target.FULL_BODY, SIZE)


# --- the adapter ----------------------------------------------------------

def test_landmarks_land_on_the_right_canonical_joints():
    pose = make_pose()
    kpts, conf = realtime.to_canonical(pose, np.ones(33, np.float32), SIZE)
    expected = pose[L_SHOULDER, :2] * np.array(SIZE, np.float32)
    assert np.allclose(kpts[IDX["lsho"]], expected)
    assert np.allclose(kpts[IDX["nose"]], pose[NOSE, :2] * np.array(SIZE, np.float32))
    assert conf[IDX["lsho"]] == 1.0


def test_centres_are_derived():
    kpts, conf = realtime.to_canonical(make_pose(), np.ones(33, np.float32), SIZE)
    assert np.allclose(kpts[IDX["neck"]],
                       (kpts[IDX["lsho"]] + kpts[IDX["rsho"]]) / 2)
    assert np.allclose(kpts[IDX["pelvis"]],
                       (kpts[IDX["lhip"]] + kpts[IDX["rhip"]]) / 2)
    # The crown sits above the face, i.e. further from the neck (smaller y).
    assert kpts[IDX["head"]][1] < kpts[IDX["nose"]][1]
    assert conf[IDX["head"]] < conf[IDX["nose"]], "derived joints get lower trust"


def test_joints_below_min_visibility_are_dropped():
    """S4 leaves out zero-confidence joints, which is the house rule."""
    visibility = np.ones(33, dtype=np.float32)
    visibility[[L_ELBOW, L_WRIST]] = config.MIN_VISIBILITY - 0.1
    _, conf = realtime.to_canonical(make_pose(), visibility, SIZE)
    assert conf[IDX["lelb"]] == 0.0 and conf[IDX["lwri"]] == 0.0
    assert conf[IDX["relb"]] > 0.0, "the confident side survives"


def test_smalltoe_has_no_source_and_stays_missing():
    _, conf = realtime.to_canonical(make_pose(), np.ones(33, np.float32), SIZE)
    assert conf[IDX["lsmalltoe"]] == 0.0 and conf[IDX["rsmalltoe"]] == 0.0


def test_pose_frame_uses_the_render_size_not_the_capture_size():
    """Strokes come back in canvas pixels, so img_hw follows the canvas."""
    result = PerceptionResult(width=1280, height=720, timestamp_ms=0, pose=make_pose(),
                              pose_visibility=np.ones(33, dtype=np.float32))
    frame = realtime.pose_frame(result, SIZE)
    assert frame.img_hw == (SIZE[1], SIZE[0])


def test_pose_frame_is_none_without_a_pose():
    assert realtime.pose_frame(
        PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0), SIZE) is None


def test_pose_frame_is_none_without_a_trunk():
    """No shoulders or hips means no spine and no line of action."""
    visibility = np.ones(33, dtype=np.float32)
    visibility[[11, 12]] = 0.0  # both shoulders
    assert realtime.pose_frame(body(visibility), SIZE) is None


# --- the engine through the renderer contract -----------------------------

def test_s4_honours_the_render_contract(s4_engine):
    image = get_renderer(Style.GESTURE_CROQUIS).render(body(), Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)
    assert image.dtype == np.uint8
    assert image.std() > 1.0, "nothing was drawn"


def test_s4_draws_something_other_than_the_placeholder(s4_engine, monkeypatch):
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    with_s4 = renderer.render(body(), Target.FULL_BODY, SIZE)
    assert renderer.last_s4_error is None, renderer.last_s4_error
    monkeypatch.setattr(config, "GESTURE_CROQUIS_ENGINE", "placeholder")
    placeholder = renderer.render(body(), Target.FULL_BODY, SIZE)
    assert not np.array_equal(with_s4, placeholder)


def test_s4_falls_back_to_the_placeholder_without_a_pose(s4_engine):
    """An empty frame is normal; blank paper, no exception."""
    empty = PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0)
    image = get_renderer(Style.GESTURE_CROQUIS).render(empty, Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)


def test_hand_target_stays_on_the_placeholder(s4_engine):
    """Every S4 stage is about a body; there is no hand path."""
    hand = np.linspace(0.4, 0.6, 21 * 3).reshape(21, 3).astype(np.float32)
    result = PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0, hand=hand)
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    image = renderer.render(result, Target.HAND, SIZE)
    assert image.std() > 1.0, "the hand should still be drawn"


def test_an_s4_failure_is_recorded_and_degrades(s4_engine, monkeypatch):
    """A renderer that raises would kill the render thread."""
    from gesture_croquis import s4_gesture

    def explode(*_args, **_kwargs):
        raise ValueError("no valid line-of-action chain")

    monkeypatch.setattr(s4_gesture, "build_croquis", explode)
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    image = renderer.render(body(), Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)
    assert "no valid line-of-action chain" in renderer.last_s4_error


def test_s4_is_the_default_engine():
    assert config.GESTURE_CROQUIS_ENGINE == "s4"


def test_the_placeholder_still_renders_when_selected(monkeypatch):
    """The escape hatch --placeholder selects, and S4 falls back to."""
    monkeypatch.setattr(config, "GESTURE_CROQUIS_ENGINE", "placeholder")
    image = get_renderer(Style.GESTURE_CROQUIS).render(body(), Target.FULL_BODY, SIZE)
    assert image.shape == (SIZE[1], SIZE[0], 3)
    assert image.std() > 1.0


def test_neither_renderer_declares_itself_stateless():
    """Both carry frame-to-frame state, so the render stage stays on one thread.

    The gesture renderer remembers the previous line of action and smooths depth;
    the constructive one smooths landmarks and holds a body-type choice.
    """
    assert get_renderer(Style.GESTURE_CROQUIS).stateless is False
    assert get_renderer(Style.CONSTRUCTIVE).stateless is False


# --- 3D mode from MediaPipe's metres --------------------------------------

def test_the_translation_fit_recovers_a_known_placement():
    """_place_in_camera's only job: put hip-centred metres at the right depth."""
    from gesture_croquis.s4_gesture import default_K

    hw = (SIZE[1], SIZE[0])
    K = default_K(hw)
    world = np.random.default_rng(0).normal(0, 0.35, (28, 3)).astype(np.float64)
    truth = np.array([0.12, -0.05, 3.4])  # the translation to recover
    placed = world + truth
    uv = placed[:, :2] / placed[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]

    fitted, err = realtime._place_in_camera(world, uv, np.ones(len(world)), K)
    assert err < 0.01, f"reprojection should be exact, got {err} px"
    assert np.allclose(fitted, placed, atol=1e-3)


def test_metric_landmarks_put_the_frame_in_3d_mode():
    frame = realtime.pose_frame(_with_world(_world_from(make_pose())), SIZE)
    assert frame.joints3d is not None, "pose_world should have placed the skeleton"
    assert frame.joints3d[frame.valid3d, 2].min() > 0.2, "the body is in front of the camera"
    assert frame.s2_info["reproj_px_median"] < 1.0
    assert frame.joint_effort, "S3 should have run on the placed skeleton"
    assert "s3_error" not in frame.s2_info, frame.s2_info.get("s3_error")


def test_a_frame_without_metric_landmarks_stays_in_2d():
    """MediaPipe always supplies pose_world, but render_still and the tests need not."""
    assert realtime.pose_frame(body(), SIZE).joints3d is None


def test_3d_mode_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "S4_USE_3D", False)
    assert realtime.pose_frame(_with_world(_world_from(make_pose())), SIZE).joints3d is None


def test_an_unplaceable_skeleton_degrades_to_2d():
    """Metres that cannot reproject onto the 2D landmarks must not set a depth order."""
    world = _world_from(make_pose())
    world[:, :2] = world[::-1, :2]  # same depths, shuffled image positions
    assert realtime.pose_frame(_with_world(world), SIZE).joints3d is None


def test_the_line_of_action_is_carried_to_the_next_frame(s4_engine, monkeypatch):
    """Without prefer_loa, near-equal candidate chains swap the heaviest line."""
    from gesture_croquis import s4_gesture

    renderer = get_renderer(Style.GESTURE_CROQUIS)
    renderer._loa_name = None
    renderer.render(body(), Target.FULL_BODY, SIZE)
    assert renderer._loa_name, "the chain that won should be remembered"

    seen = {}
    real = s4_gesture.build_croquis

    def spy(frame, **kwargs):
        seen["prefer_loa"] = kwargs.get("prefer_loa")
        return real(frame, **kwargs)

    monkeypatch.setattr(s4_gesture, "build_croquis", spy)
    renderer.render(body(), Target.FULL_BODY, SIZE)
    assert seen["prefer_loa"] == renderer._loa_name


def test_an_empty_frame_forgets_the_remembered_chain(s4_engine):
    """Otherwise the next person inherits the last one's line of action."""
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    renderer.render(body(), Target.FULL_BODY, SIZE)
    renderer.render(PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0),
                    Target.FULL_BODY, SIZE)
    assert renderer._loa_name is None


# --- the body contour under the strokes -----------------------------------

def test_the_contour_is_off_by_default(s4_engine):
    """A mask must change nothing unless --contour asked for it."""
    assert config.S4_CONTOUR is False
    masked = body()
    masked.segmentation = _mask()
    assert np.array_equal(_render(masked), _render(body()))


def test_contour_draws_it_under_the_s4_strokes(s4_engine, monkeypatch):
    """Before this the mask was computed every frame and the S4 path binned it."""
    monkeypatch.setattr(config, "S4_CONTOUR", True)
    masked = body()
    masked.segmentation = _mask()
    assert _ink(_render(masked)) > _ink(_render(body())), "the mask added no contour"
    assert get_renderer(Style.GESTURE_CROQUIS).last_s4_error is None


def test_the_placeholder_keeps_its_own_contour(monkeypatch):
    """Which is why a contour with the flag off means S4 fell back on that frame."""
    monkeypatch.setattr(config, "GESTURE_CROQUIS_ENGINE", "placeholder")
    monkeypatch.setattr(config, "S4_CONTOUR", False)
    masked = body()
    masked.segmentation = _mask()
    assert _ink(_render(masked)) > _ink(_render(body()))


def test_the_line_of_action_takes_its_colour_from_config(s4_engine, monkeypatch):
    """S4 hardcodes a red LOA; it was the one colour in the croquis not from config."""
    from gesture_croquis import s4_gesture

    monkeypatch.setattr(config, "LOA_COLOR", (0, 255, 0))
    image = _render(body()).astype(int)
    near = lambda bgr: bool((np.abs(image - np.array(bgr)).sum(2) < 40).any())
    assert near((0, 255, 0)), "the line of action ignored config.LOA_COLOR"
    assert not near(s4_gesture.LOA_COLOR), "S4's own red leaked through"


def test_the_paper_is_the_configured_colour(s4_engine):
    """The croquis background must be config.PAPER_COLOR, not S4's preview default."""
    image = _render(body())
    assert tuple(int(v) for v in image[2, 2]) == tuple(config.PAPER_COLOR)


def test_the_hand_target_gets_no_contour(s4_engine):
    """The mask is the body's, at body scale; the hand target zooms the hand."""
    hand = np.linspace(0.4, 0.6, 21 * 3).reshape(21, 3).astype(np.float32)
    plain = PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0, hand=hand)
    masked = PerceptionResult(width=SIZE[0], height=SIZE[1], timestamp_ms=0, hand=hand,
                              segmentation=_mask())
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    assert np.array_equal(renderer.render(plain, Target.HAND, SIZE),
                          renderer.render(masked, Target.HAND, SIZE))


def test_depth_smoothing_lags_a_jump(s4_engine):
    """Raw pose_world depth jitters enough to flicker the front/behind accents."""
    renderer = get_renderer(Style.GESTURE_CROQUIS)
    renderer._world = None
    first = _world_from(make_pose())
    assert np.allclose(renderer._smooth_world(_with_world(first)), first), "no history yet"
    jumped = first + 1.0
    smoothed = renderer._smooth_world(_with_world(jumped))
    assert np.all(smoothed < jumped) and np.all(smoothed > first)
