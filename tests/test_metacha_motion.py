"""Small input fixtures for the optional head binding and recorded curve pipeline."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openhuman.anim_driver.cmu import read_bvh
from openhuman.anim_driver.facial_transfer import _blink_anny
from openhuman.anim_driver.head_rig import facial_inputs
from openhuman.anim_driver.performance import expression_probe, facial_clip, timeline
from openhuman.calibration.checks import fingerprint
from openhuman.core.teeth import oral_asset
from scripts.compile_metacha_face import reviewed, rigid_motion


def test_approved_binding_must_match_image_and_source(tmp_path):
    from metacha_creature_calibration.calibration.anny_head import snapshot
    from metacha_creature_calibration.calibration.workflow import review

    def packet(mouth):
        np.savez(tmp_path/"head_binding.npz", mouth=mouth)
        (tmp_path/"binding.png").write_bytes(b"fixture")
        report = dict(format="metacha.head-binding/1", status="REVIEW", snapshot=snapshot(tmp_path))
        (tmp_path/"report.json").write_text(json.dumps(report))
        review(tmp_path, "PASS", "Test fixture only")

    packet(fingerprint(oral_asset()))
    assert reviewed(tmp_path)["mouth"].item() == fingerprint(oral_asset())
    (tmp_path/"binding.png").write_bytes(b"edited")
    with pytest.raises(ValueError, match="stale"):
        reviewed(tmp_path)
    with pytest.raises(ValueError, match="snapshot"):
        review(tmp_path, "PASS", "stale")
    packet("different-asset")
    with pytest.raises(ValueError, match="oral asset"):
        reviewed(tmp_path)


def test_jaw_fit_with_off_origin_pivot():
    p = np.array([.001, 1.48, .071])
    v = np.array([[0., 1.45, .14], [.02, 1.44, .13], [-.02, 1.44, .13], [0., 1.41, .11]])
    vector = np.array([.003, -.01, .004, .3, .05, -.004])
    delta = Rotation.from_euler("xyz", vector[3:]).apply(v-p)+p+vector[:3]-v
    np.testing.assert_allclose(rigid_motion(v, delta, p), vector, atol=1.e-10)


def test_eyelid_closure_tracks_edited_height_and_excludes_eye():
    weights = np.array([[0., 1.]]*4 + [[1., 0.]])
    for height in (.004, .008):
        v = np.array([[.015, 0., 0.], [.047, 0., 0.], [.03, height, 0.], [.03, -.004, 0.], [.03, height, 0.]])
        _blink_anny(v, SimpleNamespace(default_skin_weights=weights), np.arange(4), .972, head=1)
        assert 0. < v[2, 1]-v[3, 1] < .0004
        np.testing.assert_array_equal(v[-1], [.03, height, 0.])


def test_capture_masks_and_diagnostic_clip(tmp_path):
    names = ["jawOpen", "jawLeft", "jawRight", "mouthClose", "tongueOut", "eyeBlinkLeft",
             "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight", "jawForward"]
    clip = expression_probe(names)
    restored = facial_clip(clip.save(tmp_path/"probe.json"), names)
    rig = SimpleNamespace(schema=SimpleNamespace(gui_control_names=names))
    fps, curves, path, pose = timeline(rig, restored)
    assert fps == 24 and len(curves) == 73 and path is None and pose is None
    assert not curves[[0, -1]].any()
    assert curves[42, 3] == 1. and curves[58, 4] == 1.
    # GUI closure is normalized once, then multiplied by aperture in the PSD.
    x = np.zeros((2, len(names)))
    x[0, [0, 3]] = [.6, .3]
    x[1, 4] = 1.
    y = facial_inputs(rig, x)
    assert y[0, 0]*y[0, 3] == pytest.approx(.3) and y[1, 0] >= .8
    assert x[0, 3] == .3
    with pytest.raises(ValueError):
        facial_inputs(rig, [[np.nan]*len(names)])


def test_capture_csv_and_unity_hermite(tmp_path):
    csv = tmp_path/"test.csv"
    csv.write_text("Timecode,JawOpen\n00:00:00:23,.5\n00:00:01:00,1.\n")
    clip = facial_clip(csv, ["unused", "jawOpen"])
    assert clip.fps == 24
    np.testing.assert_array_equal(clip.values, [[0., .5], [0., 1.]])
    with pytest.raises(ValueError, match="matching"):
        facial_clip(csv, ["unrelated"])
    anim = tmp_path/"test.anim"
    anim.write_text("""AnimationClip:
  m_SampleRate: 2
  m_AnimationClipSettings: {m_StopTime: 1}
  m_FloatCurves:
  - attribute: blendShape.JawOpen
    curve:
      m_Curve:
      - {time: 0, value: 0, inSlope: 0, outSlope: 100}
      - {time: 1, value: 100, inSlope: 0, outSlope: 0}
""")
    np.testing.assert_allclose(facial_clip(anim, ["jawOpen"]).values[:, 0], [0., .625, 1.])


def test_bvh_order_and_world_coordinates(tmp_path):
    bvh = tmp_path/"sample.bvh"
    data = """HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
 JOINT Spine
 {
  OFFSET 1 0 0
  CHANNELS 3 Zrotation Yrotation Xrotation
  End Site
  {
   OFFSET 0 1 0
  }
 }
}
MOTION
Frames: 2
Frame Time: .01
0 0 0 0 0 0 0 0 0
2 0 0 90 0 0 0 0 0
"""
    bvh.write_text(data)
    fps, positions, rotations = read_bvh(bvh)
    assert fps == 100
    np.testing.assert_allclose(positions["Spine"], [[1., 0., 0.], [2., 1., 0.]], atol=1.e-8)
    np.testing.assert_allclose(rotations["Spine"], rotations["Hips"])
    bvh.write_text(data.replace("Zrotation Yrotation", "Yrotation Zrotation"))
    with pytest.raises(ValueError, match="ZYX"):
        read_bvh(bvh)
