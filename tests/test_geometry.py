import numpy as np

from vgmot.geometry import iou_matrix, visibility_scores, xywh_to_xyxy, xyxy_to_xywh


def test_iou_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_box_roundtrip():
    b = np.array([[1, 2, 3, 4.0]])
    np.testing.assert_allclose(xyxy_to_xywh(xywh_to_xyxy(b)), b)


def test_visibility_respects_depth_order():
    front = [0, 0, 10, 20]      # bottom at y=20 -> closer to the camera
    back = [5, 0, 15, 15]       # bottom at y=15 -> further away, half hidden
    v = visibility_scores(np.array([front, back]))
    assert v[0] == 1.0                       # nobody is in front of the front person
    np.testing.assert_allclose(v[1], 0.5)    # 5x15 of the 10x15 back box is covered


def test_visibility_union_of_two_occluders():
    target = [0, 0, 10, 10]
    left = [0, 0, 5, 12]
    right = [5, 0, 10, 12]
    v = visibility_scores(np.array([target, left, right]))
    assert v[0] < 0.05   # fully covered by the union of two people in front


def test_visibility_symmetric_mode():
    v = visibility_scores(np.array([[0, 0, 10, 20], [5, -5, 15, 15]]), method="symmetric")
    assert v[0] < 1.0 and v[1] < 1.0
