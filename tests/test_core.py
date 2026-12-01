import numpy as np

from aruco_ar.core import PosterLayout, marker_homography, poster_to_wall, project_points, upright_rotation
from aruco_ar.evaluate import signed_residuals


def synthetic_H():
    # a wall seen at an angle: any projective matrix works for these tests
    return np.array([[80.0, 10.0, 500.0], [-5.0, 70.0, 400.0], [0.02, 0.001, 1.0]])


def test_homography_reproduces_corners():
    H = synthetic_H()
    corners = project_points(H, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    est = marker_homography(corners)
    assert np.allclose(est / est[2, 2], H, rtol=1e-4, atol=1e-6)


def test_poster_centred_on_marker():
    S = poster_to_wall((1000, 1500, 3), PosterLayout(width=8))
    centre = project_points(S, np.array([[750.0, 500.0]]))[0]
    assert np.allclose(centre, [0.5, 0.5])


def test_wall_lines_have_zero_residual_and_tilted_lines_do_not():
    H = synthetic_H()
    seg = project_points(H, np.array([[-3.0, 2.0], [4.0, 2.0]])).reshape(1, 4)   # horizontal wall line
    assert abs(signed_residuals(seg, H[:, 0])[0]) < 1e-6
    tilted = project_points(H, np.array([[-3.0, 2.0], [4.0, 2.5]])).reshape(1, 4)
    assert abs(signed_residuals(tilted, H[:, 0])[0]) > 1.0


def test_upright_rotation():
    upright = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert upright_rotation(upright) == 0
    # marker top edge on the left side of the image -> one clockwise turn
    sideways = np.array([[0, 10], [0, 0], [10, 0], [10, 10]], float)
    assert upright_rotation(sideways) == 1
