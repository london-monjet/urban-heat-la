import numpy as np
import shapely
from shapely.geometry import box

from build_grid import cell_centers, grid_spec


def test_grid_edges_snap_to_multiples_of_the_cell_size():
    x_left, y_top, ncols, nrows = grid_spec((100.0, 250.0, 460.0, 610.0), 90)
    assert x_left == 90
    assert y_top == 630
    assert ncols == 5
    assert nrows == 5


def test_grid_covers_the_whole_bounding_box():
    bounds = (123456.0, 3765432.0, 187654.0, 3789999.0)
    x_left, y_top, ncols, nrows = grid_spec(bounds, 90)
    assert x_left <= bounds[0]
    assert x_left + ncols * 90 >= bounds[2]
    assert y_top >= bounds[3]
    assert y_top - nrows * 90 <= bounds[1]


def test_cell_centers_are_numbered_from_the_top_left():
    x, y, col, row = cell_centers((0, 180, 2, 2), 90)
    assert list(col) == [0, 1, 0, 1]
    assert list(row) == [0, 0, 1, 1]
    assert list(x) == [45, 135, 45, 135]
    assert list(y) == [135, 135, 45, 45]


def test_neighbouring_centers_are_one_cell_apart():
    x, y, col, row = cell_centers((1000, 5000, 4, 3), 90)
    assert len(x) == 12
    assert np.allclose(np.diff(x[:4]), 90)
    assert np.allclose(-np.diff(y[::4]), 90)


def test_square_polygon_contains_the_expected_number_of_cells():
    square = box(10, 10, 910, 910)
    spec = grid_spec(square.bounds, 90)
    x, y, col, row = cell_centers(spec, 90)
    assert shapely.contains_xy(square, x, y).sum() == 100