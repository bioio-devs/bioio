#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Optional, Tuple, Union

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from bioio_base import dimensions, exceptions, test_utilities, types

from ..array_like_reader import ArrayLikeReader
from ..bio_image import BioImage


@pytest.mark.parametrize(
    "image, "
    "dim_order, "
    "channel_names, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dims, "
    "expected_channel_names",
    [
        # Check no metadata provided 2D
        # these are really simple just None checks
        (np.random.rand(1, 1), None, None, "Image:0", ("Image:0",), (1, 1), "YX", None),
        (
            da.random.random((1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1),
            "YX",
            None,
        ),
        (
            xr.DataArray(np.random.rand(1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1),
            "YX",
            None,
        ),
        (
            xr.DataArray(da.random.random((1, 1))),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1),
            "YX",
            None,
        ),
        # Check no metadata provided 3D
        # these are really simply just None checks
        (
            np.random.rand(1, 1, 1),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            da.random.random((1, 1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            xr.DataArray(np.random.rand(1, 1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            xr.DataArray(da.random.random((1, 1, 1))),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        # Check no metadata provided 4D
        # these check that channel names are created for all
        # and specifically for xr that channel names are overwritten
        (
            np.random.rand(1, 1, 1, 1),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1),
            "CZYX",
            ["Channel:0:0"],
        ),
        (
            da.random.random((1, 1, 1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1),
            "CZYX",
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(np.random.rand(1, 1, 1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1),
            "CZYX",
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(da.random.random((1, 1, 1, 1))),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1),
            "CZYX",
            ["Channel:0:0"],
        ),
        # Check no channel names provided 3D but dim_order forces channel dim
        # these check that channel names are created for all
        # and specifically for xr that channel names are overwritten
        (
            np.random.rand(1, 1, 1),
            "CYX",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            da.random.random((1, 1, 1)),
            "CYX",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(np.random.rand(1, 1, 1)),
            "CYX",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(da.random.random((1, 1, 1))),
            "CYX",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        # Test many scene, same dim_order, first scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            "CYX",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            "CYX",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            "CYX",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            "CYX",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "CYX",
            ["Channel:0:0"],
        ),
        # Test many scene, same dim_order, second scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        # Test many scene, same channel_names, first scene
        (
            [np.random.rand(2, 1, 1, 1), np.random.rand(2, 2, 2, 2)],
            None,
            ["A", "B"],
            "Image:0",
            ("Image:0", "Image:1"),
            (2, 1, 1, 1),
            "CZYX",
            ["A", "B"],
        ),
        (
            [da.random.random((2, 1, 1, 1)), da.random.random((2, 2, 2, 2))],
            None,
            ["A", "B"],
            "Image:0",
            ("Image:0", "Image:1"),
            (2, 1, 1, 1),
            "CZYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(np.random.rand(2, 1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2, 2)),
            ],
            None,
            ["A", "B"],
            "Image:0",
            ("Image:0", "Image:1"),
            (2, 1, 1, 1),
            "CZYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(da.random.random((2, 1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2, 2))),
            ],
            None,
            ["A", "B"],
            "Image:0",
            ("Image:0", "Image:1"),
            (2, 1, 1, 1),
            "CZYX",
            ["A", "B"],
        ),
        # Test many scene, same channel_names, second scene
        (
            [np.random.rand(2, 1, 1, 1), np.random.rand(2, 2, 2, 2)],
            None,
            ["A", "B"],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2, 2),
            "CZYX",
            ["A", "B"],
        ),
        (
            [da.random.random((2, 1, 1, 1)), da.random.random((2, 2, 2, 2))],
            None,
            ["A", "B"],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2, 2),
            "CZYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(np.random.rand(2, 1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2, 2)),
            ],
            None,
            ["A", "B"],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2, 2),
            "CZYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(da.random.random((2, 1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2, 2))),
            ],
            None,
            ["A", "B"],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2, 2),
            "CZYX",
            ["A", "B"],
        ),
        # Test many scene, different dim_order, first scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            [None, "CYX"],
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            [None, "CYX"],
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            [None, "CYX"],
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            [None, "CYX"],
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        # Test many scene, different dim_order, second scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            [None, "CYX"],
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            [None, "CYX"],
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            [None, "CYX"],
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            [None, "CYX"],
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["Channel:1:0", "Channel:1:1"],
        ),
        # Test many scene, different dim_order, different channel_names, first scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "ZYX",
            None,
        ),
        # Test many scene, different dim_order, different channel_names, second scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["A", "B"],
        ),
        (
            [da.random.random((1, 1, 1)), da.random.random((2, 2, 2))],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(da.random.random((1, 1, 1))),
                xr.DataArray(da.random.random((2, 2, 2))),
            ],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["A", "B"],
        ),
        # Test filled in xarray(s)
        # no metadata should be overwritten
        (
            xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "TYX",
            None,
        ),
        (
            xr.DataArray(
                np.random.rand(1, 1, 1), dims=list("CYX"), coords={"C": ["A"]}
            ),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "CYX",
            ["A"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
                xr.DataArray(
                    np.random.rand(2, 2, 2), dims=list("CYX"), coords={"C": ["A", "B"]}
                ),
            ],
            None,
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1),
            "TYX",
            None,
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
                xr.DataArray(
                    np.random.rand(2, 2, 2), dims=list("CYX"), coords={"C": ["A", "B"]}
                ),
            ],
            None,
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 2, 2),
            "CYX",
            ["A", "B"],
        ),
        # Test non-standard dimensions
        (
            np.random.rand(1, 1, 1),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ABD",
            None,
        ),
        (
            da.random.random((1, 1, 1)),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ABD",
            None,
        ),
        (
            xr.DataArray(np.random.rand(1, 1, 1)),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ABD",
            None,
        ),
        (
            xr.DataArray(da.random.random((1, 1, 1))),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1),
            "ABD",
            None,
        ),
        # Test that we can support many dimensions if dim_order is provided
        (
            np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
            "ABCDEFGH",
            None,
            "Image:0",
            ("Image:0",),
            (1, 2, 3, 4, 5, 6, 7, 8),
            "ABCDEFGH",
            ["Channel:0:0", "Channel:0:1", "Channel:0:2"],
        ),
        (
            [
                np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
                da.random.random((1, 2, 3, 4, 5, 6, 7, 8)),
            ],
            "ABCDEFGH",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 2, 3, 4, 5, 6, 7, 8),
            "ABCDEFGH",
            ["Channel:0:0", "Channel:0:1", "Channel:0:2"],
        ),
        (
            [
                np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
                da.random.random((2, 3, 4, 5, 6, 7, 8, 9)),
            ],
            "ABCDEFGH",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (2, 3, 4, 5, 6, 7, 8, 9),
            "ABCDEFGH",
            ["Channel:1:0", "Channel:1:1", "Channel:1:2", "Channel:1:3"],
        ),
        # Test that we allow metadata kwargs to be passed as lists
        # even if they "expand" out to a single scene
        (
            np.random.rand(1, 1),
            ["AX"],
            None,
            "Image:0",
            ("Image:0",),
            (1, 1),
            "AX",
            None,
        ),
        (
            np.random.rand(1, 1, 1, 1),
            None,
            [["A"]],
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1),
            "CZYX",
            ["A"],
        ),
        # Test supporting six dimensions without explicit dim_order supplied
        (
            np.random.rand(1, 2, 3, 4, 5, 6),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 2, 3, 4, 5, 6),
            "TCZYXS",
            ["Channel:0:0", "Channel:0:1"],
        ),
        # Test mismatching mapping of arrays to dim_order
        pytest.param(
            [np.random.rand(1, 1)],
            ["YX", "BAD"],
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.ConflictingArgumentsError),
        ),
        pytest.param(
            [np.random.rand(1, 1), np.random.rand(1, 1, 1, 1)],
            ["YX", "STILL", "BAD"],
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.ConflictingArgumentsError),
        ),
        # Test mismatching mapping of arrays to channel_names
        pytest.param(
            [np.random.rand(1, 1, 1, 1)],
            None,
            [["A"], ["B"]],
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.ConflictingArgumentsError),
        ),
        pytest.param(
            [np.random.rand(1, 1, 1, 1), np.random.rand(1, 1, 1, 1, 1)],
            None,
            [["A"], ["B"], ["C"]],
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.ConflictingArgumentsError),
        ),
        # Test dim string compare to dims shape
        pytest.param(
            np.random.rand(1, 1),
            "BAD",
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        # Test channel names length to size of channel dim
        pytest.param(
            np.random.rand(1, 1, 1, 1),
            None,
            ["B", "A", "D"],
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        # Test channel names provided when no channel dim present
        pytest.param(
            np.random.rand(1, 1, 1),
            None,
            ["B", "A", "D"],
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        # Test that without dim_order and with more than six dims, it raises an error
        # Our guess dim order only support up to six dims
        pytest.param(
            np.random.rand(1, 2, 3, 4, 5, 6, 7),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.InvalidDimensionOrderingError),
        ),
        pytest.param(
            "hello world",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
    ],
)
def test_arraylike_reader(
    image: Union[types.MetaArrayLike, List[types.MetaArrayLike]],
    dim_order: Optional[Union[str, List[str]]],
    channel_names: Optional[Union[List[str], List[List[str]]]],
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dims: str,
    expected_channel_names: Optional[List[str]],
) -> None:
    # Init
    image_container = ArrayLikeReader(
        image, dim_order=dim_order, channel_names=channel_names
    )

    test_utilities.run_image_container_checks(
        image_container=image_container,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=np.dtype(np.float64),
        expected_dims_order=expected_dims,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=None,
        # we allow both None and Dict because the user can pass an already initialized
        # xarray DataArray which has metadata as a dict
        expected_metadata_type=(
            type(None),
            dict,
        ),
    )


@pytest.mark.parametrize(
    "image, "
    "dim_order, "
    "channel_names, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dims, "
    "expected_channel_names",
    [
        # Check no metadata provided 2D
        # these are really simple just None checks
        (
            np.random.rand(1, 1),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(np.random.rand(1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        # Check no metadata provided 4D
        # these check that channel names are created for all
        # and specifically for xr that channel names are overwritten
        (
            np.random.rand(1, 1, 1, 1),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(np.random.rand(1, 1, 1, 1)),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        # Test many scene, same dim_order, second scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 2, 1, 2, 2),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:1:0", "Channel:1:1"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            "CYX",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 2, 1, 2, 2),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:1:0", "Channel:1:1"],
        ),
        # Test many scene, different dim_order, different channel_names, second scene
        (
            [np.random.rand(1, 1, 1), np.random.rand(2, 2, 2)],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 2, 1, 2, 2),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["A", "B"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1)),
                xr.DataArray(np.random.rand(2, 2, 2)),
            ],
            [None, "CYX"],
            [None, ["A", "B"]],
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 2, 1, 2, 2),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["A", "B"],
        ),
        # Test filled in xarray(s)
        # no metadata should be overwritten
        (
            xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(
                np.random.rand(1, 1, 1), dims=list("CYX"), coords={"C": ["A"]}
            ),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["A"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
                xr.DataArray(
                    np.random.rand(2, 2, 2), dims=list("CYX"), coords={"C": ["A", "B"]}
                ),
            ],
            None,
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        (
            [
                xr.DataArray(np.random.rand(1, 1, 1), dims=list("TYX")),
                xr.DataArray(
                    np.random.rand(2, 2, 2), dims=list("CYX"), coords={"C": ["A", "B"]}
                ),
            ],
            None,
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 2, 1, 2, 2),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["A", "B"],
        ),
        # Test non-standard dimensions
        (
            np.random.rand(2, 2, 2),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        (
            xr.DataArray(np.random.rand(2, 2, 2)),
            "ABD",
            None,
            "Image:0",
            ("Image:0",),
            (1, 1, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0"],
        ),
        # Test that we can support many dimensions if dims is provided
        (
            np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
            "ABCDEFGH",
            None,
            "Image:0",
            ("Image:0",),
            (1, 3, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0", "Channel:0:1", "Channel:0:2"],
        ),
        (
            [
                np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
                da.random.random((1, 2, 3, 4, 5, 6, 7, 8)),
            ],
            "ABCDEFGH",
            None,
            "Image:0",
            ("Image:0", "Image:1"),
            (1, 3, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:0:0", "Channel:0:1", "Channel:0:2"],
        ),
        (
            [
                np.random.rand(1, 2, 3, 4, 5, 6, 7, 8),
                da.random.random((2, 3, 4, 5, 6, 7, 8, 9)),
            ],
            "ABCDEFGH",
            None,
            "Image:1",
            ("Image:0", "Image:1"),
            (1, 4, 1, 1, 1),
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Channel:1:0", "Channel:1:1", "Channel:1:2", "Channel:1:3"],
        ),
        # Test supporting six dimensions without explicit dim_order supplied
        (
            np.random.rand(1, 2, 3, 4, 5, 6),
            None,
            None,
            "Image:0",
            ("Image:0",),
            (1, 2, 3, 4, 5, 6),
            "TCZYXS",
            ["Channel:0:0", "Channel:0:1"],
        ),
        # Test that with more than 6 dims, it raises an error
        # Our guess dim order only support up to six dims
        pytest.param(
            np.random.rand(1, 2, 3, 4, 5, 6, 7),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.InvalidDimensionOrderingError),
        ),
    ],
)
def test_bioimage_from_array(
    image: Union[types.MetaArrayLike, List[types.MetaArrayLike]],
    dim_order: Optional[str],
    channel_names: Optional[List[str]],
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dims: str,
    expected_channel_names: List[str],
) -> None:
    # Init
    image_container = BioImage(image, dim_order=dim_order, channel_names=channel_names)

    test_utilities.run_image_container_checks(
        image_container=image_container,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=np.dtype(np.float64),
        expected_dims_order=expected_dims,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=None,
        # we allow both None and Dict because the user can pass an already initialized
        # xarray DataArray which has metadata as a dict
        expected_metadata_type=(
            type(None),
            dict,
        ),
    )


@pytest.mark.parametrize(
    ("dim_order", "shape", "names"),
    [
        ("YX", (2, 3), ["Channel:0:0"]),
        ("CYX", (2, 3, 4), ["Channel:0:0", "Channel:0:1"]),
    ],
)
def test_single_array_scene_list(
    dim_order: str, shape: tuple[int, ...], names: list[str]
) -> None:
    pixels = np.arange(np.prod(shape)).reshape(shape)
    image = BioImage([pixels], dim_order=dim_order)

    assert image.scenes == ("Image:0",)
    assert image.channel_names == names
    np.testing.assert_array_equal(image.get_image_data(dim_order), pixels)


@pytest.mark.parametrize("as_scene_list", [False, True])
def test_integer_channel_names(as_scene_list: bool) -> None:
    pixels = np.arange(24).reshape(2, 3, 4)
    image = BioImage(
        [pixels] if as_scene_list else pixels, dim_order="CYX", channel_names=[0, 1]
    )

    assert image.channel_names == [0, 1]
    np.testing.assert_array_equal(image.get_image_data("CYX"), pixels)


def test_single_array_scene_list_keeps_existing_null_channel_label() -> None:
    pixels = np.arange(12).reshape(1, 3, 4)
    image = BioImage([pixels], dim_order="CYX")

    assert image.channel_names == [None]
    np.testing.assert_array_equal(image.get_image_data("CYX"), pixels)
