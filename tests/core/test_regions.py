"""Regression tests for the CARTA DS9 pixel-coordinate origin."""

import warnings

import numpy as np
import pytest

from hifast.core.regions import read_regions, replace_region


def _write_regions(tmp_path, header, coord, shapes):
    fpath = tmp_path / 'mask.reg'
    fpath.write_text(
        f'{header}\nglobal color=green\n{coord}\n' + '\n'.join(shapes) + '\n'
    )
    return fpath


@pytest.mark.parametrize('version, coord, origin', [
    ('2.0.0', 'physical', 0),
    ('3.0.0-beta.1b', 'physical', 0),
    ('3.0.0-beta.2c', 'physical', 0),
    ('3.0.0-beta.3', 'physical', 0),
    ('3.0.0-rc.0', 'physical', 1),
    ('3.0.0', 'physical', 1),
    ('3.0.1', 'physical', 1),
    ('4.0.0', 'image', 1),
    ('6.0.0', 'image', 1),
])
def test_carta_export_origin(tmp_path, version, coord, origin):
    fpath = _write_regions(
        tmp_path, f'# Region file format: DS9 CARTA {version}', coord,
        [f'box({5 + origin},{3 + origin},1,1,0) # color=green',
         f'box({7 + origin},{4 + origin},4,2,0)',
         f'line({2 + origin},{3 + origin},{6 + origin},{3 + origin})',
         f'line({5 + origin},{1 + origin},{5 + origin},{4 + origin})'],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        regions = read_regions(fpath)
    if version == '3.0.0-beta.3':
        assert len(caught) == 1
        assert 'Some source builds retaining the beta.3 version' in str(caught[0].message)
    else:
        assert not caught
    assert regions['box'] == [(5, 3, 1, 1, 0), (7, 4, 4, 2, 0)]
    assert regions['line'] == [(2, 3, 6, 3), (5, 1, 5, 4)]

    # Check each shape independently so that overlapping masks cannot hide offsets.
    expected = [
        ('box', 0, (slice(3, 4), slice(5, 6))),
        ('box', 1, (slice(3, 6), slice(5, 10))),
        ('line', 0, (slice(None), slice(2, 7))),
        ('line', 1, (slice(1, 5), slice(None))),
    ]
    for shape, index, selection in expected:
        arr = np.zeros((7, 11), dtype=bool)
        desired = np.zeros_like(arr)
        desired[selection] = True
        replace_region(arr, {shape: [regions[shape][index]]}, fill_value=True)
        np.testing.assert_array_equal(arr, desired)


@pytest.mark.parametrize('header', [
    '# Region file format: DS9 version 4.1',
    '# manually written region',
    '# Region file format: DS9 CARTA unknown',
    '# Region file format: DS9 CARTA 3.0.0-dev',
])
@pytest.mark.parametrize('coord', ['physical', 'image'])
def test_unknown_version_warns_and_assumes_one_based(tmp_path, header, coord):
    fpath = _write_regions(tmp_path, header, coord,
                           ['box(6,4,1,1,0)', 'line(6,2,6,5)'])
    with pytest.warns(UserWarning, match='assuming 1-based pixel coordinates') as caught:
        regions = read_regions(fpath)
    assert '3.0.0-rc.0 and later' in str(caught[0].message)
    assert 'through 3.0.0-beta.3' in str(caught[0].message)
    assert '0-based pixel coordinates' in str(caught[0].message)
    assert regions == {'box': [(5, 3, 1, 1, 0)], 'line': [(5, 1, 5, 4)]}


def test_version_in_later_comment_and_box_sizes_unchanged(tmp_path):
    fpath = _write_regions(
        tmp_path, '# example\n# Region file format: DS9 CARTA 4.0.0',
        'image', ['box(6.5,4.5,3.5,2.25,30)', 'circle(6,4,2)'],
    )
    regions = read_regions(fpath)
    assert regions['box'] == [(5.5, 3.5, 3.5, 2.25, 30)]
    assert regions['circle'] == [(6, 4, 2)]  # unsupported shapes are unchanged


def test_first_and_last_pixels(tmp_path):
    fpath = _write_regions(
        tmp_path, '# Region file format: DS9 CARTA 4.0.0',
        'image', ['box(1,1,1,1,0)', 'box(11,7,1,1,0)'],
    )
    arr = np.zeros((7, 11), dtype=bool)
    desired = np.zeros_like(arr)
    desired[0, 0] = desired[6, 10] = True
    replace_region(arr, read_regions(fpath), fill_value=True)
    np.testing.assert_array_equal(arr, desired)


def test_no_comment_header(tmp_path):
    fpath = tmp_path / 'mask.reg'
    fpath.write_text('global color=green\nimage\nbox(1,1,1,1,0)\n')
    with pytest.warns(UserWarning, match='assuming 1-based pixel coordinates'):
        regions = read_regions(fpath)
    assert regions == {'box': [(0, 0, 1, 1, 0)]}


def test_non_pixel_regions_still_rejected(tmp_path):
    fpath = _write_regions(
        tmp_path, '# Region file format: DS9 CARTA 4.0.0',
        'fk5', ['box(6,4,1,1,0)'],
    )
    with pytest.warns(UserWarning, match="only 'pixel' type regions"):
        assert read_regions(fpath) is None
