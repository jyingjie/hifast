

__all__ = ['read_regions', 'box', 'line', 'replace_region', 'mask_srcs']


import warnings
import math
import re
import numpy as np


def _carta_pixel_origin(version):
    """Return (pixel origin, possible beta.3 source-build ambiguity)."""
    if version is None:
        return None, False
    match = re.fullmatch(
        r'v?(\d+)\.(\d+)(?:\.(\d+))?(?:-(alpha|beta|rc)\.?(\d+)[a-z]?)?',
        version, flags=re.IGNORECASE)
    if match is None:
        return None, False
    major, minor, patch, stage, stage_number = match.groups()
    release = (int(major), int(minor), int(patch or 0))
    stage = (stage or '').lower()
    ambiguous = release == (3, 0, 0) and stage == 'beta' and int(stage_number) == 3
    # CARTA #1155 switched DS9 pixel exports to 1-based coordinates
    # between 3.0.0-beta.3 and 3.0.0-rc.0, including physical headers.
    if release < (3, 0, 0) or (release == (3, 0, 0) and stage in ('alpha', 'beta')):
        return 0, ambiguous
    return 1, False


def read_regions(fpath):
    """Read CARTA DS9 pixel regions and normalize positions to 0-based indices.

    Both physical and image headers are accepted for CARTA pixel exports.
    If the CARTA version cannot be identified, warn and assume 1-based positions.
    A beta.3 header is ambiguous for source builds around CARTA #1155.
    This is not a general DS9 physical-coordinate transform.
    """
    carta_version = None
    with open(fpath, 'r') as f:
        # skip comment
        line = f.readline().strip()
        while line:
            if line.startswith('#'):
                match = re.fullmatch(r'#\s*Region file format:\s*DS9\s+CARTA\s+(.+)', line, flags=re.IGNORECASE)
                if match:
                    carta_version = match.group(1).strip()
                line = f.readline().strip()
            else:
                break

        if not line.startswith('global'):
            warnings.warn(f"format error in {fpath}, the first line not started with '#' should start with 'global'. Only DS9 format is supported, please check {fpath}")
            return None
        # region unit
        line = f.readline().strip()
        if not line:
            warnings.warn(f"no region found in {fpath}")
            return None
        elif line.strip() not in ['physical', 'image']:
            warnings.warn(f"only 'pixel' type regions are supported, no regions are read from {fpath}, please check {fpath}")
            return None
        origin, ambiguous = _carta_pixel_origin(carta_version)
        if origin is None:
            warnings.warn(
                f"CARTA version missing or unrecognized ({carta_version!r}) in {fpath}; "
                "assuming 1-based pixel coordinates (CARTA 3.0.0-rc.0 and later). "
                "Official CARTA releases through 3.0.0-beta.3 use 0-based pixel coordinates. "
                "Verify the coordinate origin before masking, or recreate and export the regions using a newer tagged release.",
                stacklevel=2)
            origin = 1
        elif ambiguous:
            warnings.warn(
                f"CARTA {carta_version} in {fpath}: assuming the official beta.3 release's 0-based pixel coordinates. "
                "Some source builds retaining the beta.3 version already include the DS9 export fix (CARTA #1155) "
                "and use 1-based coordinates. Verify the coordinate origin before masking, or recreate and export the regions "
                "using CARTA 3.0.0-rc.0 or later.",
                stacklevel=2)
        # read region
        regions = {}
        line = f.readline().strip()
        while line:
            key, remain = line.split('(', 1)
            reg = tuple(map(float, remain.split(')', 1)[0].split(',')))
            if origin == 1:
                if key == 'box':
                    reg = (reg[0] - 1, reg[1] - 1, *reg[2:])
                elif key == 'line':
                    reg = tuple(value - 1 for value in reg)
            if key in regions:
                regions[key] += [reg, ]
            else:
                regions[key] = [reg, ]
            line = f.readline().strip()
        return regions


def box(center_x, center_y, size_x, size_y, PA=None):
    """
    box: (center_x, center_y, size_x, size_y, PA?)
    """
    bottom_left = center_x - size_x/2, center_y - size_y/2
    top_right = center_x + size_x/2, center_y + size_y/2

    bottom_left = [max(math.ceil(num), 0) for num in bottom_left]
    top_right = [max(math.floor(num), 0) for num in top_right]

    return slice(bottom_left[0], top_right[0]+1), slice(bottom_left[1], top_right[1]+1)


def line(start_x, start_y, end_x, end_y):
    """
    line(start_x, start_y, end_x, end_y)
    """

    dx_abs = abs(start_x - end_x)
    dy_abs = abs(start_y - end_y)

    if dx_abs > dy_abs:
        s = max(math.ceil(min(start_x, end_x)), 0)
        e = max(math.floor(max(start_x, end_x)), 0)
        return slice(s, e+1), slice(None)
    else:
        s = max(math.ceil(min(start_y, end_y)), 0)
        e = max(math.floor(max(start_y, end_y)), 0)
        return slice(None), slice(s, e+1)


def replace_region(arr, regions, fill_value=np.nan, inplace=True):
    """
    arr: array; ndim >=2, slice the first two dim to replace
    regions:
    fill_value:
    inplace:
    """

    if not inplace:
        arr = np.copy(arr)
    for key in regions.keys():
        if key == 'box':
            for reg in regions[key]:
                arr[box(*reg)[::-1]] = fill_value # x axis is freq
        elif key == 'line':
            for reg in regions[key]:
                arr[line(*reg)[::-1]] = fill_value
        else:
            warnings.warn(f'region type {key} not support')
    return arr


from . import corr_vel as cv
from astropy.coordinates import SkyCoord


def mask_srcs(fpath, is_exclued, ra, dec, freq, mjd=None, inplace=True, rest_frame='LSRK'):
    """
    fpath: file inculde src position. example:
            #ra[deg], dec[deg], R[arcmin], freq_min[MHz], freq_max[MHz]
            349.63, 30.96, 20, 1300, 1302
            349.6510, 30.96226, 10, 1310, 1311
    is_exclued:
    ra, dec: in deg
    mjd:
    inplace: True change is_exclude inplace.
    rest_frame: if not 'none', fix rest frame of freq
    """
    if not inplace:
        is_exclued = np.copy(is_exclued)
    srcs = np.loadtxt(fpath, comments='#', delimiter=',', ndmin=2)
    cata = SkyCoord(ra=ra, dec=dec, unit='deg')
    for src in srcs:
        c = SkyCoord(src[0], src[1], unit='deg')
        ind = np.where(cata.separation(c).arcmin < src[2])[0]
        if len(ind) > 0:
            if rest_frame != 'none':
                freq_C = cv.frame_correct_freq(freq, ra[ind[0]], dec[ind[0]], mjd[ind[0]], frame=rest_frame)
            else:
                freq_C = freq
            ind_freq = np.where((freq_C >= src[3]) & (freq_C <= src[4]))[0]
            # freq is in ascending
            if len(ind_freq) > 0:
                is_exclued[ind, ind_freq[0]:ind_freq[-1]+1] = True
    return is_exclued
