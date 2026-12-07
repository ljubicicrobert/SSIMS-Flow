"""
This is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This package is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this package. If not, you can get eh GNU GPL from
https://www.gnu.org/licenses/gpl-3.0.en.html.

Created by Robert Ljubicic.
"""

from os import path, makedirs, remove
from glob import glob
from traceback import format_exc
from class_console_printer import tag_print


def cfg_get(cfg, section, name, type, default=None):
	try:
		s = cfg[section][name]
		if s == '':
			return default
		if type == str:
			return s
		else:
			return type(s)
	except KeyError:
		if default is not None:
			return default
		else:
			raise ValueError(f'Value [{name}] not found for key [{section}] and default value not provided!')


def exit_message():
	input('\nPress ENTER/RETURN key to exit...')
	exit()


def present_exception_and_exit(message='An exception has occurred! For more information see traceback below. Please report this issue to the author:'):
	print()
	tag_print('exception', message)
	print()
	print(format_exc())
	exit_message()


def sorted_glob(pattern):
	"""
	Returns a sorted list of paths matching the pattern. glob() itself does not
	guarantee any ordering (e.g. on FAT/exFAT or network drives).
	"""
	return sorted(glob(pattern))


def pooled_grid_padding(size, scale, pooling):
	"""
	Padding (in scaled pixels) before the first pooling block, as used by
	spatial_pooling() in CPP/pooling.dll, for an image dimension of [size]
	original pixels which is resized by [scale] before pooling.
	"""
	pooling = int(pooling)
	return (int(size * scale) % pooling) // 2


def pixel_to_pooled_index(x, size, scale, pooling):
	"""
	Converts an original image pixel coordinate (pixel centers at integer values)
	to a fractional index of the pooled field (block centers at integer values).
	"""
	padd = pooled_grid_padding(size, scale, pooling)
	return ((x + 0.5) * scale - padd) / int(pooling) - 0.5


def pooled_index_to_pixel(i, size, scale, pooling):
	"""
	Inverse of pixel_to_pooled_index().
	"""
	padd = pooled_grid_padding(size, scale, pooling)
	return ((i + 0.5) * int(pooling) + padd) / scale - 0.5


def pooled_background_extent(img_h, img_w, scale, pooling, offset=0.0):
	"""
	Extent (left, right, bottom, top) for plotting a vertically flipped background frame of size [img_h, img_w]
	under a pooled field drawn in index coordinates, where block i is centered at i + [offset].
	"""
	pooling = int(pooling)
	padd_x = pooled_grid_padding(img_w, scale, pooling)
	padd_y = pooled_grid_padding(img_h, scale, pooling)

	left = -padd_x / pooling - 0.5 + offset
	right = (img_w * scale - padd_x) / pooling - 0.5 + offset
	bottom = -padd_y / pooling - 0.5 + offset
	top = (img_h * scale - padd_y) / pooling - 0.5 + offset

	return left, right, bottom, top


def fresh_folder(folder_path, ext='*', exclude=list()):
	if not path.exists(folder_path):
		makedirs(folder_path)
	else:
		files = glob(f'{folder_path}/*.{ext}')
		for f in files:
			if path.basename(f) not in exclude:
				remove(f)
