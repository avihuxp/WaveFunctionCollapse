from typing import List, Tuple

import numpy as np


class Wave:
    """
    The state of the wave. The set of patterns that are still valid in a cell (its 'domain') is one integer, in which bit
    i is set if pattern i is valid. An intersection of two sets of patterns is then a single '&' operation.

    The cells are held in a flat list, surrounded by a border that is as wide as the reach of a pattern. The border cells
    are marked as collapsed, so that the propagation skips them the same way it skips any other collapsed cell.
    """

    def __init__(self, height: int, width: int, num_patterns: int, border: int):
        """
        :param height: The height of the output image
        :param width: The width of the output image
        :param num_patterns: The number of patterns, all of them are valid in all cells of a new wave
        :param border: The width of the border around the cells
        """
        self.height, self.width, self.num_patterns, self.border = height, width, num_patterns, border
        self.stride = width + 2 * border
        full = (1 << num_patterns) - 1
        side, edge = [1] * border, [1] * (self.stride * border)
        self.cells = edge + (side + [full] * width + side) * height + edge
        self.contradiction = num_patterns == 0

    def index(self, pos: Tuple[int, int]) -> int:
        """
        :param pos: The position (row, column) of a cell
        :return: The index of the cell in the flat list of cells
        """
        return (pos[0] + self.border) * self.stride + pos[1] + self.border

    def to_matrix(self) -> np.ndarray:
        """
        :return: The wave as a boolean matrix of shape (height, width, number of patterns)
        """
        rows = (self.cells[self.index((row, 0)):self.index((row, self.width))] for row in range(self.height))
        return domains_to_masks([domain for row in rows for domain in row], self.num_patterns).reshape(
            (self.height, self.width, self.num_patterns))


def domains_to_masks(domains: List[int], num_patterns: int) -> np.ndarray:
    """
    :param domains: A list of domains, each an integer with bit i set if pattern i is valid
    :param num_patterns: The number of patterns
    :return: A boolean matrix of shape (number of domains, number of patterns)
    """
    num_bytes = (num_patterns + 7) // 8
    raw = np.frombuffer(b''.join([domain.to_bytes(num_bytes, 'little') for domain in domains]), dtype=np.uint8)
    return np.unpackbits(raw.reshape((-1, num_bytes)), axis=1, count=num_patterns, bitorder='little').astype(bool)
