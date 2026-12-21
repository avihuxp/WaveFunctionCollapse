from typing import List, Tuple

import numpy as np


class Wave:
    """
    The state of the wave. The set of patterns that are still valid in a cell (its 'domain') is one integer, in which bit
    i is set if pattern i is valid. An intersection of two sets of patterns is then a single '&' operation.
    """

    def __init__(self, height: int, width: int, num_patterns: int):
        """
        :param height: The height of the output image
        :param width: The width of the output image
        :param num_patterns: The number of patterns, all of them are valid in all cells of a new wave
        """
        self.height, self.width, self.num_patterns = height, width, num_patterns
        self.cells = [(1 << num_patterns) - 1] * (width * height)
        self.contradiction = num_patterns == 0

    def index(self, pos: Tuple[int, int]) -> int:
        """
        :param pos: The position (row, column) of a cell
        :return: The index of the cell in the flat list of cells
        """
        return pos[0] * self.width + pos[1]

    def to_matrix(self) -> np.ndarray:
        """
        :return: The wave as a boolean matrix of shape (height, width, number of patterns)
        """
        return domains_to_masks(self.cells, self.num_patterns).reshape((self.height, self.width, self.num_patterns))


def domains_to_masks(domains: List[int], num_patterns: int) -> np.ndarray:
    """
    :param domains: A list of domains, each an integer with bit i set if pattern i is valid
    :param num_patterns: The number of patterns
    :return: A boolean matrix of shape (number of domains, number of patterns)
    """
    num_bytes = (num_patterns + 7) // 8
    raw = np.frombuffer(b''.join([domain.to_bytes(num_bytes, 'little') for domain in domains]), dtype=np.uint8)
    return np.unpackbits(raw.reshape((-1, num_bytes)), axis=1, count=num_patterns, bitorder='little').astype(bool)
