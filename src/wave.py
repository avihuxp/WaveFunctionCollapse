from typing import Dict, List, Tuple

import numpy as np

MAX_CACHED_DOMAINS = 20000  # The caches that are keyed by a domain are emptied when they reach this size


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
        self.num_collapsed = height * width if num_patterns == 1 else 0
        self.contradiction = num_patterns == 0
        # Cells that were changed since the last observation, and those that were changed up to and including it
        self.changed, self.observed_changes = set(), []
        # The entropy of every cell, infinity for collapsed cells. Filled by the first observation
        self.entropies = None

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


class Rules:
    """
    The rules of adjacency, arranged for propagation: for a given domain, which patterns can be in each of the directions.
    """

    def __init__(self, rules: List[Dict[Tuple[int, int], int]], directions: List[Tuple[int, int]]):
        """
        :param rules: Entry i maps every direction to the domain of all patterns that match pattern i there
        :param directions: The list of all possible offsets
        """
        self.num_patterns = len(rules)
        self.shifts = [k * self.num_patterns for k in range(len(directions))]
        self.full = (1 << self.num_patterns) - 1
        # All directions of a pattern are packed to a single integer, so that they are all accumulated at once
        self.packed = [sum(rule[d] << shift for d, shift in zip(directions, self.shifts)) for rule in rules]
        # Table b maps a value of the b'th byte of a domain to the accumulated rules of the patterns in that byte
        self.byte_tables = [{} for _ in range((self.num_patterns + 7) // 8)]
        self.cache = {}

    def allowed(self, domain: int) -> List[int]:
        """
        :param domain: The domain of a cell
        :return: For every direction, the domain that the cell allows its neighbor in that direction to have
        """
        result = self.cache.get(domain)
        if result is None:
            total = 0
            for first, (byte, table) in enumerate(
                    zip(domain.to_bytes(len(self.byte_tables), 'little'), self.byte_tables)):
                if byte:
                    union = table.get(byte)
                    if union is None:
                        union = 0
                        for bit in range(8):
                            if byte >> bit & 1:
                                union |= self.packed[8 * first + bit]
                        table[byte] = union
                    total |= union
            full = self.full
            result = [total >> shift & full for shift in self.shifts]
            if len(self.cache) >= MAX_CACHED_DOMAINS:
                self.cache.clear()
            self.cache[domain] = result
        return result
