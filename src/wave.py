from typing import List

import numpy as np


def domains_to_masks(domains: List[int], num_patterns: int) -> np.ndarray:
    """
    :param domains: A list of domains, each an integer with bit i set if pattern i is valid
    :param num_patterns: The number of patterns
    :return: A boolean matrix of shape (number of domains, number of patterns)
    """
    num_bytes = (num_patterns + 7) // 8
    raw = np.frombuffer(b''.join([domain.to_bytes(num_bytes, 'little') for domain in domains]), dtype=np.uint8)
    return np.unpackbits(raw.reshape((-1, num_bytes)), axis=1, count=num_patterns, bitorder='little').astype(bool)
