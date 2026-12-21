from collections import deque
from typing import List, Tuple

import numpy as np

from src.wave import MAX_CACHED_DOMAINS, Rules, Wave, domains_to_masks

CONTRADICTION = -2
WAVE_COLLAPSED = -1
RUNNING = 0


class Distribution:
    """
    The probability distribution of the patterns, with the values that are derived from it for every domain.
    """

    def __init__(self, frequencies: List[int]):
        """
        :param frequencies: List of frequencies of patterns in the wave
        """
        self.frequencies = np.array(frequencies)
        self.prob = self.frequencies / np.sum(self.frequencies)
        self.entropy_cache, self.choice_cache = {}, {}

    def entropies(self, domains: List[int]) -> List[float]:
        """
        :param domains: The domains of some cells
        :return: The entropy of every one of the cells, infinity if the cell is collapsed
        """
        cache = self.entropy_cache
        if len(cache) >= MAX_CACHED_DOMAINS:
            cache.clear()
        missing = []
        for domain in set(domains).difference(cache):
            if domain & (domain - 1) == 0:
                cache[domain] = np.inf
            else:
                missing.append(domain)
        if missing:
            # Many cells have the exact same entropy and one of them is chosen randomly, so the order of the floating
            # point summation is a part of the behavior. Do not replace with a sum of only the valid patterns
            sums = np.sum(domains_to_masks(missing, len(self.prob)) * self.prob, axis=1)
            cache.update(zip(missing, sums.tolist()))
        return [cache[domain] for domain in domains]

    def choose(self, domain: int) -> int:
        """
        Chooses a pattern randomly, weighted by the frequencies. Equivalent to np.random.choice with probabilities.

        :param domain: The domain of a cell
        :return: The index of the chosen pattern
        """
        options = self.choice_cache.get(domain)
        if options is None:
            relevant_ind = np.flatnonzero(domains_to_masks([domain], len(self.prob))[0])
            relevant_freq = self.frequencies[relevant_ind]
            cumulative = (relevant_freq / np.sum(relevant_freq)).cumsum()
            options = relevant_ind, cumulative / cumulative[-1]
            if len(self.choice_cache) >= MAX_CACHED_DOMAINS:
                self.choice_cache.clear()
            self.choice_cache[domain] = options
        relevant_ind, cumulative = options
        return int(relevant_ind[cumulative.searchsorted(np.random.random_sample(), side='right')])


def update_entropies(wave: Wave, distribution: Distribution) -> None:
    """
    Updates the entropies of the cells that were changed since the last observation.

    :param wave: The wave
    :param distribution: The probability distribution of the patterns
    """
    if wave.entropies is None:
        wave.entropies = np.full(wave.height * wave.width, distribution.entropies([(1 << wave.num_patterns) - 1])[0])
    wave.observed_changes = list(wave.changed)
    wave.changed.clear()
    if wave.observed_changes:
        border, stride, width = wave.border, wave.stride, wave.width
        positions = [(ind // stride - border) * width + ind % stride - border for ind in wave.observed_changes]
        wave.entropies[positions] = distribution.entropies([wave.cells[ind] for ind in wave.observed_changes])


def get_min_entropy_coordinates(wave: Wave) -> Tuple[int, int, int]:
    """
    Get the coordinates of the cell with the minimum entropy, and returns the row, column and the state of
    the wave (collapsed/running)

    :param wave: The wave, with up to date entropies
    :return: Tuple of integers: row, column, state of wave (collapsed/running)
    """
    min_entropy = wave.entropies.min()
    if min_entropy == np.inf:
        return -1, -1, WAVE_COLLAPSED

    # Choose a random cell from all cells with the minimal entropy
    min_indices = np.flatnonzero(wave.entropies == min_entropy)
    row, col = divmod(int(min_indices[np.random.randint(0, min_indices.shape[0])]), wave.width)
    return row, col, RUNNING


def propagate(min_entropy_pos: Tuple[int, int], wave: Wave, rules: Rules, directions: List[Tuple[int, int]]) -> None:
    """
    This function preforms the propagation part of the wfc algorithm. after collapsing one cell in 'observe',
    this function will propagate this change to all relevant cells. If a cell is left with no valid patterns the wave is
    marked as contradicted and the propagation stops, since a cell never regains patterns.

    :param min_entropy_pos: A tuple of integers representing the position of the cell that was collapsed in 'observe'
    :param wave: The wave, updated in place
    :param rules: The rules of adjacency
    :param directions: A list of tuples of integers representing the directions in which the cell is being propagated
    """
    cells, changed, allowed = wave.cells, wave.changed, rules.allowed
    offsets = [d[0] * wave.stride + d[1] for d in directions]

    # create a queue of cells to update, and a set of the cells that are in it
    start = wave.index(min_entropy_pos)
    propagation_queue, queued = deque([start]), {start}

    # Loop until no more cells are left to be updated
    while propagation_queue:
        cell = propagation_queue.popleft()
        queued.discard(cell)

        # For each direction of the current cell
        for offset, allowed_domain in zip(offsets, allowed(cells[cell])):
            adjacent_cell = cell + offset
            domain = cells[adjacent_cell]
            updated_domain = domain & allowed_domain

            # If the propagation to the adjacent cell changes it, and it is not collapsed, update the wave
            if updated_domain != domain and domain & (domain - 1):
                cells[adjacent_cell] = updated_domain
                changed.add(adjacent_cell)
                if updated_domain & (updated_domain - 1) == 0:
                    if updated_domain == 0:
                        wave.contradiction = True
                        return
                    wave.num_collapsed += 1

                # if the adjacent cell is not in the propagation_queue, add it
                if adjacent_cell not in queued:
                    queued.add(adjacent_cell)
                    propagation_queue.append(adjacent_cell)


def observe(wave: Wave, distribution: Distribution) -> Tuple[Tuple[int, int], int]:
    """
    The function preforms the 'observe' phase oof the wfc algorithm. it searches for the cell with the minimal entropy,
    and collapses it, based on possible patterns in the cell and there respective frequencies.

    :param wave: The wave, updated in place
    :param distribution: The probability distribution of the patterns
    :return: A tuple containing:
     1. A tuple of integers representing the position of the cell with the lowest entropy.
     2. An integer representing the status of the wave function.
    """
    # If contradiction
    if wave.contradiction:
        return (-1, -1), CONTRADICTION
    # Get min pos
    update_entropies(wave, distribution)
    row, col, status = get_min_entropy_coordinates(wave)
    # Collapse the cell at the min pos, if not fully collapsed
    if status == RUNNING:
        ind = wave.index((row, col))
        wave.cells[ind] = 1 << distribution.choose(wave.cells[ind])
        wave.entropies[row * wave.width + col] = np.inf
        wave.num_collapsed += 1
        wave.observed_changes.append(ind)
    return (row, col), status
