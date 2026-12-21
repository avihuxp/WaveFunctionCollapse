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
        self.choice_cache = {}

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


def get_min_entropy_coordinates(coefficient_matrix: np.ndarray, distribution: Distribution) -> Tuple[int, int, int]:
    """
    Calculate the coordinates of the cell with the minimum entropy, and returns the row, column and the state of
    the wave (collapsed/running)

    :param coefficient_matrix: A matrix of coefficients representing the wave state
    :param distribution: The probability distribution of the patterns
    :return: Tuple of integers: row, column, state of wave (collapsed/running)
    """
    # Calculate the entropies for each cell
    entropies = np.sum(coefficient_matrix.astype(int) * distribution.prob, axis=2)

    # Set entropy to 0 for all collapsed cells
    entropies[np.sum(coefficient_matrix, axis=2) == 1] = 0

    if np.sum(entropies) == 0:
        return -1, -1, WAVE_COLLAPSED

    # Get all indices of minimal non-zero cells
    min_indices = np.argwhere(entropies == np.amin(entropies, initial=np.max(entropies), where=entropies > 0))

    # Check if entropy of all cells is 0, i.e. the wave is fully collapsed
    if min_indices.shape[0] == 0:
        return -1, -1, WAVE_COLLAPSED

    # Choose a random index from the list of minimum indices
    min_index = min_indices[np.random.randint(0, min_indices.shape[0])]
    return int(min_index[0]), int(min_index[1]), RUNNING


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
    cells, allowed = wave.cells, rules.allowed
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
    row, col, status = get_min_entropy_coordinates(wave.to_matrix(), distribution)
    # Collapse the cell at the min pos, if not fully collapsed
    if status == RUNNING:
        ind = wave.index((row, col))
        wave.cells[ind] = 1 << distribution.choose(wave.cells[ind])
        wave.num_collapsed += 1
    return (row, col), status
