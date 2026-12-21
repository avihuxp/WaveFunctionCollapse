from collections import deque
from typing import List, Tuple, Dict

import numpy as np

from src.wave import Wave, domains_to_masks

CONTRADICTION = -2
WAVE_COLLAPSED = -1
RUNNING = 0


def get_min_entropy_coordinates(coefficient_matrix: np.ndarray, frequencies: List[int]) -> Tuple[int, int, int]:
    """
    Calculate the coordinates of the cell with the minimum entropy, and returns the row, column and the state of
    the wave (collapsed/running)

    :param coefficient_matrix: A matrix of coefficients representing the wave state
    :param frequencies: List of frequencies of patterns in the wave
    :return: Tuple of integers: row, column, state of wave (collapsed/running)
    """
    # Calculate the probability of each pattern
    prob = np.array(frequencies) / np.sum(frequencies)

    # Calculate the entropies for each cell
    entropies = np.sum(coefficient_matrix.astype(int) * prob, axis=2)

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


def propagate_cell(domain: int, direction: Tuple[int, int], rules: List[Dict[Tuple[int, int], int]]) -> int:
    """
    :param domain: The domain of the original cell
    :param direction: The direction to propagate patterns in (dx, dy)
    :param rules: Entry i maps every direction to the domain of all patterns that match pattern i there
    :return: The domain that the original cell allows its neighbor in that direction to have
    """
    allowed_domain = 0
    for pattern, rule in enumerate(rules):
        if domain >> pattern & 1:
            allowed_domain |= rule[direction]
    return allowed_domain


def in_matrix(pos: Tuple[int, int], dims: Tuple[int, ...]) -> bool:
    """
    :param pos: A tuple of integers representing the position of an element in a matrix
    :param dims: A tuple of integers representing the dimensions of the matrix
    :return: A boolean indicating whether the given position is within the bounds of the matrix
    """
    return 0 <= pos[0] < dims[0] and 0 <= pos[1] < dims[1]


def propagate(min_entropy_pos: Tuple[int, int], wave: Wave, rules: List[Dict[Tuple[int, int], int]],
              directions: List[Tuple[int, int]]) -> None:
    """
    This function preforms the propagation part of the wfc algorithm. after collapsing one cell in 'observe',
    this function will propagate this change to all relevant cells. If a cell is left with no valid patterns the wave is
    marked as contradicted and the propagation stops, since a cell never regains patterns.

    :param min_entropy_pos: A tuple of integers representing the position of the cell that was collapsed in 'observe'
    :param wave: The wave, updated in place
    :param rules: The rules of adjacency
    :param directions: A list of tuples of integers representing the directions in which the cell is being propagated
    """
    cells = wave.cells

    # create a queue of positions of cells to update, and a set of the positions that are in it
    propagation_queue, queued = deque([min_entropy_pos]), {min_entropy_pos}

    # Loop until no more cells are left to be updated
    while propagation_queue:
        cell = propagation_queue.popleft()
        queued.discard(cell)

        # For each direction of the current cell
        for direction in directions:
            adjacent_cell_pos = cell[0] + direction[0], cell[1] + direction[1]
            if not in_matrix(adjacent_cell_pos, (wave.height, wave.width)):
                continue
            domain = cells[wave.index(adjacent_cell_pos)]

            # If the adjacent cell is not collapsed, propagate to it
            if domain & (domain - 1):
                updated_domain = domain & propagate_cell(cells[wave.index(cell)], direction, rules)

                # If the propagation to the adjacent cell changed it, update the wave
                if updated_domain != domain:
                    cells[wave.index(adjacent_cell_pos)] = updated_domain
                    if updated_domain == 0:
                        wave.contradiction = True
                        return

                    # if the adjacent cell is not in the propagation_queue, add it
                    if adjacent_cell_pos not in queued:
                        queued.add(adjacent_cell_pos)
                        propagation_queue.append(adjacent_cell_pos)


def observe(wave: Wave, frequencies: List[int]) -> Tuple[Tuple[int, int], int]:
    """
    The function preforms the 'observe' phase oof the wfc algorithm. it searches for the cell with the minimal entropy,
    and collapses it, based on possible patterns in the cell and there respective frequencies.

    :param wave: The wave, updated in place
    :param frequencies: A list of integers representing the frequency of each pattern withing the input_examples image
    :return: A tuple containing:
     1. A tuple of integers representing the position of the cell with the lowest entropy.
     2. An integer representing the status of the wave function.
    """
    # If contradiction
    if wave.contradiction:
        return (-1, -1), CONTRADICTION
    # Get min pos
    row, col, status = get_min_entropy_coordinates(wave.to_matrix(), frequencies)
    # Collapse the cell at the min pos, if not fully collapsed
    if status == RUNNING:
        ind = wave.index((row, col))
        wave.cells[ind] = 1 << choose_pattern(wave.cells[ind], frequencies)
    return (row, col), status


def choose_pattern(domain: int, frequencies: List[int]) -> int:
    """
    Chooses a pattern randomly, weighted by the frequencies.

    :param domain: The domain of a cell
    :param frequencies: A list of integers representing the frequency of each pattern withing the input_examples image
    :return: The index of the chosen pattern
    """
    relevant_ind = np.flatnonzero(domains_to_masks([domain], len(frequencies))[0])
    relevant_freq = np.array(frequencies)[relevant_ind]
    return int(np.random.choice(relevant_ind, p=relevant_freq / np.sum(relevant_freq)))
