import ntpath
from typing import List

import numpy as np
from PIL import Image as Img
from matplotlib import pyplot as plt
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

from src.wave import Wave, domains_to_masks

DEFAULT_FPS = 30  # Fps of the output video
DEFAULT_VIDEO_LENGTH = 6  # Length of the output video
DEFAULT_OUT_VID_HEIGHT = 1000  # Vertical size (in pixels) of the output video, preserves the original aspect ratio
NUM_OF_ITERATIONS_BETWEEN_RENDER = 15  # The number of iterations between rendering in runtime


def save_collapsed_wave(coefficient_matrix: np.ndarray, input_path: str, patterns: np.ndarray) -> np.ndarray:
    """
    Saves an image of the collapsed wave, with width 1000 and preserves the aspect ratio
    :param coefficient_matrix: The wave matrix
    :param input_path: The path of the input_examples image
    :param patterns: The numpy array of the patterns
    :return: An image of the collapsed wave
    """
    # Get the dimensions of the output image
    w, h, _ = coefficient_matrix.shape
    num_channels = patterns[0].ndim

    # Create the output image as an array
    final_image = patterns[np.where(coefficient_matrix[:, :])[2]][:, 0, 0, :].reshape(w, h, num_channels)

    # Calculate the upscale_parameter
    upscale_parameter = (DEFAULT_OUT_VID_HEIGHT, (min(w, h) * DEFAULT_OUT_VID_HEIGHT) // max(w, h))

    # Create the image from the array and up sample it
    im = Img.fromarray(final_image).resize(upscale_parameter, resample=Img.NONE)

    # Save the image
    file_name = f"WFC_{ntpath.basename(input_path)}"
    im.save(file_name)
    return final_image


def show_iteration(iteration: int, patterns: np.ndarray, coefficient_matrix: np.ndarray) -> np.ndarray:
    """
    Shows the state of the wave in this iteration of the algorithm
    :param iteration: The iteration of the algorithm
    :param patterns: The ndarray of the patterns
    :param coefficient_matrix: The ndarray representing the wave
    :return: A ndarray representing the image of the wave in the current iterations, all un-collapsed cells are with the
    mean color of all the valid patterns for the cell.
    """
    res = image_from_coefficients(coefficient_matrix, patterns)
    w, h, _ = res.shape
    fig, axs = plt.subplots()
    axs.imshow(res)
    collapsed = num_of_collapsed_cells(coefficient_matrix)
    axs.set_title(f"cells collapsed: {collapsed} out of {w * h}, done {round(100 * collapsed / (w * h), 2)}%")
    fig.suptitle(f"iteration number: {iteration}")
    plt.show()
    return res


def save_iterations_to_video(images: List[np.ndarray], input_path: str) -> None:
    """
    Saves all the images of iterations of the algorithm to a video
    :param images: A list of ndarrays of the state of the wave during iterations of the algorithm
    :param input_path: The path of the input_examples image
    """
    w, h, _ = images[0].shape

    # Calculate the upscale_parameter for the video
    upscale_parameter = DEFAULT_OUT_VID_HEIGHT // max(w, h)

    # Calculate the time_sample_parameter for the video, so that the output video will be in DEFAULT_FPS fps
    time_sample_parameter = 1
    if len(images) > DEFAULT_FPS * DEFAULT_VIDEO_LENGTH:
        time_sample_parameter = len(images) // (DEFAULT_FPS * DEFAULT_VIDEO_LENGTH)

    # Upscale and subsample over time the images list
    images = [image.repeat(upscale_parameter, axis=0).repeat(upscale_parameter, axis=1)
              for image in images[::time_sample_parameter]]

    # Save the output video
    out_name = f"WFC_{ntpath.basename(input_path).split('.')[0]}.mp4"
    clip = ImageSequenceClip(images, fps=DEFAULT_FPS)
    clip.write_videofile(out_name, fps=DEFAULT_FPS)


def image_from_coefficients(coefficient_matrix: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """
    Generates an image of the state of the wave function mid-run. every cell is the mean of all valid patterns for it
    :param coefficient_matrix: The ndarray of the wave function
    :param patterns: The ndarray of the patterns
    :return: The image of the state of the wave function
    """
    # Every cell is the sum of the colors of its valid patterns, divided by their number
    color_sums = coefficient_matrix.astype(float) @ patterns[:, 0, 0].astype(float)
    return (color_sums / np.sum(coefficient_matrix, axis=2, keepdims=True)).astype(int)


class Preview:
    """
    An image of the state of the wave mid-run, same as image_from_coefficients, that only redraws the changed cells
    """

    def __init__(self, wave: Wave, patterns: np.ndarray):
        """
        :param wave: The wave
        :param patterns: The ndarray of the patterns
        """
        self.patterns = patterns
        self.image = image_from_coefficients(wave.to_matrix(), patterns).astype(np.uint8)

    def update(self, wave: Wave) -> None:
        """
        Redraws the cells that were changed up to the last observation
        :param wave: The wave
        """
        if wave.observed_changes:
            rows, cols = np.divmod(np.array(wave.observed_changes), wave.stride)
            masks = domains_to_masks([wave.cells[ind] for ind in wave.observed_changes], wave.num_patterns)
            self.image[rows - wave.border, cols - wave.border] = image_from_coefficients(masks[None], self.patterns)[0]


def num_of_collapsed_cells(coefficient_matrix: np.ndarray) -> int:
    """
    Calculates the number of collapsed cells in the wave matrix
    :param coefficient_matrix: The wave matrix
    :return: The number of collapsed cells
    """
    return np.count_nonzero(np.sum(coefficient_matrix, axis=2) == 1)


def progress_percentage(max_work: int, curr_work: int) -> int:
    """
    :param max_work: Total work to be done, in this case - number of cells to collapse
    :param curr_work: The amount of work done so far, in this case - number of cells collapsed
    :return: The percentage of work done
    """
    return int(100 * (curr_work / float(max_work)))


def progress_bar(max_work: int, curr_work: int) -> None:
    """
    Prints a progress bar of the algorithm run to stdout
    :param max_work: Total work to be done, in this case - number of cells to collapse
    :param curr_work: The amount of work done so far, in this case - number of cells collapsed
    """
    # Calculate percentage of work done
    percentage = progress_percentage(max_work, curr_work)

    # Create and print the progress bar
    bar = '█' * percentage + '-' * (100 - percentage)
    print(f"\r|{bar}| {round(percentage, 2)}% ", end='\b')
