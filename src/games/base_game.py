from abc import abstractmethod
from pathlib import Path
import io
import base64
import gc

import numpy as np
from   numpy import ndarray

import matplotlib
import matplotlib.pyplot as plt

from pydantic import BaseModel

from ..config import BaseConfig

class BaseGame[T: BaseConfig]:
    """ Template for a basic BNN game that follows standard interface for CL applications. """

    def __init__(
        self,
        include_raw_samples: bool = True
        ) -> None:
        self.include_raw_samples = include_raw_samples

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def render(
        self,
        frame: ndarray[tuple[int, int, int], np.dtype[np.uint8]] | None,
        show:  bool = False
        ) -> str:
        """
        Renders a frame from the environment and converts to a base64 encoded PNG, optionally showing it.

        Args:
            frame: (H, W, 3) uint8 NumPy array, when Env render_mode == "rgb_array".
            show:  show the figure window if True (for local testing).
        """
        if not show:
            # Use matplotlib in headless mode
            matplotlib.use("Agg")

        if frame is None:
            # If no frame is provided by the environment, return an empty string.
            return ""

        fig = getattr(self, "_render_fig", None)
        ax  = getattr(self, "_render_ax",  None)
        im  = getattr(self, "_render_im",  None)

        if (fig is None) or (ax is None) or (im is None):
            # On first run, create figure
            fig, ax = plt.subplots()
            im      = ax.imshow(frame)
            ax.set_axis_off()
            if fig.canvas.manager is not None and hasattr(fig.canvas.manager, "set_window_title"):
                fig.canvas.manager.set_window_title("GridworldCollectFoodEnv")
            self._render_fig = fig
            self._render_ax  = ax
            self._render_im  = im
        else:
            # Update existing figure
            im.set_data(frame)

        # Convert to PNG and encode as base64
        file_buffer = io.BytesIO()
        fig.savefig(file_buffer, format="PNG", bbox_inches="tight")
        file_buffer.seek(0)
        png_b64     = base64.b64encode(file_buffer.read()).decode("utf-8")

        if show:
            # Show the figure, use this locally only
            plt.ion()
            plt.pause(0.0001)

        return png_b64

    def close(self):
        """ Cleans up the game instance, especially matplotlib references to avoid memory accumulation. """
        fig = getattr(self, "_render_fig", None)
        ax  = getattr(self, "_render_ax",  None)
        im  = getattr(self, "_render_im",  None)
        if im is not None:
            del self._render_im
        if ax is not None:
            del self._render_ax
        if fig is not None:
            del self._render_fig
        plt.clf()
        plt.close("all")
        gc.collect()

    @abstractmethod
    def run(self, config: T, output_directory: str | Path | None = None) -> float | BaseModel:
        """
        Run the game and return a score.

        Args:
            - config: configuration for this game.
            - output_directory: directory to save a recording.

        Return:
            results of this game as a pydantic object.
        """
        ...