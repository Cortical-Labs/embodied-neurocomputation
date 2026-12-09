import numpy as np
from numpy import ndarray

BooleanStimMask2D = ndarray[tuple[int, int], np.dtype[np.int8]]
""" 2D boolean array of shape (channels, timesteps), where channels==64. """

ChannelBooleanStimMask = ndarray[tuple[int], np.dtype[np.int8]]
""" 1D boolean array, intended for each channel. """
