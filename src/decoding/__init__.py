from abc import ABC, abstractmethod

from cl import Spike

class BaseDecoding(ABC):

    def get_action_name(self, action: int) -> str:
        """ Gets a readable name for an action. """
        return f"action_{action}"

    @abstractmethod
    def collect_spikes(self, spikes: list[Spike]):
        """ Collect spikes observed during a game loop. """
        ...

    @abstractmethod
    def step(self, timestamp: int) -> tuple[int, list[float]]:
        """ Take one step of the decoder, which returns the decoded action and the score for each action. """
        ...


from .count_decoding import CountDecoding
