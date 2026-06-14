import abc
import numpy as np
import torch

from custom_logger.logger import Logger

class ExecutionDescriptorBase(object):
    # message logger
    logger = None

    def __init__(self, name: str,
                 system_prompt: str,
                 description_prompt: str):
        self.name = name
        self.system_prompt = system_prompt
        self.description_prompt = description_prompt
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.logger = Logger(f'episode-descriptor-{name}')

    @abc.abstractmethod
    def get_description(self, image: np.ndarray) -> str:
        """An abstract method for extracting execution descriptions from an image.

        Keyword arguments:
        image: np.ndarray -- Image to describe

        """
        raise NotImplementedError(f'[episode-descriptor-{self.name}] get_description is not implemented')
