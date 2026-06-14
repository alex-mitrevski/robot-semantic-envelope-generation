import base64
import cv2
import numpy as np
import ollama

from rse.semantics.episode_descriptors.descriptor_base import ExecutionDescriptorBase

class OllamaExecutionDescriptor(ExecutionDescriptorBase):
    def __init__(self, name: str,
                 vlm_name: str,
                 system_prompt: str,
                 description_prompt: str):
        super(OllamaExecutionDescriptor, self).__init__(name=name,
                                                        system_prompt=system_prompt,
                                                        description_prompt=description_prompt)
        self.vlm_name = vlm_name
        self.ollama_client = ollama.Client()

    def get_description(self, image: np.ndarray) -> str:
        """Generates a description of the image. Returns an empty string if any
        issues are encountered during the output processing.

        Keyword arguments:
        image: np.ndarray -- Image to describe

        """
        encoded_image = base64.b64encode(cv2.imencode('.jpg', image)[1].tobytes()).decode()

        # we call the VLM to generate a description
        response_gen = self.ollama_client.chat(model=self.vlm_name,
            messages=[
            {
                'role': 'user',
                'content': self.description_prompt,
                'images': [encoded_image]
            }],
            stream=True)

        response_str = ''
        try:
            for part in response_gen:
                response_str += part['message']['content']
        except Exception as exc:
            self.logger.error('Invalid response received; skipping')
            return ''

        return response_str
