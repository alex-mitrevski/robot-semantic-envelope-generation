import base64
import numpy as np
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from bs4 import BeautifulSoup
import cv2

from rse.semantics.episode_descriptors.descriptor_base import ExecutionDescriptorBase

class SpaceOmExecutionDescriptor(ExecutionDescriptorBase):
    def __init__(self, name: str,
                 vlm_name: str,
                 system_prompt: str,
                 description_prompt: str):
        super(SpaceOmExecutionDescriptor, self).__init__(name=name,
                                                         system_prompt=system_prompt,
                                                         description_prompt=description_prompt)
        self.vlm_name = vlm_name
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.vlm_name,
                                                                        torch_dtype=torch.bfloat16,
                                                                        device_map=self.device)
        self.processor = AutoProcessor.from_pretrained(self.vlm_name,
                                                       device_map=self.device)
        self.prompt_length = len(description_prompt) + sum([len(x) for x in system_prompt])

    def get_description(self, image: np.ndarray) -> str:
        """Generates a description of the image. Returns an empty string if any
        issues are encountered during the output processing.

        Keyword arguments:
        image: np.ndarray -- Image to describe

        """
        encoded_image = base64.b64encode(cv2.imencode('.jpg', image)[1].tobytes()).decode()

        chat = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
                {"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": self.description_prompt}]}
            ]
        text_input = self.processor.apply_chat_template(chat,
                                                        tokenize=False,
                                                        add_generation_prompt=True)
        inputs = self.processor(text=[text_input],
                                images=[encoded_image],
                                return_tensors="pt").to(self.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        output = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # we remove the prompt from the output
        output = output[self.prompt_length:]

        answer = output[output.find('<answer>'):]
        answer_xml = BeautifulSoup(answer, 'lxml')
        if answer_xml is None:
            self.logger.error(f'Ignoring response {output} as it is not in the expected format')
            return ''

        answer_entry = answer_xml.find('answer')
        if answer_entry is None:
            self.logger.error(f'Ignoring response {output} as it is not in the expected format')
            return ''

        description_str = answer_entry.contents[0].strip().rstrip()
        return description_str
