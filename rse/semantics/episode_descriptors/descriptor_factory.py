class VLMFrameworks(object):
    ollama = 'ollama'
    transformers = 'transformers'

class ExecutionDescriptorFactory(object):
    @staticmethod
    def get_execution_descriptor(framework: str,
                                 vlm_name: str,
                                 system_prompt: tuple[str],
                                 description_prompt: str):
        """Creates an instance of an execution descriptor from the desired framework.
        The allowed frameworks are defined in descriptor_factory.VLMFrameworks.
        Raises a ValueError if the framework is not one of the allowed values.

        Keyword arguments:
        framework: str -- The name of the LLM framework that should be used (such as ollama or transformers)
        vlm_name: str -- The name of the VLM model to use for feature extraction
        system_prompt: tuple[str] -- The system prompt to use in extraction calls
        description_prompt: str -- The prompt to use for extracting descriptions

        """
        if framework == VLMFrameworks.ollama:
            from rse.semantics.episode_descriptors.ollama import OllamaExecutionDescriptor
            return OllamaExecutionDescriptor(name=VLMFrameworks.ollama,
                                             vlm_name=vlm_name,
                                             system_prompt=system_prompt,
                                             description_prompt=description_prompt)
        elif framework == VLMFrameworks.transformers:
            from rse.semantics.episode_descriptors.space_om import SpaceOmExecutionDescriptor
            return SpaceOmExecutionDescriptor(name=VLMFrameworks.transformers,
                                              vlm_name=vlm_name,
                                              system_prompt=system_prompt,
                                              description_prompt=description_prompt)
        else:
            raise ValueError(f'[get_execution_descriptor] Received unknown framework name: {framework}')