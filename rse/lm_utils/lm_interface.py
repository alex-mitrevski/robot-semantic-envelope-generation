from rse.lm_utils import MODELS

class LMInterface(object):
    @staticmethod
    def get_model_params(model_name: str):
        model_client = None
        output_fn = None
        model_specs = None
        if model_name == 'claude':
            import anthropic
            model_client = anthropic.Anthropic()
            output_fn = LMInterface.get_claude_output
        elif model_name == 'deepseek' or model_name == 'gemma':
            import ollama
            model_client = ollama.Client()
            output_fn = LMInterface.get_ollama_output
        model_specs = MODELS[model_name]
        return model_client, output_fn, model_specs

    @staticmethod
    def get_claude_output(client, prompt, image, model_name="claude-sonnet-4-6"):
        if image is not None:
            response = client.messages.create(
                model=model_name,
                max_tokens=1000,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64",
                                           "media_type": "image/jpeg",
                                           "data": image},
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
        else:
            response = client.messages.create(
                model=model_name,
                max_tokens=1000,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
            )
        return response.content[0].text

    def get_ollama_output(client, prompt, image, model_name):
        if image is not None:
            response_gen = client.chat(model=model_name,
                messages=[
                {
                    'role': 'user',
                    'content': prompt,
                    'images': [image]
                }],
                stream=True)
        else:
            response_gen = client.chat(model=model_name,
                messages=[
                {
                    'role': 'user',
                    'content': prompt
                }],
                stream=True)

        response_str = ''
        for part in response_gen:
            response_str += part['message']['content']
        return response_str
