import argparse

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS, SUMMARY_TYPES
from rse.lm_utils import MODELS
from rse.skills.skill_interface import SkillInterface
from rse.lm_utils.lm_interface import LMInterface

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 extract_skill_envelopes.py -e /path/to/episode-summaries-file -r /path/to/result-file -v vocabulary_type (nominal or small)')
    parser.add_argument('-e', '--episode-summaries-file', type=str, required=True,
                        help='File with episode summaries')
    parser.add_argument('-r', '--result-file', type=str, required=True,
                        help='File where skill summaries will be saved')
    parser.add_argument('-v', '--vocabulary_type', type=str, default='nominal',
                        choices=['nominal', 'small'],
                        help='Vocabulary to be used for summary extraction (nominal or small, default nominal)')
    args = parser.parse_args()

    for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
        print(f'Processing skill "{skill_name}" with description "{skill_description}"')
        skill_interface = SkillInterface(skill_name=skill_name,
                                        skill_description=skill_description,
                                        observation_keys={'image': 'head_camera_image'})

        for model_name in MODELS.keys():
            llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
            for summary_type in SUMMARY_TYPES:
                skill_interface.get_skill_envelope(episode_summaries_file_path=args.episode_summaries_file,
                                                   vocabulary_type=args.vocabulary_type,
                                                   summary_type=summary_type,
                                                   llm_client=llm_client,
                                                   output_fn=output_fn,
                                                   model_name=model_name,
                                                   model_specs=model_specs,
                                                   skill_envelopes_file_path=args.result_file)