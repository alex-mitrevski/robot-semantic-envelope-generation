import time
import argparse

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS, SUMMARY_TYPES
from rse.lm_utils import MODELS
from rse.skills.skill_interface import SkillInterface
from rse.lm_utils.lm_interface import LMInterface

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 extract_episode_summaries.py -d /path/to/description/dir -r /path/to/result-file -v vocabulary_type (nominal or small)')
    parser.add_argument('-d', '--data-dir', type=str, required=True,
                        help='Directory where episode description files are saved')
    parser.add_argument('-r', '--result-file', type=str, required=True,
                        help='File where episode summaries will be saved')
    parser.add_argument('-v', '--vocabulary_type', type=str, default='nominal',
                        choices=['nominal', 'small'],
                        help='Vocabulary to be used for summary extraction (nominal or small, default nominal)')
    args = parser.parse_args()

    for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
        print(f'Processing skill "{skill_name}" with description "{skill_description}"')
        skill_interface = SkillInterface(skill_name=skill_name,
                                         skill_description=skill_description)

        for model_name in MODELS.keys():
            llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
            for summary_type in SUMMARY_TYPES:
                # we extract the summaries of the current skill's episode using the given model and vocabulary
                skill_interface.extract_episode_summaries(data_dir=args.data_dir,
                                                          vocabulary_type=args.vocabulary_type,
                                                          summary_type=summary_type,
                                                          llm_client=llm_client,
                                                          output_fn=output_fn,
                                                          model_name=model_name,
                                                          model_specs=model_specs,
                                                          summaries_file_path=args.result_file)

                # we sleep a little between consecutive model requests
                time.sleep(0.5)