import argparse

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS, SUMMARY_TYPES
from rse.lm_utils import MODELS
from rse.skills.skill_interface import SkillInterface
from rse.lm_utils.lm_interface import LMInterface

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 extract_execution_graphs.py -e /path/to/episode-summaries-file -r /path/to/result-file -v vocabulary_type (nominal or small)')
    parser.add_argument('-e', '--skill-envelopes-file', type=str, required=True,
                        help='File with skill summaries')
    parser.add_argument('-r', '--result-file', type=str, required=True,
                        help='File where execution graphs will be saved')
    args = parser.parse_args()

    for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
        print(f'Processing skill "{skill_name}" with description "{skill_description}"')
        skill_interface = SkillInterface(skill_name=skill_name,
                                        skill_description=skill_description)

        for model_name in MODELS.keys():
            llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
            for summary_type in SUMMARY_TYPES:
                skill_interface.get_monitoring_graph(skill_envelope_file_path=args.skill_envelopes_file,
                                                     model_name=model_name,
                                                     summary_type=summary_type,
                                                     graphs_file_path=args.result_file)