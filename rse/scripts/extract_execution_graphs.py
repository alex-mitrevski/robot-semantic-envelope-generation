import argparse

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS, SUMMARY_TYPES, SKILLS_TO_GENERALISE
from rse.lm_utils import MODELS
from rse.skills.skill_interface import SkillInterface

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 extract_execution_graphs.py -e /path/to/envelope-file -r /path/to/result-file')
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
            for summary_type in SUMMARY_TYPES:
                print('Extracting execution graph')
                skill_interface.get_monitoring_graph(skill_envelope_file_path=args.skill_envelopes_file,
                                                     model_name=model_name,
                                                     summary_type=summary_type,
                                                     graphs_file_path=args.result_file)

                if skill_name in SKILLS_TO_GENERALISE:
                    print('Creating lifted versions of the envelope and execution graph')
                    skill_interface.lift_envelope_and_monitoring_graph(skill_envelope_file_path=args.skill_envelopes_file,
                                                                    graphs_file_path=args.result_file,
                                                                    model_name=model_name,
                                                                    summary_type=summary_type)
                else:
                    print(f'{skill_name} will not be lifted because it is not indicated to be generalisable')