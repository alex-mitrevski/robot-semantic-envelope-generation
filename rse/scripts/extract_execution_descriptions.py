import argparse

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS
from rse.skills.skill_interface import SkillInterface

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 extract_execution_descriptions.py -d db-name -p /path/to/description/dir -v vocabulary_type (nominal or small)')
    parser.add_argument('-d', '--data-dir', type=str, required=True,
                        help='Directory where episode description files will be saved')
    parser.add_argument('-db', '--db', type=str, default='jessie',
                        help='Name of a MongoDB database with execution data (default jessie)')
    parser.add_argument('-o', '--observation-key', type=str, default='head_camera',
                        help='Camera observation to use for generating descriptions (default head_camera)')
    parser.add_argument('-v', '--vocabulary_type', type=str, default='nominal',
                        choices=['nominal', 'small'],
                        help='Vocabulary to be used for summary extraction (nominal or small, default nominal)')
    args = parser.parse_args()

    for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
        print(f'Processing skill "{skill_name}" with description "{skill_description}"')
        skill_interface = SkillInterface(skill_name=skill_name,
                                         skill_description=skill_description)

        skill_interface.extract_episode_descriptions(db_name=args.db,
                                                     data_dir=args.data_dir,
                                                     camera_observation_key=args.observation_key,
                                                     vocabulary_type=args.vocabulary_type)