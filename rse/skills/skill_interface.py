import os
import ast
import time
import yaml
import numpy as np

from rse.skills import COFFAIL_NOMINAL_DATA_SEGMENTATIONS
from rse.logging.logger import Logger
from rse.semantics import NOMINAL_VOCABULARY, SMALL_VOCABULARY
from rse.semantics.episode_descriptors.descriptor_factory import ExecutionDescriptorFactory
from rse.lm_utils.lm_interface import LMInterface
from coffail_utils.dataset.mongo_dataset import MongoDataset

class SkillInterface(object):
    skill_name = ''
    skill_description = ''
    observation_keys = None
    vlm_framework_name = ''
    vlm_name = ''
    episode_description_interface = None
    logger = None

    def __init__(self, skill_name: str,
                 skill_description: str,
                 observation_keys: dict[str, str]=None,
                 vlm_framework_name='transformers',
                 vlm_name='remyxai/SpaceOm'):
        self.skill_name = skill_name
        self.skill_description = skill_description

        if observation_keys is not None:
            self.observation_keys = dict(observation_keys)

        self.vlm_framework_name = vlm_framework_name
        self.vlm_name = vlm_name
        self.episode_description_interface = None
        self.logger = Logger(f'skill-{skill_name}')

        self.system_prompt = f'You are VL-Thinking, a helpful assistant with excellent spatial reasoning ability. ' + \
                              'You should first think about the reasoning process and then provide the answer. ' + \
                              'Use <think>...</think> and <answer>...</answer> tags.'

    def extract_episode_descriptions(self, db_name: str,
                                     data_dir: str,
                                     camera_observation_key: str='head_camera_image',
                                     vocabulary_type: str='nominal'):
        """Generates descriptions for the execution steps in all available skill episodes in the given database.
        The database is expected to have the format used in the COFFAIL dataset.
        Only steps where there is arm motion are considered in the descriptions.
        In the resulting file, the descriptions will be stored in the following format:
        ```
        <first_episode_name>:
          - [[first_episode_step_idx, description]]
          - ...
          - [[last_episode_step_idx, description]]
        ...
        <last_episode_name>:
          - [[first_episode_step_idx, description]]
          - ...
          - [[last_episode_step_idx, description]]
        ```

        Keyword arguments;
        db_name: str -- Name of a MongoDB database with robot execution data (if COFFAIL is used, it should be 'jessie')
        data_dir: str -- Directory in which a YAML file with episode descriptions will be stored.
                         The resulting file will have the path '{data_dir}/{self.skill-name}-descriptions-{vocabulary_type}.yaml'
        camera_observation_key: str -- The camera observation to be used for generating execution descriptions (default 'head_camera')
        vocabulary_type: str -- Type of vocabulary to be used for generating the descriptions (nominal or small) (default 'nominal')

        """
        descriptions_file_path = f'{data_dir}/{self.skill_name}-descriptions-{vocabulary_type}.yaml'

        # we read any existing episode descriptions so that we don't repeat
        # the generation of episodes that have already been processed
        episode_descriptions = {}
        if os.path.isfile(descriptions_file_path):
            self.logger.info(f'Loading descriptions from {descriptions_file_path}')
            with open(descriptions_file_path, 'r') as yaml_file:
                episode_descriptions = yaml.safe_load(yaml_file)

        # we set the vocabulary accordingly so that we can then set the summary prompt correctly
        vocabulary = self.get_vocabulary_from_type(vocabulary_type)

        description_prompt = f'A robot is trying to {self.skill_description}. Provide a description of what the robot is doing in the current scene. ' + \
                             'Provide the description in term of relations that involve the robot.' + \
                             'Use the following unary and binary relations that the robot knows about in your description: ' + \
                             ', '.join(vocabulary)

        db_client = MongoDataset.get_db_client()
        database = db_client[db_name]
        data_collection_names = [name for name in database.list_collection_names()
                                 if self.skill_name in name]

        self.logger.info(f'Found {len(data_collection_names)} episodes for skill {self.skill_name} in database {db_name}')

        self.episode_description_interface = ExecutionDescriptorFactory.get_execution_descriptor(framework=self.vlm_framework_name,
                                                                                                 vlm_name=self.vlm_name,
                                                                                                 system_prompt=self.system_prompt,
                                                                                                 description_prompt=description_prompt)

        # each collection is a single execution episode, where each document is one execution step
        prev_action = np.zeros(6)
        current_action = np.zeros(6)
        for _, collection_name in enumerate(data_collection_names):
            if collection_name in episode_descriptions:
                self.logger.info(f'{collection_name} has already been processed; skipping episode')
                continue

            episode_descriptions[collection_name] = []

            self.logger.info(f'Processing episode {collection_name}')
            collection = database[collection_name]
            collection_docs = collection.find()
            for episode_step_count, doc in enumerate(collection_docs):
                if episode_step_count > COFFAIL_NOMINAL_DATA_SEGMENTATIONS[self.skill_name][collection_name][1]:
                    self.logger.info(f'Skipping steps from {episode_step_count} onwards as they do not belong to the skill of interest')
                    break

                prev_action = current_action
                current_action = np.array(doc['action'])
                linear_action_diff_norm = np.linalg.norm(current_action[0:3] - prev_action[0:3])
                angular_action_diff_norm = np.linalg.norm(current_action[3:] - prev_action[3:])

                # we skip the current observation if the robot hasn't performed an action
                if linear_action_diff_norm < 1e-5 and angular_action_diff_norm < 1e-5:
                    self.logger.warn(f'Skipping step {episode_step_count}')
                    continue

                # we extract all observations
                self.logger.info(f'Processing step {episode_step_count}')
                observations = {}
                for _, obs_name in self.observation_keys.items():
                    observations[obs_name] = np.array(doc['observation'][obs_name])

                description = self.episode_description_interface.get_description(observations[camera_observation_key])
                if not description:
                    self.logger.warn(f'No description was obtained for step {episode_step_count}')
                    continue

                # we save the descriptions to a file for further processing
                episode_descriptions[collection_name].append([episode_step_count, description])
                with open(descriptions_file_path, 'w') as f:
                    yaml.dump(episode_descriptions, f)
        self.logger.info('Done processing')

    def extract_episode_summaries(self, data_dir: str,
                                  vocabulary_type: str,
                                  summary_type: str,
                                  llm_client,
                                  output_fn,
                                  model_name: str,
                                  model_specs: str,
                                  summaries_file_path: str) -> None:
        """Generates summaries of the given summary type for all skill episodes,
        using previously extracted episode step descriptions. The summaries are generated
        with the given model and saved to a YAML file at the given result path. 
        All summaries in the file are stored as nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>:
              <episode_name>: <summary>
        ```

        Keyword arguments:
        data_dir: str -- Directory in which a YAML file with episode descriptions can be found.
                         The file is expected to have the path '{data_dir}/{self.skill-name}-descriptions-{vocabulary_type}.yaml'
        vocabulary_type: str -- Type of vocabulary to be used for generating the summaries (nominal or small)
        summary_type: str -- Type of the summary (episode_ltl or episode_summary)
        llm_client -- Client for interacting with an LLM
        output_fn -- Function handle for obtaining LLM output
        model_name: str -- Name of the model that should be used for generating the summary (e.g. 'claude')
        model_specs: str -- Name of the concrete LLM to be used (e.g. `claude-sonnet-4-6`)
        summaries_file_path: str -- Path to a YAML file where episode summaries are saved

        """
        episode_descriptions_file_path = f'{data_dir}/{self.skill_name}-descriptions-{vocabulary_type}.yaml'
        episode_descriptions = {}
        if os.path.isfile(episode_descriptions_file_path):
            self.logger.info(f'Loading descriptions from {episode_descriptions_file_path}')
            with open(episode_descriptions_file_path, 'r') as yaml_file:
                episode_descriptions = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{episode_descriptions_file_path} is not a descriptions file')

        self.logger.info(f'Starting annotation processing with model {model_name} and extraction mode {summary_type}')
        self.logger.info(f'Using base prompt {base_prompt}')

        # if the file already exists, we read the existing data
        # so that we avoid processing episodes twice
        summaries = {}
        if os.path.isfile(summaries_file_path):
            self.logger.info(f'Loading summaries from {summaries_file_path}')
            with open(summaries_file_path, 'r') as yaml_file:
                summaries = yaml.safe_load(yaml_file)

        if self.skill_name not in summaries:
            summaries[self.skill_name] = {}

        if model_name not in summaries[self.skill_name]:
            summaries[self.skill_name][model_name] = {}

        if summary_type not in summaries[self.skill_name][model_name]:
            summaries[self.skill_name][model_name][summary_type] = {}

        # we set the vocabulary accordingly so that we can then set the summary prompt correctly
        vocabulary = self.get_vocabulary_from_type(vocabulary_type)

        episode_ltl_prompt = f"We have a list of observations of a robot performing the task '{self.skill_description}'. " +\
                             "Use the observations to extract a linear temporal logic formula that describes the execution. " +\
                             f"The formula should only include known relations from the following list: {vocabulary}. " +\
                             "The formula should be your only output."

        episode_summary_prompt = f"We have a list of observations of a robot performing the task '{self.skill_description}'. " +\
                                 "Use the observations to extract a one-sentence summary of conditions that should hold during the execution. " +\
                                 f"The conditions should only refer to known relations from the following list: {vocabulary}. " +\
                                 "The summary should be your only output."

        base_prompt = ""
        if summary_type == 'episode_ltl':
            base_prompt = episode_ltl_prompt
        elif summary_type == 'episode_summary':
            base_prompt = episode_summary_prompt

        # we extract the summaries for all episodes under the given summary extraction mode
        for episode_name in episode_descriptions:
            if episode_name in summaries[self.skill_name][model_name][summary_type]:
                self.logger.warn(f'Skipping {episode_name}, as the episode has already been processed')
                continue

            # we extract the episode step descriptions as stored in 'extract_episode_descriptions'
            self.logger.info(f'Processing {episode_name}')
            descriptions = [x for _, x in episode_descriptions[episode_name]]
            descriptions_str = ' '.join(descriptions)

            # we append the descriptions to the extraction prompt
            summary_prompt = base_prompt + " " + f"The observations are as follows: {descriptions_str}"

            # we allow for some failed LLM client calls by repeating the call if necessary
            successful_call = False
            max_attempts = 5
            attempt_count = 0
            while not successful_call and attempt_count < max_attempts:
                try:
                    output = output_fn(client=llm_client,
                                       prompt=summary_prompt,
                                       image=None,
                                       model_name=model_specs)

                    # we remove any new line characters in the output because we want a one-line summary
                    output = output.replace('\n', ' ')

                    summaries[self.skill_name][model_name][summary_type][episode_name] = output
                    with open(summaries_file_path, 'w') as f:
                        yaml.dump(summaries, f)
                    successful_call = True
                except:
                    time.sleep(0.5)
                    attempt_count += 1

            if not successful_call:
                self.logger.error(f'Too many unsuccessful server calls for {episode_name}; skipping episode')
        self.logger.info('Done processing')

    def get_skill_envelope(self, episode_summaries_file_path: str,
                           vocabulary_type: str,
                           summary_type: str,
                           llm_client,
                           output_fn,
                           model_name: str,
                           model_specs: str,
                           skill_envelopes_file_path: str):
        """Generates a skill execution envelope of the given summary type,
        using the episode descriptions in the episodes summaries file.
        The summary is generated with the given model and saved to a YAML file
        at the given result path. In the file, all summaries are saved as nested
        dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <summary>
        ```

        Keyword arguments:
        episode_summaries_file_path: str -- Path to a YAML file where episode summaries are stored
        vocabulary_type: str -- Type of vocabulary to be used for generating the summary (nominal or small)
        summary_type: str -- Type of the summary (episode_ltl or episode_summary)
        llm_client -- Client for interacting with an LLM
        output_fn -- Function handle for obtaining LLM output
        model_name: str -- Name of the model that should be used for generating the summary (e.g. 'claude')
        model_specs: str -- Name of the concrete LLM to be used (e.g. `claude-sonnet-4-6`)
        skill_envelopes_file_path: str -- Path to a YAML file where skill summaries are saved

        """
        episode_summaries = {}
        if os.path.isfile(episode_summaries_file_path):
            self.logger.info(f'Loading summaries from {episode_summaries_file_path}')
            with open(episode_summaries_file_path, 'r') as yaml_file:
                episode_summaries = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{episode_summaries_file_path} is not a valid file')

        skill_envelopes = {}
        if os.path.isfile(skill_envelopes_file_path):
            self.logger.info(f'Loading summaries from {skill_envelopes_file_path}')
            with open(skill_envelopes_file_path, 'r') as yaml_file:
                skill_envelopes = yaml.safe_load(yaml_file)

        if self.skill_name not in skill_envelopes:
            skill_envelopes[self.skill_name] = {}

        if model_name not in skill_envelopes[self.skill_name]:
            skill_envelopes[self.skill_name][model_name] = {}

        self.logger.info(f'Processing summaries by model {model_name}')
        summary_str = ''
        for episode_name in episode_summaries[self.skill_name][model_name][summary_type]:
            summary_str += f'- {episode_summaries[self.skill_name][model_name][summary_type][episode_name]} '

        # we set the vocabulary accordingly so that we can then set the summary prompt correctly
        vocabulary = self.get_vocabulary_from_type(vocabulary_type)

        skill_summary_prompt = ''
        if 'summary' in summary_type:
            skill_summary_prompt = f"A robot needs to perform the task '{self.skill_description}'. " +\
                                    f"For {len(episode_summaries[self.skill_name][model_name][summary_type].keys())} execution episodes, we have the following list of summaries of conditions that held during each respective episode:\n{summary_str}.\n" +\
                                    "Based on these summaries, extract a one-sentence summary of conditions that should hold during the execution of the skill. " +\
                                    f"The conditions should only refer to known relations from the following list: {vocabulary}. " +\
                                    "The summary should be your only output."
        elif 'ltl' in summary_type:
            skill_summary_prompt = f"A robot needs to perform the task '{self.skill_description}'. " +\
                                    f"For {len(episode_summaries[self.skill_name][model_name][summary_type].keys())} execution episodes, we have the following list of linear temporal logic formulas summarising the conditions that held during each respective episode:\n{summary_str}.\n" +\
                                    "Based on these summaries, extract a linear temporal logic formula that describes the execution. " +\
                                    f"The formula should only include known relations from the following list: {vocabulary}. " +\
                                    "The formula should be your only output."

        self.logger.info(f'Generating summary of type {summary_type}')
        successful_call = False
        max_attempts = 5
        attempt_count = 0
        while not successful_call and attempt_count < max_attempts:
            try:
                output = output_fn(client=llm_client,
                                   prompt=skill_summary_prompt,
                                   image=None,
                                   model_name=model_specs)

                # we remove any new line characters in the output because we want a one-line summary
                output = output.replace('\n', ' ')
                skill_envelopes[self.skill_name][model_name][summary_type] = output

                with open(skill_envelopes_file_path, 'w') as f:
                    yaml.dump(skill_envelopes, f)

                successful_call = True
            except Exception as exc:
                self.logger.error(exc)
                time.sleep(0.5)
                attempt_count += 1

        if successful_call:
            self.logger.info('Done processing')
            return skill_envelopes[self.skill_name][model_name][summary_type]
        else:
            self.logger.error(f'Too many unsuccessful server calls; the envelope could not be generated successfully')
            return None

    def get_monitoring_graph(self, skill_envelope_file_path: str,
                             model_name: str,
                             summary_type: str,
                             graphs_file_path: str):
        """Generates a string representing a graph of execution states.
        The graph is generated from an execution envelope taken from the provided skill
        summaries file, for the given summary type which was generated by the given model.
        Graphs are saved in a YAML file at the given result path as
        nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <graph string>
        ```

        Keyword arguments:
        skill_envelope_file_path: str -- Path to a YAML file where skill execution envelopes are stored
        model_name: str -- Name of a model that was used to generate an execution summary
        summary_type: str -- Type of the summary that was generated
        graphs_file_path: str -- Path to a YAML file where execution graphs are saved

        """
        skill_envelopes = {}
        if os.path.isfile(skill_envelope_file_path):
            self.logger.info(f'Loading envelopes from {skill_envelope_file_path}')
            with open(skill_envelope_file_path, 'r') as yaml_file:
                skill_envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{skill_envelope_file_path} is not a valid file')

        llm_client, output_fn, model_specs = LMInterface.get_model_params('claude')
        execution_graphs = {}
        if os.path.isfile(graphs_file_path):
            self.logger.info(f'Loading existing graphs from {graphs_file_path}')
            with open(graphs_file_path, 'r') as yaml_file:
                execution_graphs = yaml.safe_load(yaml_file)

        if self.skill_name not in execution_graphs:
            execution_graphs[self.skill_name] = {}

        if model_name not in execution_graphs[self.skill_name]:
            execution_graphs[self.skill_name][model_name] = {}

        summary = skill_envelopes[self.skill_name][model_name][summary_type]
        prompt = f"Convert the following temporal description of a task '{self.skill_description}' " +\
                 f"into graph states to describe the conditions that need to hold in each execution state: '{summary}'. " +\
                 "Assign meaningful names to all states. Your output should be in the form of a Python dictionary. " +\
                 "The dictionary should also include an entry 'transitions' that includes valid transitions between the states. " +\
                 "The dictionary should be your only output. Remove all display formatting in the output."

        successful_call = False
        max_attempts = 5
        attempt_count = 0
        while not successful_call and attempt_count < max_attempts:
            try:
                output = output_fn(client=llm_client,
                                   prompt=prompt,
                                   image=None,
                                   model_name=model_specs)

                # we do some cleanup of the generated graph to make it valid JSON that
                # can then be converted to a Python dictionary during execution
                output = output.replace('\n', ' ')
                output = output.replace("'", '"')
                output = output.replace('True', 'true')
                output = output.replace('False', 'false')

                execution_graphs[self.skill_name][model_name][summary_type] = output

                with open(graphs_file_path, 'w') as f:
                    yaml.dump(execution_graphs, f)

                successful_call = True
            except Exception as exc:
                self.logger.error(exc)
                time.sleep(0.5)
                attempt_count += 1

        if successful_call:
            self.logger.info('Done processing')
        else:
            self.logger.error(f'Too many unsuccessful server calls; the graph could not be generated successfully')

    def lift_envelope_and_monitoring_graph(self, skill_envelope_file_path: str,
                                           graphs_file_path: str,
                                           model_name: str,
                                           summary_type: str):
        """Creates a lifted version of the envelope and graph for the provided skill, for the given
        summary type and model. The lifted envelopes and graphs are saved in files that have
        the same paths as skill_envelope_file_path and graphs_file_path respectively, but
        with suffix '-lifted' appended to the file name.

        Lifted envelopes are saved in a YAML file at the given result path as
        nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <lifted envelope>
        ```

        Lifted envelopes are also saved in a YAML file at the given result path as
        nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <lifted graph string>
        ```

        Keyword arguments:
        skill_envelope_file_path: str -- Path to a YAML file where skill execution envelopes are stored
        graphs_file_path: str -- Path to a YAML file where execution graphs are stored
        model_name: str -- Name of a model that was used to generate an execution summary
        summary_type: str -- Type of the summary that was generated

        """
        skill_envelopes = {}
        if os.path.isfile(skill_envelope_file_path):
            self.logger.info(f'Loading envelopes from {skill_envelope_file_path}')
            with open(skill_envelope_file_path, 'r') as yaml_file:
                skill_envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{skill_envelope_file_path} is not a valid file')

        execution_graphs = {}
        if os.path.isfile(graphs_file_path):
            self.logger.info(f'Loading graphs from {graphs_file_path}')
            with open(graphs_file_path, 'r') as yaml_file:
                execution_graphs = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{graphs_file_path} is not a valid file')

        if self.skill_name not in execution_graphs:
            raise ValueError(f'No execution graphs given for skill {self.skill_name}')

        if model_name not in execution_graphs[self.skill_name]:
            raise ValueError(f'No execution graphs given for skill {self.skill_name} and model {model_name}')

        if summary_type not in execution_graphs[self.skill_name][model_name]:
            raise ValueError(f'No execution graphs given for skill {self.skill_name}, model {model_name}, and summary type {summary_type}')

        # we read the existing lifted envelopes
        envelopes_file_path, envelopes_file_name = os.path.split(skill_envelope_file_path)
        lifted_envelopes_file_name = f'{envelopes_file_name[0:envelopes_file_name.find('.yaml')]}-lifted.yaml'
        lifted_envelopes_file_path = os.path.join(envelopes_file_path, lifted_envelopes_file_name)
        lifted_envelopes = {}
        if os.path.isfile(lifted_envelopes_file_path):
            self.logger.info(f'Loading lifted envelopes from {lifted_envelopes_file_path}')
            with open(lifted_envelopes_file_path, 'r') as yaml_file:
                lifted_envelopes = yaml.safe_load(yaml_file)
        if self.skill_name not in lifted_envelopes:
            lifted_envelopes[self.skill_name] = {}
        if model_name not in lifted_envelopes[self.skill_name]:
            lifted_envelopes[self.skill_name][model_name] = {}

        # we read the existing lifted graphs
        execution_graphs_file_path, execution_graphs_file_name = os.path.split(graphs_file_path)
        lifted_graphs_file_name = f'{execution_graphs_file_name[0:execution_graphs_file_name.find('.yaml')]}-lifted.yaml'
        lifted_graphs_file_path = os.path.join(execution_graphs_file_path, lifted_graphs_file_name)
        lifted_graphs = {}
        if os.path.isfile(lifted_graphs_file_path):
            self.logger.info(f'Loading lifted graphs from {lifted_graphs_file_path}')
            with open(lifted_graphs_file_path, 'r') as yaml_file:
                lifted_graphs = yaml.safe_load(yaml_file)
        if self.skill_name not in lifted_graphs:
            lifted_graphs[self.skill_name] = {}
        if model_name not in lifted_graphs[self.skill_name]:
            lifted_graphs[self.skill_name][model_name] = {}

        # we skip the request if a lifted version of the graph has already been created
        if summary_type in lifted_graphs[self.skill_name][model_name]:
            self.logger.info(f'A lifted version of the graph for skill {self.skill_name} for model {model_name} and summary type {summary_type} has already been created; skipping request')
            return

        prompt = f'Extract named entities from the following command: "{self.skill_description}". ' +\
                'Your output should be in the form of a dictionary {"X1": entity_1, ..., "Xn": entity_n}..., where X1, ..., Xn are variables, ' +\
                'and entity_1, ..., entity_n are grounded to real-world objects named in the sentence. ' +\
                'Leave the variables unchanged in the output dictionary. The entities should only name objects. The dictionary should be your only output.'

        llm_client, output_fn, model_specs = LMInterface.get_model_params('claude')
        successful_call = False
        max_attempts = 5
        attempt_count = 0
        grounding_dict_str = ''
        self.logger.info('Extracting grounding dictionary')
        while not successful_call and attempt_count < max_attempts:
            try:
                grounding_dict_str = output_fn(client=llm_client,
                                               prompt=prompt,
                                               image=None,
                                               model_name=model_specs)
                grounding_dict_str = grounding_dict_str.replace('\n', ' ')
                grounding_dict_str = grounding_dict_str.replace("'", '"')

                successful_call = True
            except Exception as exc:
                self.logger.error(exc)
                time.sleep(0.5)
                attempt_count += 1

        if not successful_call:
            self.logger.error(f'Too many unsuccessful server calls; lifting could not be performed successfully')
            return

        grounding_dict = {}
        try:
            grounding_dict = ast.literal_eval(grounding_dict_str)
            self.logger.info(f'Grounding dictionary extracted: {grounding_dict}')
        except Exception as exc:
            self.logger.error(f'Grounding dictionary for string {grounding_dict_str} could not be processed; skipping request')
            self.logger.error(f'{str(exc)}')
            return

        envelope = skill_envelopes[self.skill_name][model_name][summary_type]
        graph = execution_graphs[self.skill_name][model_name][summary_type]

        # we replace all instances of the concrete objects in the skill description with variables
        for var, val in grounding_dict.items():
            envelope = envelope.replace(val, var)
            graph = graph.replace(val, var)

        # we store the lifted envelope
        lifted_envelopes[self.skill_name][model_name][summary_type] = envelope
        with open(lifted_envelopes_file_path, 'w') as f:
            self.logger.info(f'Saving lifted envelope to {lifted_envelopes_file_path}')
            yaml.dump(lifted_envelopes, f)

        # we store the lifted execution graph
        lifted_graphs[self.skill_name][model_name][summary_type] = graph
        with open(lifted_graphs_file_path, 'w') as f:
            self.logger.info(f'Saving lifted graph to {lifted_envelopes_file_path}')
            yaml.dump(lifted_graphs, f)

        self.logger.info('Done processing')

    def get_vocabulary_from_type(self, vocabulary_type: str) -> list[str]:
        vocabulary = []
        if vocabulary_type == 'nominal':
            vocabulary = NOMINAL_VOCABULARY
        else:
            vocabulary = SMALL_VOCABULARY
        return vocabulary
