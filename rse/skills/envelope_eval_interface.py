from copy import deepcopy
import os
import time
import base64
import yaml
import numpy as np
from scipy import stats
from PIL import Image
from sentence_transformers import SentenceTransformer

from rse.skills import SKILL_NAMES_AND_DESCRIPTIONS, GT_DESCRIPTIONS, SUMMARY_TYPES, COFFAIL_NOMINAL_DATA_SEGMENTATIONS
from rse.lm_utils import MODELS, VLM_NAMES
from rse.semantics import NOMINAL_VOCABULARY
from rse.lm_utils.lm_interface import LMInterface
from rse.logging.logger import Logger

# should be the last import due to an OpenMP issue (which at least exists on MacOS)
import cv2

class EnvelopeEvaluator(object):
    text_embedding_model = None
    gt_description_embeddings = None
    logger = None

    def __init__(self, sentence_transformer_model='sentence-transformers/all-mpnet-base-v2'):
        self.text_embedding_model = SentenceTransformer(sentence_transformer_model)
        self.logger = Logger('envelope-evaluator')

        self.logger.info('Calculating ground-truth embeddings')
        self.gt_description_embeddings = {}
        for skill_name, gt_description in GT_DESCRIPTIONS.items():
            self.gt_description_embeddings[skill_name] = self.text_embedding_model.encode(gt_description)

    def get_gt_similarities_for_episode_summaries(self, episode_summaries_file_path: str):
        """Calculates the ground-truth similarities of the episode summaries in the given file
        using a semantic similarity model. The mean and standard deviation of the similarity
        distribution are calculated for each skill-model-summary type combination.
        The similarities are returned as a nested dictionary with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>:
                similarities: <list of raw episode similarities>
                mean: <mean similarity>
                std: <similarity standard deviation>
        ```

        Keyword arguments:
        episode_summaries_file_path: str -- Path to a YAML file where episode summaries are stored

        """
        episode_summaries = {}
        if os.path.isfile(episode_summaries_file_path):
            self.logger.info(f'Loading summaries from {episode_summaries_file_path}')
            with open(episode_summaries_file_path, 'r') as yaml_file:
                episode_summaries = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{episode_summaries_file_path} is not a valid file')

        gt_similarities = {}
        for skill_name in episode_summaries:
            self.logger.info(f'Processing skill "{skill_name}"')
            gt_similarities[skill_name] = {}

            for model_name in episode_summaries[skill_name]:
                self.logger.info(f'Processing summaries by model {model_name}')
                gt_similarities[skill_name][model_name] = {}

                for summary_type in episode_summaries[skill_name][model_name]:
                    self.logger.info(f'Processing summaries of type {summary_type}')

                    summaries = []
                    for _, summary in episode_summaries[skill_name][model_name][summary_type].items():
                        self.logger.warn(summary)
                        summaries.append(summary)
                    summary_embeddings = self.text_embedding_model.encode(summaries)

                    self.logger.info(f'Calculating similarities with GT {GT_DESCRIPTIONS[skill_name]}')
                    episode_description_similarities = self.text_embedding_model.similarity(summary_embeddings, self.gt_description_embeddings[skill_name]).numpy().squeeze()

                    gt_similarities[skill_name][model_name][summary_type] = {}
                    gt_similarities[skill_name][model_name][summary_type]['similarities'] = episode_description_similarities.tolist()
                    gt_similarities[skill_name][model_name][summary_type]['mean'] = np.mean(episode_description_similarities).item()
                    gt_similarities[skill_name][model_name][summary_type]['std'] = np.std(episode_description_similarities).item()
                print()
        return gt_similarities

    def get_gt_similarities_for_envelopes(self, skill_envelopes_file_path: str,
                                          envelope_similarities_file_path: str):
        """Calculates the similarities of the envelopes in the given file with the
        ground-truth skill descriptions. Does not process LTL-based envelopes;
        if the similarity with the LTL envelopes is desired as well the conversion
        done by self.convert_ltl_envelopes_to_textual_summaries should be done before.
        The similarities are stored in the resulting file as nested dictionaries
        with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <similarity>
        ```

        Keyword arguments:
        skill_envelopes_file_path: str -- Path to a YAML file where skill execution envelopes are stored
        envelope_similarities_file_path: str -- Path to a YAML file where the calculated similarities will be stored

        """
        if os.path.isfile(skill_envelopes_file_path):
            self.logger.info(f'Loading existing envelopes from {skill_envelopes_file_path}')
            with open(skill_envelopes_file_path, 'r') as yaml_file:
                envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{skill_envelopes_file_path} is not a valid file')

        envelope_similarities = {}
        for skill_name in envelopes:
            envelope_similarities[skill_name] = {}
            for model_name in envelopes[skill_name]:
                envelope_similarities[skill_name][model_name] = {}
                for summary_type, summary in envelopes[skill_name][model_name].items():
                    if 'ltl' in summary_type:
                        self.logger.warn(f'Skipping summary type {summary_type}')
                        continue

                    summary_embedding = self.text_embedding_model.encode(summary)
                    similarity = self.text_embedding_model.similarity(self.gt_description_embeddings[skill_name], summary_embedding).numpy().squeeze().item()
                    envelope_similarities[skill_name][model_name][summary_type] = similarity
                    self.logger.info(f'{skill_name} -- {model_name} -- {summary_type} -- {similarity}')

        with open(envelope_similarities_file_path, 'w') as f:
            yaml.dump(envelope_similarities, f)
        return envelope_similarities

    def convert_episode_ltl_summaries_to_textual_summaries(self, episode_summaries_file_path: str):
        """Converts all episode summaries that are expressed as LTL formulas to textual summaries
        (for comparison with the ground-truth descriptions). The converted formulas are saved in the
        nested dictionary in the given file as a new entry 'formula_conversion' under
        [skill_name][model_name], which then has a dictionary of episode names and values
        just as the other entries, namely
        ```
        <skill_name>:
          <model_name>:
            formula_conversion:
                <episode_name>: <converted_formula>
        ```

        Keyword arguments:
        episode_summaries_file_path: str -- Path to a YAML file where episode summaries are stored

        """
        episode_summaries = {}
        if os.path.isfile(episode_summaries_file_path):
            self.logger.info(f'Loading summaries from {episode_summaries_file_path}')
            with open(episode_summaries_file_path, 'r') as yaml_file:
                episode_summaries = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{episode_summaries_file_path} is not a valid file')

        updated_summaries = deepcopy(episode_summaries)
        for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
            for model_name in episode_summaries[skill_name]:
                if 'formula_conversion' not in episode_summaries[skill_name][model_name]:
                    updated_summaries[skill_name][model_name]['formula_conversion'] = {}

                llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
                for summary_type, formula in episode_summaries[skill_name][model_name].items():
                    if 'ltl' not in summary_type:
                        continue

                    for episode_name, formula in episode_summaries[skill_name][model_name][summary_type].items():
                        if episode_name in updated_summaries[skill_name][model_name]['formula_conversion']:
                            self.logger.warn(f'Skipping {episode_name} as the LTL conversion has already been done')
                            continue

                        prompt = f"A robot is trying to perform the task '{skill_description}'." +\
                                f"We are given the following LTL formula that describes the execution: {formula}." +\
                                f"Translate the formula into a one-sentence summary. The summary should be your only output."

                        successful_call = False
                        max_attempts = 5
                        attempt_count = 0
                        self.logger.info(f'Processing LTL formula of model {model_name} for episode {episode_name} of skill {skill_name}')
                        while not successful_call and attempt_count < max_attempts:
                            try:
                                output = output_fn(client=llm_client,
                                                   prompt=prompt,
                                                   image=None,
                                                   model_name=model_specs)
                                output = output.replace('\n', ' ')
                                updated_summaries[skill_name][model_name]['formula_conversion'][episode_name] = output

                                with open(episode_summaries_file_path, 'w') as f:
                                    yaml.dump(updated_summaries, f)

                                successful_call = True
                            except:
                                time.sleep(0.5)
                                attempt_count += 1

    def convert_ltl_envelopes_to_textual_summaries(self, skill_envelopes_file_path: str):
        """Converts all envelopes that are expressed as LTL formulas to textual summaries (for comparison with
        the ground-truth descriptions). The converted formulas are saved in the nested dictionary in
        the given file as a new entry 'formula_conversion' under [skill_name][model_name], namely
        ```
        <skill_name>:
          <model_name>:
            formula_conversion: <converted_formula>
        ```

        Keyword arguments:
        skill_envelopes_file_path: str -- Path to a YAML file where skill execution envelopes are stored

        """
        envelopes = {}
        if os.path.isfile(skill_envelopes_file_path):
            self.logger.info(f'Loading existing envelopes from {skill_envelopes_file_path}')
            with open(skill_envelopes_file_path, 'r') as yaml_file:
                envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{skill_envelopes_file_path} is not a valid file')

        updated_envelopes = deepcopy(envelopes)
        for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
            for model_name in envelopes[skill_name]:
                if 'formula_conversion' in envelopes[skill_name][model_name]:
                    self.logger.info(f'Skipping {model_name} for skill {skill_name} as the conversion already exists')
                    continue

                llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
                for summary_type, formula in envelopes[skill_name][model_name].items():
                    if 'ltl' not in summary_type:
                        continue

                    prompt = f"A robot is trying to perform the task '{skill_description}'." +\
                             f"We are given the following LTL formula that describes the execution: {formula}." +\
                             f"Translate the formula into a one-sentence summary. The summary should be your only output."

                    successful_call = False
                    max_attempts = 5
                    attempt_count = 0
                    self.logger.info(f'Processing LTL formula of model {model_name} for skill {skill_name}')
                    while not successful_call and attempt_count < max_attempts:
                        try:
                            output = output_fn(client=llm_client,
                                               prompt=prompt,
                                               image=None,
                                               model_name=model_specs)
                            output = output.replace('\n', ' ')
                            updated_envelopes[skill_name][model_name]['formula_conversion'] = output
                            successful_call = True
                        except:
                            time.sleep(0.5)
                            attempt_count += 1

        with open(skill_envelopes_file_path, 'w') as f:
            yaml.dump(updated_envelopes, f)

    def generate_baseline_envelopes(self, baseline_envelopes_file_path: str):
        """Generates baseline semantic envelopes (just based on the skill descriptions,
        without any observations). The envelopes are saved in the given file as nested
        dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <summary>
        ```

        Keyword arguments:
        baseline_envelopes_file_path: str -- File where the baseline envelopes will be saved

        """
        skill_execution_envelopes = {}
        self.logger.info(f'Extracting baseline summaries; the summaries will be saved to {baseline_envelopes_file_path}')

        if os.path.isfile(baseline_envelopes_file_path):
            self.logger.info(f'Loading existing summaries from {baseline_envelopes_file_path}')
            with open(baseline_envelopes_file_path, 'r') as yaml_file:
                skill_execution_envelopes = yaml.safe_load(yaml_file)

        for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
            self.logger.info(f'Processing skill "{skill_name}" with description "{skill_description}"')
            if skill_name not in skill_execution_envelopes:
                skill_execution_envelopes[skill_name] = {}

            episode_ltl_prompt = f"A robot is performing the task '{skill_description}'. " +\
                                 "Extract a linear temporal logic formula that describes the execution. " +\
                                 f"The formula should only include known relations from the following list: {NOMINAL_VOCABULARY}. " +\
                                 "The formula should be your only output."

            episode_summary_prompt = f"A robot is performing the task '{skill_description}'. " +\
                                     "Extract a one-sentence summary of conditions that should hold during the execution. " +\
                                     f"The conditions should only refer to known relations from the following list: {NOMINAL_VOCABULARY}. " +\
                                     "The summary should be your only output."

            for model_name in MODELS:
                self.logger.info(f'Extracting summaries with model {model_name}')
                if model_name not in skill_execution_envelopes[skill_name]:
                    skill_execution_envelopes[skill_name][model_name] = {}

                llm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
                for summary_type in SUMMARY_TYPES:
                    if summary_type in skill_execution_envelopes[skill_name][model_name] \
                    and len(skill_execution_envelopes[skill_name][model_name][summary_type]) == 10:
                        self.logger.info(f'Skipping extraction mode {summary_type} for skill {skill_name} and model {model_name} as it already exists')
                        continue

                    if summary_type not in skill_execution_envelopes[skill_name][model_name]:
                        skill_execution_envelopes[skill_name][model_name][summary_type] = []
                        if summary_type == 'episode_ltl':
                            skill_execution_envelopes[skill_name][model_name]["formula_conversion"] = []

                    self.logger.info(f'Extracting summary for mode {summary_type}')
                    for trial in range(len(skill_execution_envelopes[skill_name][model_name][summary_type]), 10):
                        self.logger.info(f'Trial {trial+1}')

                        prompt = ""
                        if summary_type == 'episode_ltl':
                            prompt = episode_ltl_prompt
                        elif summary_type == 'episode_summary':
                            prompt = episode_summary_prompt

                        successful_call = False
                        max_attempts = 5
                        attempt_count = 0
                        output = ""
                        while not successful_call and attempt_count < max_attempts:
                            try:
                                output = output_fn(llm_client, prompt, model_specs)
                                successful_call = True
                            except:
                                time.sleep(0.5)
                                attempt_count += 1

                        if not successful_call:
                            self.logger.warn(f'Too many unsuccessful model calls; skipping trial')
                            continue

                        skill_execution_envelopes[skill_name][model_name][summary_type].append(output)
                        if summary_type == 'episode_ltl':
                            formula = skill_execution_envelopes[skill_name][model_name][summary_type][-1]
                            prompt = f"A robot is trying to perform the task '{skill_description}'." +\
                                     f"We are given the following LTL formula that describes the execution: {formula}." +\
                                     f"Translate the formula into a one-sentence summary. The summary should be your only output."

                            successful_call = False
                            max_attempts = 5
                            attempt_count = 0
                            output = ""
                            while not successful_call and attempt_count < max_attempts:
                                try:
                                    output = output_fn(client=llm_client,
                                                       prompt=prompt,
                                                       image=None,
                                                       model_name=model_specs)
                                    successful_call = True
                                except:
                                    time.sleep(0.5)
                                    attempt_count += 1

                            if not successful_call:
                                self.logger.info(f'Too many unsuccessful model calls; skipping trial')

                                # we remove the latest formula as we need formulas and conversions to be aligned
                                skill_execution_envelopes[skill_name][model_name][summary_type].pop()
                                continue

                            output = output.replace('\n', ' ')
                            skill_execution_envelopes[skill_name][model_name]["formula_conversion"].append(output)

                        with open(baseline_envelopes_file_path, 'w') as f:
                            yaml.dump(skill_execution_envelopes, f)
                        time.sleep(0.25)
        self.logger.info('Baseline envelope generation done')

    def generate_visual_baseline_envelopes(self, image_data_dir: str,
                                           baseline_envelopes_file_path: str):
        """Generates visual baseline semantic envelopes (based on the skill descriptions
        and observations of the first and last execution frames). The images are taken
        from the given directory, which is expected to have the following format:
        ```
        image_data_dir
        |   skill_1_name
        |   |__successful
        |      |  episode_1_name
        |      |  |  frame_1_idx.jpg
        |      |  |  ...
        |      |  |__frame_n_idx.jpg
        |      |  ...
        |      |__episode_m_name
        |         |  frame_1_idx.jpg
        |         |  ...
        |         |__frame_n_idx.jpg
        |   ...
        |___skill_q_name

        ```
        The envelopes are saved in the given file as nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <ep_name>:
              <summary_type>: <summary>
        ```

        Keyword arguments:
        baseline_envelopes_file_path: str -- File where the baseline envelopes will be saved

        """
        self.logger.info(f'Extracting baseline vision summaries; the summaries will be saved to {baseline_envelopes_file_path}')

        skill_envelopes = {}
        if os.path.isfile(baseline_envelopes_file_path):
            self.logger.info(f'Loading existing envelopes from {baseline_envelopes_file_path}')
            with open(baseline_envelopes_file_path, 'r') as yaml_file:
                skill_envelopes = yaml.safe_load(yaml_file)

        for skill_name, skill_description in SKILL_NAMES_AND_DESCRIPTIONS:
            self.logger.info(f'Processing skill "{skill_name}" with description "{skill_description}"')
            if skill_name not in skill_envelopes:
                skill_envelopes[skill_name] = {}

            episode_ltl_prompt = f"A robot is performing the task '{skill_description}'. " +\
                                 "We are given two images of the execution: the left image is the initial observation " +\
                                 "and the right image is the final observation. " +\
                                 "Extract a linear temporal logic formula that describes the execution. " +\
                                 "Provide the formula in term of relations that involve the robot." +\
                                 f"The formula should only include known relations from the following list: {NOMINAL_VOCABULARY}. " +\
                                 "**The formula should be your only output**."

            episode_summary_prompt = f"A robot is performing the task '{skill_description}'. " +\
                                     "We are given two images of the execution: the left image is the initial observation " +\
                                     "and the right image is the final observation. " +\
                                     "Extract a one-sentence summary of conditions that should hold during the execution. " +\
                                     "Provide the summary in term of relations that involve the robot." +\
                                     f"The conditions should only refer to known relations from the following list: {NOMINAL_VOCABULARY}. " +\
                                     "**The summary should be your only output**."

            for model_name in VLM_NAMES:
                self.logger.info(f'Extracting summaries with model {model_name}')
                if model_name not in skill_envelopes[skill_name]:
                    skill_envelopes[skill_name][model_name] = {}

                vlm_client, output_fn, model_specs = LMInterface.get_model_params(model_name)
                for ep_name, image_ids in COFFAIL_NOMINAL_DATA_SEGMENTATIONS[skill_name].items():
                    if ep_name not in skill_envelopes[skill_name][model_name]:
                        skill_envelopes[skill_name][model_name][ep_name] = {}

                    self.logger.info(f'Processing episode {ep_name}')
                    image_dir_path = os.path.join(image_data_dir, skill_name, 'successful', ep_name) # f'/Users/alex/kerol-images/{skill_name}/successful/{ep_name}'
                    first_image_path = os.path.join(image_dir_path, f'{image_ids[0]}.jpg')
                    last_image_path = os.path.join(image_dir_path, f'{image_ids[1]}.jpg')

                    first_image = Image.open(first_image_path).convert("RGB")
                    last_image = Image.open(last_image_path).convert("RGB")
                    black_stripe = np.zeros((first_image.size[1], 3, 3), dtype=int)
                    combined_image = np.hstack((first_image, black_stripe, last_image))
                    encoded_image = base64.b64encode(cv2.imencode('.jpg', combined_image)[1].tobytes()).decode()

                    for summary_type in SUMMARY_TYPES:
                        if summary_type in skill_envelopes[skill_name][model_name][ep_name]:
                            self.logger.warn(f'Skipping extraction mode {summary_type} for skill {skill_name}, model {model_name}, and episode {ep_name} as it already exists')
                            continue
            
                        if summary_type not in skill_envelopes[skill_name][model_name][ep_name]:
                            skill_envelopes[skill_name][model_name][ep_name][summary_type] = ''
                            if summary_type == 'episode_ltl':
                                skill_envelopes[skill_name][model_name][ep_name]['formula_conversion'] = ''

                        self.logger.info(f'Extracting envelope for mode {summary_type}')

                        prompt = ""
                        if summary_type == 'episode_ltl':
                            prompt = episode_ltl_prompt
                        elif summary_type == 'episode_summary':
                            prompt = episode_summary_prompt

                        successful_call = False
                        max_attempts = 5
                        attempt_count = 0
                        output = ""
                        while not successful_call and attempt_count < max_attempts:
                            try:
                                output = output_fn(client=vlm_client,
                                                   prompt=prompt,
                                                   image=encoded_image,
                                                   model_name=model_specs)
                                output = output.strip().rstrip()
                                successful_call = True
                            except:
                                time.sleep(0.5)
                                attempt_count += 1

                        if not successful_call:
                            self.logger.info(f'Too many unsuccessful model calls; skipping trial')
                            continue

                        skill_envelopes[skill_name][model_name][ep_name][summary_type] = output
                        if summary_type == 'episode_ltl':
                            formula = skill_envelopes[skill_name][model_name][ep_name][summary_type]
                            prompt = f"A robot is trying to perform the task '{skill_description}'." +\
                                     f"We are given the following LTL formula that describes the execution: {formula}." +\
                                     f"Translate the formula into a one-sentence summary. The summary should be your only output."

                            successful_call = False
                            max_attempts = 5
                            attempt_count = 0
                            output = ""
                            while not successful_call and attempt_count < max_attempts:
                                try:
                                    output = output_fn(vlm_client, prompt, None, model_specs)
                                    successful_call = True
                                except:
                                    time.sleep(0.5)
                                    attempt_count += 1

                            if not successful_call:
                                self.logger.warn(f'Too many unsuccessful model calls; skipping trial')

                                # we remove the latest formula as we need formulas and conversions to be aligned
                                skill_envelopes[skill_name][model_name][ep_name][summary_type].pop()
                                continue

                            output = output.replace('\n', ' ')
                            skill_envelopes[skill_name][model_name][ep_name]['formula_conversion'] = output

                        with open(baseline_envelopes_file_path, 'w') as f:
                            yaml.dump(skill_envelopes, f)
                        time.sleep(0.25)
        self.logger.info('Done processing')

    def get_textual_baseline_gt_similarities(self, baseline_envelopes_file_path: str,
                                             baseline_similarities_file_path: str):
        """Calculates the ground-truth similarities of the baseline envelopes
        from the given file. The similarities are stored in the resulting file 
        as nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>:
                similarities: <list of raw similarities with each baseline summary>
                mean: <mean similarity>
                std: <similarity standard deviation>
        ```

        Keyword arguments:
        baseline_envelopes_file_path: str -- File where baseline envelopes are saved
        baseline_similarities_file_path: str -- File where baseline similarities will be saved

        """
        # we get the baseline summaries
        baseline_skill_envelopes = {}
        if os.path.isfile(baseline_envelopes_file_path):
            with open(baseline_envelopes_file_path, 'r') as yaml_file:
                baseline_skill_envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{baseline_envelopes_file_path} is not a valid file')

        # we calculate the similarities between the baseline summaries and the ground-truth descriptions
        baseline_similarities = {}
        self.logger.info('Calculating similarities')
        for skill_name in baseline_skill_envelopes:
            baseline_similarities[skill_name] = {}
            for model_name in baseline_skill_envelopes[skill_name]:
                baseline_similarities[skill_name][model_name] = {}
                for summary_type in baseline_skill_envelopes[skill_name][model_name]:
                    summary_embeddings = self.text_embedding_model.encode(baseline_skill_envelopes[skill_name][model_name][summary_type])
                    sim = self.text_embedding_model.similarity(summary_embeddings, self.gt_description_embeddings[skill_name]).numpy().squeeze()

                    baseline_similarities[skill_name][model_name][summary_type] = {}
                    baseline_similarities[skill_name][model_name][summary_type]['similarities'] = sim.tolist()
                    baseline_similarities[skill_name][model_name][summary_type]['mean'] = np.mean(sim).item()
                    baseline_similarities[skill_name][model_name][summary_type]['std'] = np.std(sim).item()
                    self.logger.info(f'{skill_name} -- {model_name} -- {summary_type} -- ' +\
                                     f'{baseline_similarities[skill_name][model_name][summary_type]['mean']} -- ' +\
                                     f'{baseline_similarities[skill_name][model_name][summary_type]['std']}')

        # we save the calculated similarities for archival purposes
        self.logger.info(f'Saving baseline similarities to {baseline_similarities_file_path}')
        with open(baseline_similarities_file_path, 'w') as f:
            yaml.dump(baseline_similarities, f)

    def get_visual_baseline_gt_similarities(self, baseline_envelopes_file_path: str,
                                            baseline_similarities_file_path: str):
        """Calculates the ground-truth similarities of the visual baseline envelopes
        from the given file. The similarities are stored in the resulting file 
        as nested dictionaries with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>:
                similarities: <list of raw similarities with the baseline summaries of all episodes>
                mean: <mean similarity over all episodes>
                std: <similarity standard deviation>
        ```

        Keyword arguments:
        baseline_envelopes_file_path: str -- File where baseline envelopes are saved
        baseline_similarities_file_path: str -- File where baseline similarities will be saved

        """
        baseline_skill_envelopes = {}
        if os.path.isfile(baseline_envelopes_file_path):
            with open(baseline_envelopes_file_path, 'r') as yaml_file:
                baseline_skill_envelopes = yaml.safe_load(yaml_file)
        else:
            raise ValueError(f'{baseline_envelopes_file_path} is not a valid file')

        baseline_vision_similarities = {}
        summary_modes = ['episode_summary', 'formula_conversion']
        self.logger.info('Calculating similarities')
        for skill_name in baseline_skill_envelopes:
            baseline_vision_similarities[skill_name] = {}
            for model_name in baseline_skill_envelopes[skill_name]:
                baseline_vision_similarities[skill_name][model_name] = {}
                for summary_mode in summary_modes:
                    episode_summary_list = []
                    for ep_name in baseline_skill_envelopes[skill_name][model_name]:
                        episode_summary_list.append(baseline_skill_envelopes[skill_name][model_name][ep_name][summary_mode])

                    summary_embeddings = self.text_embedding_model.encode(episode_summary_list)
                    sim = self.text_embedding_model.similarity(summary_embeddings, self.gt_description_embeddings[skill_name]).numpy().squeeze()
                    baseline_vision_similarities[skill_name][model_name][summary_mode] = {}
                    baseline_vision_similarities[skill_name][model_name][summary_mode]['similarities'] = sim.tolist()
                    baseline_vision_similarities[skill_name][model_name][summary_mode]['mean'] = np.mean(sim).item()
                    baseline_vision_similarities[skill_name][model_name][summary_mode]['std'] = np.std(sim).item()
                    self.logger.info(f'{skill_name} -- {model_name} -- {summary_mode} -- ' +\
                                     f'{baseline_vision_similarities[skill_name][model_name][summary_mode]['mean']} -- ' +\
                                     f'{baseline_vision_similarities[skill_name][model_name][summary_mode]['std']}')

        # we save the calculated similarities for archival purposes
        self.logger.info(f'Saving baseline similarities to {baseline_similarities_file_path}')
        with open(baseline_similarities_file_path, 'w') as f:
            yaml.dump(baseline_vision_similarities, f)

    def test_baseline_similarity_hypothesis(self, episode_gt_similarities,
                                            baseline_gt_similarities):
        """Runs Welch's t-test between the given episode and baseline similarities.
        Returns a dictionary of p-values with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <p_value>
        ```

        Keyword arguments:
        episode_gt_similarities -- Dictionary of episode similarities as produced by
                                   self.get_gt_similarities_for_episode_summaries
        baseline_gt_similarities -- Dictionary of baseline similarities as produced by
                                    self.get_textual_baseline_gt_similarities

        """
        p_values = {}
        for skill_name in episode_gt_similarities:
            p_values[skill_name] = {}
            for model_name in episode_gt_similarities[skill_name]:
                # we skip any models for which we have generated summaries,
                # but for which we don't have baseline summaries
                # (e.g. we might have LLM summaries, but we don't have
                # visual baselines for such models)
                if model_name not in baseline_gt_similarities[skill_name]:
                    continue

                p_values[skill_name][model_name] = {}
                for summary_type in episode_gt_similarities[skill_name][model_name]:
                    if summary_type not in episode_gt_similarities[skill_name][model_name] \
                       or summary_type not in baseline_gt_similarities[skill_name][model_name]:
                        continue

                    current_baseline_sim = baseline_gt_similarities[skill_name][model_name][summary_type]['similarities']
                    current_target_sim = episode_gt_similarities[skill_name][model_name][summary_type]['similarities']
                    test_result = stats.ttest_ind(current_baseline_sim, current_target_sim, equal_var=False)
                    p_values[skill_name][model_name][summary_type] = test_result.pvalue
        return p_values

    def test_vocabulary_similarity_hypothesis(self, gt_similarities_vocab1,
                                              gt_similarities_vocab2):
        """Runs Welch's t-test between the given episode similarities
        obtained with two different vocabularies. Returns a dictionary of
        p-values with the following format:
        ```
        <skill_name>:
          <model_name>:
            <summary_type>: <p_value>
        ```

        Keyword arguments:
        gt_similarities_vocab1 -- Dictionary of episode similarities as produced by
                                   self.get_gt_similarities_for_episode_summaries
        gt_similarities_vocab2 -- Dictionary of episode similarities as produced by
                                   self.get_gt_similarities_for_episode_summaries

        """
        p_values = {}
        for skill_name in gt_similarities_vocab1:
            p_values[skill_name] = {}
            for model_name in gt_similarities_vocab1[skill_name]:
                p_values[skill_name][model_name] = {}
                for summary_type in gt_similarities_vocab1[skill_name][model_name]:
                    if summary_type not in gt_similarities_vocab1[skill_name][model_name] \
                       or summary_type not in gt_similarities_vocab2[skill_name][model_name]:
                        continue

                    current_target_sim1 = gt_similarities_vocab1[skill_name][model_name][summary_type]['similarities']
                    current_target_sim2 = gt_similarities_vocab2[skill_name][model_name][summary_type]['similarities']
                    test_result = stats.ttest_ind(current_target_sim1, current_target_sim2, equal_var=False)
                    p_values[skill_name][model_name][summary_type] = test_result.pvalue
        return p_values

    def print_gt_similarities(self, gt_similarities):
        """Utility for pretty printing of the similarities generated by
        'self.get_gt_similarities_for_episode_summaries'.

        Keyword arguments:
        gt_similarities -- A dictionary of ground-truth similarities

        """
        for skill_name in gt_similarities:
            self.logger.info(f'Skill: {skill_name}')
            for model_name in gt_similarities[skill_name]:
                self.logger.info(f'Model: {model_name}')
                for mode, similarity in gt_similarities[skill_name][model_name].items():
                    self.logger.info(f'{mode}: {similarity}')
                    print()
                print()
            print()

    def print_test_results(self, p_values, confidence=0.05):
        """Utility for pretty printing of the p-values generated by
        'self.test_baseline_similarity_hypothesis' or 'self.test_vocabulary_similarity_hypothesis'.

        Keyword arguments:
        p_values -- A dictionary of p-values

        """
        for skill_name in p_values:
            self.logger.info(f'Skill: {skill_name}')
            for model_name in p_values[skill_name]:
                self.logger.info(f'Model: {model_name}')
                for summary_type, p_value in p_values[skill_name][model_name].items():
                    self.logger.info(f'{summary_type}: {p_value}, {p_value<confidence}')
                    print()
                print()
            print()