# robot-semantic-envelope-generation

This repository includes accompanying code for our paper `A. Mitrevski. K. Ramirez-Amaro, and E. Dean, "From Robot Execution Traces to Monitoring Graphs: Combining VLMs and LLMs for Interpretable Skill Monitoring".`

You can visit our [website](https://alex-mitrevski.com/robot-semantic-envelopes/) for more detailed information on our work.

Under [paper-data](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/tree/main/paper-data), you can find the data files based on which the paper results were produced. The provided Python package includes the implementation of our method.

The rest of this README file describes how the results of our paper can be reproduced from scratch.

## Prerequisites

To reproduce the results of our paper, please download the [COFFAIL dataset](https://zenodo.org/records/18212316) and restore the data into a MongoDB database.

Furthermore, in our work, we used:
* [SpaceOm](https://huggingface.co/remyxai/SpaceOm) for episode step annotation (through the `transformers` library).
* Claude (`claude-sonnet-4-6`) and various Ollama models (specifically `deepseek-v4-flash:cloud` and `gemma4:31b-cloud`) for summary, envelope, and graph generation. To use these models as well, [Ollama](https://ollama.com/download) and the [Claude API](https://platform.claude.com/docs/en/get-started) should be set up **with associated subscriptions**. If you want to use other models, you can specify them [here](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/blob/main/rse/lm_utils/__init__.py) (but you may need to implement [a dedicated model interface](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/blob/main/rse/lm_utils/lm_interface.py), as we currently only provide interfaces for Claude and Ollama models).

## Package setup

To set up this package:
1. Install the dependencies:
```
pip3 install -r requirements.txt --user
```
2. Install this package:
```
pip3 install -e . --user
```

## Envelope and execution graph generation

Our method performs:
1. Annotating individual steps from nominal episodes
2. Extracting summaries of individual episodes based on the descriptions
3. Generating semantic envelopes based on the episode summaries
4. Generating monitoring graphs

The main component where all of these are implemented is [`skill_interface`](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/blob/main/rse/skills/skill_interface.py). We provide utility scripts to perform each of the steps (by interacting with the skill interface) under [scripts](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/tree/main/rse/scripts).

### 1. Episode description extraction

The annotations of individual episode steps can be extracted for all skills as follows:
```
python3 extract_execution_descriptions.py \
-d /path/to/descriptions-data-dir \
-db name-of-mongodb-database (default jessie) \
-o observation-key-name (default head_camera) \
-v vocabulary-type (nominal or small, default nominal)
```
The annotations will be saved in YAML files under `{data_dir}/{skill_name}-descriptions-{vocabulary-type}.yaml`.

### 2. Episode summary generation

Once the episode descriptions are extracted, we can generate the individual episode summaries:
```
python3 extract_episode_summaries.py \
-d /path/to/descriptions-data-dir \
-r /path/to/episode-summaries.yaml \
-v vocabulary-type (nominal or small, default nominal)
```

### 3. Semantic envelope generation

Given the episode summaries, the semantic envelopes can be generated:
```
python3 extract_skill_envelopes.py \
-e /path/to/episode-summaries.yaml \
-r /path/to/extracted-envelopes.yaml \
-v vocabulary-type (nominal or small, default nominal)
```

### 4. Execution graph generation

Finally, we can generate execution graphs from the envelopes:
```
python3 extract_execution_graphs.py \
-e /path/to/extracted-envelopes.yaml \
-r /path/to/execution-graphs.yaml
```
Note that this script will take care of lifting the graphs for all skills that are specified as generalisable [here](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/blob/main/rse/skills/__init__.py).

## Evaluation

We also provide the component [`envelope_eval_interface`](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/blob/main/rse/skills/envelope_eval_interface.py), which includes utilities based on which our evaluation results are produced. Utility scripts for computing all results are also provided under [scripts](https://github.com/alex-mitrevski/robot-semantic-envelope-generation/tree/main/rse/scripts).

### 1. Baseline generation

The baseline summaries (both textual and visual) can be generated as follows:
```
python3 generate_and_eval_baseline.py \
-b /path/to/baseline-envelopes.yaml \
-bsim /path/to/baseline-envelope-similarities.yaml \
-id /path/to/skill-image-dir \
-v /path/to/visual-baseline-envelopes.yaml \
-vsim /path/to/visual-baseline-envelope-similarities.yaml \
```

### 2. Result evaluation

Once the baseline summaries are generated, the results can be evaluated as follows:
```
python3 evaluate_results.py \
-e /path/to/episode-summaries.yaml \
-bsim /path/to/baseline-similarities.yaml \
-vsim /path/to/baseline-vision-similarities.yaml \
-env /path/to/extracted-envelopes.yaml \
-sim /path/to/envelope-similarities.yaml
```

## Declaration of generative AI and AI-assisted technologies used in the development

The code in this repository was written by me ([@alex-mitrevski](https://github.com/alex-mitrevski/)) without the assistance of generative AI tools.

## Citing

If you find this work useful, please cite it as follows:
```
@article{mitrevski_ramirez-amaro_dean2026,
    author = {Mitrevski, Alex and Ramirez-Amaro, Karinne and Dean, Emmanuel},
    title = {From Robot Execution Traces to Monitoring Graphs: Combining VLMs and LLMs for Interpretable Skill Monitoring},
    journal = {CoRR},
    year = {2026},
    url = {https://arxiv.org/abs/2611.39018}
}
```
