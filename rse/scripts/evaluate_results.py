import os
import yaml
import argparse

from rse.skills.envelope_eval_interface import EnvelopeEvaluator

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 evaluate_results.py -e /path/to/episode-summaries-file -env /path/to/envelopes-file -sim /path/to/envelope-similarities-file')
    parser.add_argument('-e', '--episode-summaries-file', type=str, required=True,
                        help='File where episode summaries are saved')
    parser.add_argument('-bsim', '--baseline-similarities-file', type=str, required=True,
                        help='File where baseline similarities are saved')
    parser.add_argument('-vsim', '--visual-baseline-similarities-file', type=str, required=True,
                        help='File where visual baseline similarities are saved')
    parser.add_argument('-env', '--envelopes-file', type=str, required=True,
                        help='File where skill envelopes are saved')
    parser.add_argument('-sim', '--envelope-similarities-file', type=str, required=True,
                        help='File where skill envelopes are saved')
    args = parser.parse_args()

    evaluator = EnvelopeEvaluator()

    ###########################################################
    # Comparison of the episode summaries with the ground truth
    ###########################################################

    # we convert the LTL summaries to textual summaries for comparison with the ground-truth descriptions
    print('Converting LTL summaries to textual summaries')
    evaluator.convert_episode_ltl_summaries_to_textual_summaries(args.episode_summaries_file)

    # we obtain the ground-truth similarities over all episode summaries
    print('Calculating ground-truth similarities for the episode summaries')
    episode_gt_similarities = evaluator.get_gt_similarities_for_episode_summaries(args.episode_summaries_file)
    evaluator.print_gt_similarities(episode_gt_similarities)

    ####################
    # Hypothesis testing
    ####################
    print('Performing hypothesis testing with the textual baseline envelopes')
    baseline_gt_similarities = {}
    if os.path.isfile(args.baseline_similarities_file):
        with open(args.baseline_similarities_file, 'r') as yaml_file:
            baseline_gt_similarities = yaml.safe_load(yaml_file)
    else:
        raise ValueError(f'{args.baseline_similarities_file} is not a valid file')
    baseline_p_values = evaluator.test_baseline_similarity_hypothesis(episode_gt_similarities=episode_gt_similarities,
                                                                      baseline_gt_similarities=baseline_gt_similarities)
    evaluator.print_test_results(p_values=baseline_p_values, confidence=0.05)

    print('Performing hypothesis testing with the visual baseline envelopes')
    baseline_gt_similarities = {}
    if os.path.isfile(args.visual_baseline_similarities_file):
        with open(args.visual_baseline_similarities_file, 'r') as yaml_file:
            baseline_gt_similarities = yaml.safe_load(yaml_file)
    else:
        raise ValueError(f'{args.visual_baseline_similarities_file} is not a valid file')
    visual_baseline_p_values = evaluator.test_baseline_similarity_hypothesis(episode_gt_similarities=episode_gt_similarities,
                                                                             baseline_gt_similarities=baseline_gt_similarities)
    evaluator.print_test_results(p_values=visual_baseline_p_values, confidence=0.05)

    ###################################################
    # Comparison of the envelopes with the ground truth
    ###################################################

    # we convert the LTL envelopes to textual summaries for comparison with the ground-truth descriptions
    print('Converting LTL envelopes to textual summaries')
    evaluator.convert_ltl_envelopes_to_textual_summaries(args.envelopes_file)

    # we calculate the ground-truth similarities for the envelopes
    print('Calculating ground-truth similarities for the envelopes')
    envelope_gt_similarities = evaluator.get_gt_similarities_for_envelopes(skill_envelopes_file_path=args.envelopes_file,
                                                                           envelope_similarities_file_path=args.envelope_similarities_file)
