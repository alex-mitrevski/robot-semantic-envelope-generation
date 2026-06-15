import argparse

from rse.skills.envelope_eval_interface import EnvelopeEvaluator

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='USAGE: python3 generate_and_eval_baseline.py -e /path/to/episode-summaries-file -env /path/to/envelopes-file -sim /path/to/envelope-similarities-file')
    parser.add_argument('-b', '--baseline-envelopes-file', type=str, required=True,
                        help='File where baseline skill envelopes will be saved')
    parser.add_argument('-bsim', '--baseline-similarities-file', type=str, required=True,
                        help='File where baseline similarities will be saved')
    parser.add_argument('-id', '--image-dir', type=str, required=True,
                        help='Directory where skill execution images are stored')
    parser.add_argument('-v', '--visual-baseline-envelopes-file', type=str, required=True,
                        help='File where visual baseline envelopes will be saved')
    parser.add_argument('-vsim', '--visual-baseline-similarities-file', type=str, required=True,
                        help='File where visual baseline similarities will be saved')
    args = parser.parse_args()

    evaluator = EnvelopeEvaluator()

    ############################################
    # textual baseline generation and evaluation
    ############################################
    print('Generating baseline envelopes')
    evaluator.generate_baseline_envelopes(args.baseline_envelopes_file)

    print('Calculating ground-truth similarities of the baseline envelopes')
    evaluator.get_textual_baseline_gt_similarities(baseline_envelopes_file_path=args.baseline_envelopes_file,
                                                   baseline_similarities_file_path=args.baseline_similarities_file)

    ###########################################
    # visual baseline generation and evaluation
    ###########################################
    print('Generating visual baseline envelopes')
    evaluator.generate_visual_baseline_envelopes(image_data_dir=args.image_dir,
                                                 baseline_envelopes_file_path=args.visual_baseline_envelopes_file)

    print('Calculating ground-truth similarities of the visual baseline envelopes')
    evaluator.get_visual_baseline_gt_similarities(baseline_envelopes_file_path=args.visual_baseline_envelopes_file,
                                                  baseline_similarities_file_path=args.visual_baseline_similarities_file)

    print('Done')