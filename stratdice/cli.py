import argparse
import sys
from stratdice import __version__
from stratdice.evaluator_class import Stratified_Dice_Evaluator_Class


def build_parser():
    parser = argparse.ArgumentParser(
        prog="stratdice",
        description="StratDice-SegEval: Area-stratified medical segmentation Dice & failure auditor.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--gt-dir", required=True, help="Directory of ground-truth binary masks.")
    parser.add_argument("--pred-dir", required=True, help="Directory of predicted binary masks.")
    parser.add_argument("--output-dir", default=".", help="Output directory for CSV reports (default: current dir).")
    parser.add_argument("--model-name", default="model", help="Model name prefix for output CSVs (default: 'model').")
    parser.add_argument("--fold", default="", help="Optional fold identifier (e.g. 'fold5').")
    parser.add_argument("--threshold", type=int, default=128, help="Binarization threshold 0–255 (default: 128).")
    parser.add_argument("--failed-cutoff", type=float, default=0.60, help="Dice cutoff flagging failed cases (default: 0.60).")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    evaluator = Stratified_Dice_Evaluator_Class(
        gt_dir=args.gt_dir,
        pred_dir=args.pred_dir,
        model_name=args.model_name,
        fold_label=args.fold,
        threshold=args.threshold,
        failed_cutoff=args.failed_cutoff,
    )
    evaluator.evaluate(output_dir=args.output_dir)
    sys.exit(0)


if __name__ == "__main__":
    main()
