import itertools
import os
import numpy as np
import pandas as pd
from PIL import Image


class Stratified_Dice_Evaluator_Class:
    """Evaluates binary segmentation masks stratified by ground-truth lesion/organ pixel area and Dice bands."""

    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def __init__(
        self,
        gt_dir,
        pred_dir,
        model_name="model",
        fold_label="",
        threshold=128,
        large_min=5000,
        medium_min=1001,
        small_min=500,
        failed_cutoff=0.60,
    ):
        self.gt_dir = os.path.abspath(os.path.expanduser(gt_dir))
        self.pred_dir = os.path.abspath(os.path.expanduser(pred_dir))
        self.model_name = model_name
        self.fold_label = fold_label
        self.threshold = int(threshold)
        self.large_min = int(large_min)
        self.medium_min = int(medium_min)
        self.small_min = int(small_min)
        self.failed_cutoff = float(failed_cutoff)

    def classify_area_tier(self, pixel_count):
        if pixel_count >= self.large_min:
            return "large"
        if pixel_count >= self.medium_min:
            return "medium"
        if pixel_count >= self.small_min:
            return "small"
        if pixel_count >= 1:
            return "very small"
        return "null"

    @staticmethod
    def compute_dice(gt_binary, pred_binary):
        intersection = float(np.sum(gt_binary * pred_binary))
        denom = float(np.sum(gt_binary) + np.sum(pred_binary))
        if denom == 0.0:
            return 1.0
        return (2.0 * intersection) / denom

    def _load_binary_mask(self, path):
        arr = np.array(Image.open(path).convert("L"))
        return (arr >= self.threshold).astype(np.float32)

    def evaluate(self, output_dir="."):
        if not os.path.isdir(self.gt_dir):
            raise FileNotFoundError(f"Ground-truth directory not found: {self.gt_dir}")
        if not os.path.isdir(self.pred_dir):
            raise FileNotFoundError(f"Prediction directory not found: {self.pred_dir}")

        mask_files = sorted(
            f for f in os.listdir(self.gt_dir)
            if not f.startswith(".")
            and f.lower().endswith(self.IMAGE_EXTENSIONS)
        )

        buckets = {k: ([], []) for k in ("large", "medium", "small", "very small", "null")}
        band_95_90 = ([], [], [])
        band_90_80 = ([], [], [])
        band_lt_80 = ([], [], [])
        failed_cases = ([], [], [])
        per_image_rows = []

        for fname in mask_files:
            gt_path = os.path.join(self.gt_dir, fname)
            pred_path = os.path.join(self.pred_dir, fname)
            if not os.path.isfile(pred_path):
                print(f"  [WARN] Missing prediction mask for '{fname}', skipping.")
                continue

            gt_mask = self._load_binary_mask(gt_path)
            pred_mask = self._load_binary_mask(pred_path)
            dice_score = self.compute_dice(gt_mask, pred_mask)
            gt_pixels = int(np.count_nonzero(gt_mask))
            tier = self.classify_area_tier(gt_pixels)

            buckets[tier][0].append(fname)
            buckets[tier][1].append(dice_score)

            if 0.90 <= dice_score < 0.95:
                band_95_90[0].append(fname)
                band_95_90[1].append(dice_score)
                band_95_90[2].append(tier)
            elif 0.80 <= dice_score < 0.90:
                band_90_80[0].append(fname)
                band_90_80[1].append(dice_score)
                band_90_80[2].append(tier)
            elif dice_score < 0.80:
                band_lt_80[0].append(fname)
                band_lt_80[1].append(dice_score)
                band_lt_80[2].append(tier)

            if dice_score < self.failed_cutoff:
                failed_cases[0].append(fname)
                failed_cases[1].append(dice_score)
                failed_cases[2].append(tier)

            per_image_rows.append({
                "File": fname,
                "GT_Pixels": gt_pixels,
                "Area_Tier": tier,
                "Dice": round(dice_score, 6),
                "Failed": dice_score < self.failed_cutoff,
            })

        wide_cols = [
            "Large_Name", "Large_Dice",
            "Medium_Name", "Medium_Dice",
            "Small_Name", "Small_Dice",
            "Very_Small_Name", "Very_Small_Dice",
            "Null_Name", "Null_Dice",
            "95_to_90_Name", "95_to_90_Dice", "95_to_90_Tier",
            "90_to_80_Name", "90_to_80_Dice", "90_to_80_Tier",
            "80_less_Name", "80_less_Dice", "80_less_Tier",
            "Failed_Name", "Failed_Dice", "Failed_Tier",
        ]
        wide_vals = [
            buckets["large"][0], buckets["large"][1],
            buckets["medium"][0], buckets["medium"][1],
            buckets["small"][0], buckets["small"][1],
            buckets["very small"][0], buckets["very small"][1],
            buckets["null"][0], buckets["null"][1],
            band_95_90[0], band_95_90[1], band_95_90[2],
            band_90_80[0], band_90_80[1], band_90_80[2],
            band_lt_80[0], band_lt_80[1], band_lt_80[2],
            failed_cases[0], failed_cases[1], failed_cases[2],
        ]

        wide_df = pd.DataFrame(itertools.zip_longest(*wide_vals), columns=wide_cols)
        tidy_df = pd.DataFrame(per_image_rows)

        out_root = os.path.abspath(os.path.expanduser(output_dir))
        os.makedirs(out_root, exist_ok=True)
        suffix = f"_{self.fold_label}" if self.fold_label else ""
        wide_csv = os.path.join(out_root, f"{self.model_name}{suffix}_stratified_dice.csv")
        tidy_csv = os.path.join(out_root, f"{self.model_name}{suffix}_per_image_dice.csv")
        wide_df.to_csv(wide_csv, index=False)
        tidy_df.to_csv(tidy_csv, index=False)

        print(f"\n[StratDice-SegEval] Evaluated {len(tidy_df)} mask pair(s) for '{self.model_name}{suffix}'")
        if not tidy_df.empty:
            print(f"  Overall Mean Dice : {tidy_df['Dice'].mean():.4f} (+/- {tidy_df['Dice'].std(ddof=0):.4f})")
            print(f"  Failed (< {self.failed_cutoff:.2f})   : {int(tidy_df['Failed'].sum())}/{len(tidy_df)}")
            for tier in ("large", "medium", "small", "very small", "null"):
                sub = tidy_df[tidy_df["Area_Tier"] == tier]
                if not sub.empty:
                    print(f"    {tier:<11} (n={len(sub):<4}): mean Dice = {sub['Dice'].mean():.4f}")
        print(f"  Saved stratified CSV -> {wide_csv}")
        print(f"  Saved per-image CSV  -> {tidy_csv}")
        return {"wide_df": wide_df, "tidy_df": tidy_df, "wide_csv": wide_csv, "tidy_csv": tidy_csv}
