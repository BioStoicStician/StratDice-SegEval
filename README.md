# StratDice-SegEval — Area-Stratified Medical Image Segmentation Dice Evaluator

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)

**StratDice-SegEval** is a lightweight, framework-agnostic Python CLI and library for auditing medical image segmentation predictions (e.g., UNet++, BCDUNet, nnU-Net) beyond a single aggregate Dice score. It stratifies every slice by ground-truth foreground pixel area (**Large** ≥ 5000 px, **Medium** 1001–4999 px, **Small** 500–1000 px, **Very Small** 1–499 px, **Null** 0 px) and categorizes sub-optimal cases into diagnostic Dice bands (`0.90–0.95`, `0.80–0.90`, `< 0.80`, and `Failed < 0.60`), exporting both stratified and per-image CSV audit tables.

> **Free to Use:** Released under the [MIT License](LICENSE) — free to use, modify, and distribute.

---

## Installation

```bash
pip install -e .
```

## Usage

```bash
stratdice \
  --gt-dir /path/to/gt_masks \
  --pred-dir /path/to/pred_masks \
  --output-dir /path/to/reports \
  --model-name unet_plus_plus \
  --fold fold5
```

## License

MIT License — free to use, modify, and redistribute. See [LICENSE](LICENSE).
