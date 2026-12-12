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

## Citations & Associated Publications

This area-stratified Dice evaluation workflow was used across the following peer-reviewed studies, conference proceedings, and preprints. If you use this tool in your work, please cite the relevant study:

1. **Hossain, M. S. A.**, Chowdhury, M. E. H., Bhuyian, E. H., Rahman, T., Mahbub, Z. B., Khandakar, A., Tahir, A., Hossain, M. S., & Khan, M. S. (2022). Deep learning based liver segmentation using T1 weighted abdominal MRI. *Proceedings of the Joint Annual Meeting ISMRM-ESMRMB & ISMRT 31st Annual Meeting*, Abstract #3201. https://doi.org/10.58530/2022/3201 ([ISMRM Archive](https://archive.ismrm.org/2022/3201.html))
2. **Hossain, M. S. A.**, Gul, S., Chowdhury, M. E. H., Khan, M. S., Sumon, M. S. I., Bhuiyan, E. H., Khandakar, A., Hossain, M., Sadique, A., Al-Hashimi, I., Ayari, M. A., Mahmud, S., & Alqahtani, A. (2023). Deep Learning Framework for Liver Segmentation from T1-Weighted MRI Images. *Sensors*, 23(21), 8890. https://doi.org/10.3390/s23218890 ([PMC10650219](https://pmc.ncbi.nlm.nih.gov/articles/PMC10650219/))
3. Khan, M. M., Chowdhury, M. E. H., Arefin, A. S. M. S., Podder, K. K., **Hossain, M. S. A.**, Alqahtani, A., Murugappan, M., Khandakar, A., Mushtak, A., & Nahiduzzaman, M. (2023). A Deep Learning-Based Automatic Segmentation and 3D Visualization Technique for Intracranial Hemorrhage Detection Using Computed Tomography Images. *Diagnostics*, 13(15), 2537. https://doi.org/10.3390/diagnostics13152537 ([MDPI](https://www.mdpi.com/2075-4418/13/15/2537))
4. Gul, S., Khan, M. S., **Hossain, M. S. A.**, Chowdhury, M. E. H., & Sumon, M. S. I. (2024). A Comparative Study of Decoders for Liver and Tumor Segmentation Using a Self-ONN-Based Cascaded Framework. *Diagnostics*, 14(23), 2761. https://doi.org/10.3390/diagnostics14232761 ([MDPI](https://www.mdpi.com/2075-4418/14/23/2761))
5. Sumon, M. S. I., Islam, K. R., **Hossain, S. A.**, Rafique, T., Ghosh, R., Hassan, G. S., Podder, K. K., Barhom, N., Tamimi, F., & Chowdhury, M. E. H. (2025). Self-CephaloNet: a two-stage novel framework using operational neural network for cephalometric analysis. *Neural Computing and Applications*, 37(16), 9777–9805. https://doi.org/10.1007/s00521-025-11097-6 ([Springer](https://link.springer.com/article/10.1007/s00521-025-11097-6))
6. Jahan, I., Chowdhury, M. E. H., Murugappan, M., Podder, K. K., Rahman, T., Datta, S., **Hossain, M. S. A.**, Hossen, M. M., Mekki, Y. M. S., & Roy, S. S. (2026). An Automated Multimodal Glaucoma Detection Framework Using ViT and a Stacking-Based Ensemble. *arXiv preprint*, arXiv:2607.02692. https://arxiv.org/abs/2607.02692

## License

MIT License — free to use, modify, and redistribute. See [LICENSE](LICENSE).
