# ControlNet Inference Parameter Optimization

This repository contains the source code, technical report, and experimental results for the term project of Numerical and Combinatorial Optimization.

## Project Description

This project formulates ControlNet inference parameter tuning as a black-box optimization problem. The optimized parameters include:

- Control strength
- Guidance scale
- DDIM sampling steps

Three optimization methods are compared:

- Random Search
- Hill Climbing
- Adaptive Evolution Strategy

The objective function combines SSIM, color similarity, and sampling step cost to evaluate both generated image quality and computational efficiency.

## Experimental Setting

| Setting | Value |
|---|---:|
| Number of independent runs | 30 |
| Evaluation budget per run | 30 |
| Validation images per evaluation | 5 |
| Hill Climbing neighbors | 5 |
| Re-check repeat | 3 |
| Complete test set size | 2500 |
| GPU | Google Colab L4 GPU |
| Estimated total runtime | About 87.7 hours |

## Final Test Results

The final evaluation was conducted on the complete test set of 2500 images.

| Method | Objective | SSIM | ColorSim | StepCost |
|---|---:|---:|---:|---:|
| Random Search | 0.6182 | 0.7508 | 0.8239 | 0.04 |
| Hill Climbing | 0.5531 | 0.6850 | 0.7909 | 0.16 |
| Adaptive ES | 0.5722 | 0.6907 | 0.7925 | 0.08 |

The results show that Random Search achieves the best final test performance, followed by Adaptive ES and Hill Climbing.

## Repository Structure

```text
controlnet-optimization-term-project/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── controlnet_optimization_term_project.ipynb
├── report/
│   └── technical_report.pdf
├── results/
│   ├── convergence_curve.png
│   ├── summary_budget30_K5_neighbor5_fulltest2500_v1.csv
│   ├── wilcoxon_budget30_K5_neighbor5_fulltest2500_v1.csv
│   └── qualitative_examples/
├── model/
│   └── README.md
└── src/