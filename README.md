# Distribution Matching for Self-Supervised Transfer Learning
Official implementation of Distribution Matching (DM) for Self-Supervised Transfer Learning.

[[Paper](https://arxiv.org/abs/2502.14424)]
[[Repository](https://github.com/vincen-github/DM)]

## Distribution matching in brief

DM is a principled self-supervised framework that reformulates representation
learning as a measure-alignment problem via the Mallows distance. In contrast
to existing heuristic regularizers that act as defensive measures against
representation collapse, DM provides an explicit geometric blueprint.

## Organization
The checkpoints are saved in the `models` directory every 100 epochs during training and are used to reproduce the reported results. The `dataset` directory contains code for loading datasets, the `eval` directory handles evaluation, and the `method` directory involves the implementation of DM. The `model.py` file defines the encoder structure. Creating a folder named `data` and decompressing the dataset there in advance is required.

## Supported Datasets
- CIFAR-10 
- CIFAR-100
- STL-10

## Environment
All experiments were conducted using a single Tesla V100 GPU unit. The torch version is 2.2.1+cu118 and the CUDA version is 11.8.
Batch-wise OT additionally requires SciPy (`pip install scipy`).

## Usage
```
python -u -m train --dataset cifar10
python -u -m train --dataset cifar100
python -u -m train --dataset stl10
python -u -m train --method batchwise_ot --dataset cifar10 --Kprime 64 --emb 64 --eps .1 --lambda_param 10 --head_size 4096 --epoch 700
```

Training uses the optimized DM loop by default. It extracts encoder and head
features once for the five critic updates, then runs one fresh differentiable
encoder/head pass for the model update. Use `--train_loop legacy` to retain the
historical repeated full-forward/backward loop for reproducibility, and
`--critic_steps N` to change the number of critic updates (default: 5).

The objective definitions and optimizer-step counts are preserved. Training
trajectories are not promised to be bitwise identical: the legacy loop's
redundant train-mode forwards also updated batch-normalization statistics and
consumed random-number-generator state.

## Main benchmark

Latest results (linear / 5-NN):

| Method | CIFAR-10 | CIFAR-100 | STL-10 |
| --- | --- | --- | --- |
| Barlow Twins | 87.32 / 84.74 | 55.88 / 46.41 | 81.41 / 76.41 |
| SimCLR | 91.23 / 88.57 | 65.16 / 56.05 | 89.44 / 84.68 |
| HaoChen et al. | 86.95 / 82.04 | 56.48 / 48.62 | 81.54 / 77.31 |
| VICReg | 90.16 / 86.10 | 61.63 / 52.59 | 88.63 / 83.13 |
| DM | 92.11 / 89.17 | 67.71 / 56.18 | 90.22 / 85.51 |

## Optional Batch-wise OT

Batch-wise OT is an optional accelerated variant invoked as `--method batchwise_ot`. It replaces the expensive global distribution-matching problem with a balanced optimal-transport assignment solved independently within each minibatch, substantially shortening training while trading some downstream accuracy for speed.

| Method | CIFAR-10 linear / 5-NN | Approximate seconds / epoch | Notes |
| --- | --- | ---: | --- |
| DM | 92.11 / 89.17 | 180.34 | Public DM loop; V100 timing. |
| Optimized DM | -- | 72.28 | Optimized faithful loop; V100 timing. |
| Batch-wise OT | 90.22 / 87.16 | approximately 31 | Faster minibatch OT variant with lower downstream accuracy. |

Timing stacks and configurations differ, so the table is directional rather
than a controlled cross-method speed/accuracy comparison.

## Training-stack benchmark

This is a training-stack benchmark, not an accuracy comparison. On trusted
commit `a7ba774a0c65f0d367b884bb27bd30d9fe13327b`, measured on a Tesla
V100-SXM2 with PyTorch 2.2.1+cu118, CIFAR-10, ResNet-18, batch size 512, two
views, embedding/center dimensions 384/384, and five critic steps, with no
evaluation or checkpoint I/O in the timed region: 10 epochs were measured and
epoch 0 was excluded from the steady summary.

| Loop | Peak allocated / reserved | Seconds / epoch | Projected GPU-hours / 1000 epochs |
| --- | --- | ---: | ---: |
| Published | 9.31 / 9.66 GiB | 180.34 | 50.09 |
| Optimized | 4.78 / 5.14 GiB | 72.28 | 20.08 |

The optimized loop delivers 2.50x epoch throughput: about 59.9% lower epoch
time, 48.7% lower allocated memory, and 46.8% lower reserved memory.

## Contributors

With author Wensen Ma's approval, CodeX implemented and helped complete the
training-loop optimization and the optional Batch-wise OT path.

## Citation
```
@misc{jiao2025distributionmatchingselfsupervisedtransfer,
      title={Distribution Matching for Self-Supervised Transfer Learning}, 
      author={Yuling Jiao and Wensen Ma and Defeng Sun and Hansheng Wang and Yang Wang},
      year={2025},
      eprint={2502.14424},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2502.14424}, 
}
```
