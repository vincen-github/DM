# Distribution Matching for Self-Supervised Transfer Learning
Official implementation of Distribution Matching (DM) for Self-Supervised Transfer Learning.

[[Paper](https://arxiv.org/abs/2502.14424)]
[[Repository](https://github.com/vincen-github/DM)]

## Distribution matching in brief

DM recasts collapse prevention in self-supervised learning from an implicit
defensive mechanism into an explicit distribution-matching problem. Rather
than relying only on negatives, stop-gradient heuristics, or covariance
penalties, it asks the representation distribution \(P_f=f_{\#}P_A\) to match
a reference distribution whose geometry is specified in advance.

Let \(c_1,\ldots,c_{K'}\in\mathbb{S}^{d^*-1}\) be the reference centers,
\(C\sim\operatorname{Unif}\{1,\ldots,K'\}\), and
\(\gamma\sim\mathcal{N}(0,I_{d^*})\). The public implementation uses the
unit-sphere reference variable

\[
R^{(k)}=
\frac{c_k+\varepsilon\gamma/\lVert\gamma\rVert_2}
{\left\lVert c_k+\varepsilon\gamma/\lVert\gamma\rVert_2\right\rVert_2},
\qquad R=R^{(C)},
\]

and hence the distribution to be matched is

\[
P_R=\mathcal{L}(R)=\frac{1}{K'}\sum_{k=1}^{K'}P_R^{(k)},
\qquad P_R^{(k)}=\mathcal{L}\!\left(R^{(k)}\right).
\]

For two augmentations \(X', X'' \sim \mathcal{A}(X)\), the alignment term is

\[
L_{\mathrm{align}}(f) = \mathbb{E}_X\,\mathbb{E}_{X',X''\sim\mathcal{A}(X)}
\lVert f(X') - f(X'') \rVert_2^2.
\]

Writing \(Z\sim P_f\), the first-order Mallows/Wasserstein distance is

\[
W_1(P_f,P_R)=
\inf_{\pi\in\Pi(P_f,P_R)}\mathbb{E}_{(Z,R)\sim\pi}\lVert Z-R\rVert_1.
\]

The paper's population objective is

\[
L(f)=L_{\mathrm{align}}(f)+\lambda W_1(P_f,P_R).
\]

By Kantorovich--Rubinstein duality,

\[
W_1(P_f,P_R)=\sup_{\lVert g\rVert_{\mathrm{Lip}}\leq 1}
\left\{\mathbb{E}_{Z\sim P_f}g(Z)-\mathbb{E}_{R\sim P_R}g(R)\right\}.
\]

The public DM loop uses a learned critic with a practical Euclidean
gradient-penalty surrogate while jointly preserving augmentation invariance
through \(L_{\mathrm{align}}\). It is not an exact numerical realization of
the displayed \(L_1\) dual.

## Organization
The checkpoints are saved in the `models` directory every 100 epochs during training and are used to reproduce the reported results. The `dataset` directory contains code for loading datasets, the `eval` directory handles evaluation, and the `method` directory involves the implementation of DM. The `model.py` file defines the encoder structure. Creating a folder named `data` and decompressing the dataset there in advance is required.

## Supported Datasets
- CIFAR-10 
- CIFAR-100
- STL-10

## Environment
All experiments were conducted using a single Tesla V100 GPU unit. The torch version is 2.2.1+cu118 and the CUDA version is 11.8.
The optional no-v batch-regression path additionally requires SciPy for its
Hungarian assignment (`pip install scipy`).

## Usage
```
python -u -m train --dataset cifar10
python -u -m train --dataset cifar100
python -u -m train --dataset stl10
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

Author-supplied current project results (linear / 5-NN; not values attributed
to the linked arXiv paper) are:

| Method | CIFAR-10 | CIFAR-100 | STL-10 |
| --- | --- | --- | --- |
| Barlow Twins | 87.32 / 84.74 | 55.88 / 46.41 | 81.41 / 76.41 |
| SimCLR | 91.23 / 88.57 | 65.16 / 56.05 | 89.44 / 84.68 |
| HaoChen et al. | 86.95 / 82.04 | 56.48 / 48.62 | 81.54 / 77.31 |
| VICReg | 90.16 / 86.10 | 61.63 / 52.59 | 88.63 / 83.13 |
| DM | 92.11 / 89.17 | 67.71 / 56.18 | 90.22 / 85.51 |

## Optional no-v direct batch regression

`--method batch_regression` is an explicit no-v alternative to DM. It uses
neither a critic nor a flow; public DM itself uses a critic, not a learned
flow. The no-v method instead builds exactly one balanced pool of \(B\) center
slots per two-view minibatch, with no auxiliary redundant copies beyond those
\(B\) slots. Each center receives
\(\lfloor B/K' \rfloor\) slots, with one additional slot for exactly
\(B \bmod K'\) centers. A Hungarian assignment maximizes average two-view
cosine similarity to those slots; perturbed assigned targets are then fit with
the two-view regression loss plus alignment. This is an independent
strict-balanced minibatch approximation, not a mathematically equivalent
global-to-batch OT formulation. It substantially shortens training while
sacrificing downstream accuracy.

The centers are a spectral simplex/ETF construction (when \(d \ge K'-1\),
their Gram matrix has diagonal 1 and off-diagonal \(-1/(K'-1)\)). For
normalized views \(z_1,z_2\), strict slots \(S_B\), and a permutation
\(\pi\), the assignment and no-v objective are

\[
\pi^* = \arg\max_{\pi} \frac{1}{B}\sum_{i=1}^{B}
\frac{z_{1i}^{\top}s_{\pi(i)} + z_{2i}^{\top}s_{\pi(i)}}{2},
\qquad r_i = \operatorname{perturb}(s_{\pi^*(i)}),
\]

\[
L_{\mathrm{no-v}} = \tfrac{1}{2}\left[\operatorname{MSE}(z_1,r) +
\operatorname{MSE}(z_2,r)\right] + \lambda\operatorname{MSE}(z_1,z_2).
\]

Known configuration:

```
python -u -m train --method batch_regression --dataset cifar10 --Kprime 64 --emb 64 --eps .1 --lambda_param 10 --head_size 4096 --epoch 700
```

| Method | CIFAR-10 linear / 5-NN | Approximate seconds / epoch | Notes |
| --- | --- | ---: | --- |
| DM (author-supplied project result) | 92.11 / 89.17 | 180.34 | Result and separately controlled legacy/public-loop V100 profiler timing. |
| Optimized DM (author-supplied stack benchmark) | -- | 72.28 | Faithful optimized loop; controlled V100 profiler. |
| No-v direct batch regression (observed) | approximately 90.22 / 87.16 | approximately 31 | Historical end-to-end run; evaluation/checkpoint overhead included, not a controlled strict-slot timing benchmark. |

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
training-loop optimization and the optional no-v batch-regression path.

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
