"""Batch-wise OT: balanced minibatch assignment followed by direct target regression."""

import torch
from torch import cat
from torch.nn.functional import mse_loss, normalize

from .base import BaseMethod


def gen_etf_centers(num_centers, dim, device=None, dtype=torch.float32):
    """Generate spectral simplex/ETF centers, padded to ``dim`` coordinates.

    For ``dim >= num_centers - 1`` the returned unit vectors have Gram matrix
    diagonal one and off-diagonal ``-1 / (num_centers - 1)``. With fewer
    coordinates, this is its largest-eigenspace projection.
    """
    if num_centers < 1 or dim < 1:
        raise ValueError("num_centers and dim must both be positive")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if num_centers == 1:
        center = torch.zeros((1, dim), device=device, dtype=dtype)
        center[0, 0] = 1
        return center

    gram = torch.eye(num_centers, dtype=torch.float64)
    gram -= torch.ones((num_centers, num_centers), dtype=torch.float64) / num_centers
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    d_eff = min(dim, num_centers - 1)
    values = eigenvalues[-d_eff:].clamp_min(0).sqrt()
    centers = eigenvectors[:, -d_eff:] * values.unsqueeze(0)
    centers = normalize(centers, dim=1)
    if d_eff < dim:
        centers = torch.nn.functional.pad(centers, (0, dim - d_eff))
    return centers.to(device=device, dtype=dtype)


def balanced_center_slots(centers, batch_size):
    """Return exactly ``batch_size`` center slots, balanced to within one slot."""
    num_centers = centers.size(0)
    if num_centers == 0:
        raise ValueError("at least one reference center is required")
    base, remainder = divmod(batch_size, num_centers)
    counts = torch.full((num_centers,), base, device=centers.device, dtype=torch.long)
    if remainder:
        # Randomizing only which centers receive the extra slot preserves balance.
        extra = torch.randperm(num_centers, device=centers.device)[:remainder]
        counts[extra] += 1
    return torch.repeat_interleave(centers, counts, dim=0), counts


def perturb_targets(targets, eps):
    """Independently perturb [B, d] unit targets without the legacy shape bug."""
    directions = normalize(torch.randn_like(targets), dim=1)
    return normalize(targets + eps * directions, dim=1)


def hungarian_targets(z1, z2, centers, eps):
    """Assign strict balanced slots by maximum average two-view cosine similarity."""
    # Keep SciPy optional for users of the original DM path.
    from scipy.optimize import linear_sum_assignment

    slots, counts = balanced_center_slots(centers, z1.size(0))
    similarity = ((z1 @ slots.T) + (z2 @ slots.T)) / 2
    row_ind, col_ind = linear_sum_assignment((-similarity.detach()).cpu().numpy())
    # Hungarian returns one slot per sample; preserve row order in the target tensor.
    assigned = torch.empty_like(z1)
    assigned[torch.as_tensor(row_ind, device=z1.device)] = slots[
        torch.as_tensor(col_ind, device=z1.device)
    ]
    return perturb_targets(assigned, eps), counts


def batchwise_ot_loss(x1, x2, centers, eps, lambda_param):
    """Batch-wise OT loss: regression after balanced minibatch assignment plus alignment."""
    z1 = normalize(x1, dim=1)
    z2 = normalize(x2, dim=1)
    targets, counts = hungarian_targets(z1, z2, centers, eps)
    loss = 0.5 * (mse_loss(z1, targets) + mse_loss(z2, targets))
    loss = loss + lambda_param * mse_loss(z1, z2)
    return loss, counts


class BatchwiseOT(BaseMethod):
    """Batch-wise OT with balanced minibatch assignment and direct target regression."""

    def __init__(self, cfg, centers):
        super().__init__(cfg)
        self.centers = centers
        self.lambda_param = cfg.lambda_param

    def _features(self, samples):
        if len(samples) != 2:
            raise ValueError("Batch-wise OT requires exactly two augmented views")
        batch_size = len(samples[0])
        features = [self.model(view.cuda(non_blocking=True)) for view in samples]
        features = self.head(cat(features, dim=0))
        return features[:batch_size], features[batch_size:]

    def forward(self, samples, eps):
        z1, z2 = self._features(samples)
        loss, _ = batchwise_ot_loss(z1, z2, self.centers, eps, self.lambda_param)
        return loss
