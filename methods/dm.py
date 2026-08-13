import torch
from torch.nn.functional import normalize
from .base import BaseMethod
from torch import cat, norm, rand, ones, mean
from torch.autograd import grad
from .utils import gen_reference


def dm(x0, x1, critic, centers, eps, lambda_param=1):
    # normalize x0 and x1
    x0 = normalize(x0)
    x1 = normalize(x1)
    
    # Get the number of augmentations and the dimension
    N = x0.size(0)
    D = x0.size(1)
    
    x = cat([x0, x1], dim=0)
    
    reference = gen_reference(centers, 2 * N, eps)
    
    alpha = rand(1).repeat(2 * N, D).to(x0.device)
    interpolates = alpha * x + (1 - alpha) * reference
    
    critic_score = critic(interpolates).reshape(-1)
    gradients = grad(
                outputs=critic_score,
                inputs=interpolates,
                grad_outputs=ones(2 * N).to(x0.device),
                create_graph=True,
                retain_graph=True
            )[0]
    gp = mean(pow(gradients.norm(2, dim=1) - 1, 2))
    
    wasserstein = mean(critic(reference)) - mean(critic(x))
    
    return norm(x0 - x1, p=2, dim=1).pow(2).mean() + lambda_param * wasserstein, -wasserstein + gp


def critic_dm(x0, x1, critic, centers, eps):
    """Critic objective for detached representation features."""
    x0 = normalize(x0.detach())
    x1 = normalize(x1.detach())
    N, D = x0.shape
    x = cat([x0, x1], dim=0)

    reference = gen_reference(centers, 2 * N, eps)
    alpha = torch.rand(1, device=x.device, dtype=x.dtype)
    interpolates = (alpha * x + (1 - alpha) * reference).requires_grad_(True)

    critic_score = critic(interpolates).reshape(-1)
    gradients = grad(
        outputs=critic_score,
        inputs=interpolates,
        grad_outputs=ones(2 * N).to(x0.device),
        create_graph=True,
        retain_graph=True,
    )[0]
    gp = mean(pow(gradients.norm(2, dim=1) - 1, 2))
    wasserstein = mean(critic(reference)) - mean(critic(x))
    return -wasserstein + gp


def model_dm(x0, x1, critic, centers, eps, lambda_param=1):
    """Model objective without the critic-only gradient-penalty graph."""
    x0 = normalize(x0)
    x1 = normalize(x1)
    x = cat([x0, x1], dim=0)
    reference = gen_reference(centers, 2 * x0.size(0), eps)
    wasserstein = mean(critic(reference)) - mean(critic(x))
    return norm(x0 - x1, p=2, dim=1).pow(2).mean() + lambda_param * wasserstein


class DM(BaseMethod):
    """ implements our ssl loss"""
    def __init__(self, cfg, centers):
        super().__init__(cfg)
        self.loss_f = dm
        self.centers = centers

    def _features(self, samples):
        bs = len(samples[0])
        h = [self.model(x.cuda(non_blocking=True)) for x in samples]
        h = self.head(cat(h))
        return [h[i * bs: (i + 1) * bs] for i in range(len(samples))]

    def extract_features_no_grad(self, samples):
        """Extract train-mode features once for all critic updates."""
        with torch.no_grad():
            return self._features(samples)

    def critic_loss_from_features(self, features, critic, eps):
        """Return the pair-averaged critic-only objective from detached features."""
        critic_loss = 0
        for i in range(len(features) - 1):
            for j in range(i + 1, len(features)):
                critic_loss += critic_dm(features[i], features[j], critic, self.centers, eps)
        return critic_loss / self.num_pairs

    def model_loss_from_samples(self, samples, critic, eps):
        """Return a fresh differentiable, pair-averaged model objective."""
        features = self._features(samples)
        loss = 0
        for i in range(len(features) - 1):
            for j in range(i + 1, len(features)):
                loss += model_dm(features[i], features[j], critic, self.centers, eps)
        return loss / self.num_pairs

    def forward(self, samples, critic, eps):
        """Legacy-compatible combined model and critic objectives."""
        features = self._features(samples)
        loss = 0
        critic_loss = 0
        for i in range(len(features) - 1):
            for j in range(i + 1, len(features)):
                returns = self.loss_f(features[i], features[j], critic, self.centers, eps)
                loss += returns[0]
                critic_loss += returns[1]
        loss /= self.num_pairs
        critic_loss /= self.num_pairs
        return loss, critic_loss
