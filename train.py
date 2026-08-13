from tqdm import tqdm
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingWarmRestarts
import torch.backends.cudnn as cudnn
from methods.utils import gen_centers
from methods.batchwise_ot import gen_etf_centers
from model import Critic
from numpy import mean
from cfg import get_cfg
from datasets import get_ds
from methods import get_method
from torch import save, load


BATCHWISE_OT_METHOD_NAMES = frozenset({"batchwise_ot", "batch_regression"})


def is_batchwise_ot_method(method_name):
    """Return whether a CLI method name selects the Batch-wise OT implementation."""
    return method_name in BATCHWISE_OT_METHOD_NAMES


def set_critic_requires_grad(critic, requires_grad):
    for parameter in critic.parameters():
        parameter.requires_grad_(requires_grad)


def make_batchwise_ot_scheduler(optimizer, cfg):
    """Historical no-v cosine schedule; not used by the DM training path."""
    return CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.epoch, T_mult=cfg.Tmult, eta_min=cfg.eta_min
    )


def apply_batchwise_ot_late_drop(scheduler, epoch, cfg):
    """Persist a historical late drop by scaling the scheduler base learning rates."""
    if epoch in {cfg.epoch - offset for offset in cfg.drop}:
        scheduler.base_lrs = [lr * cfg.drop_gamma for lr in scheduler.base_lrs]
        return True
    return False

if __name__ == "__main__":
    cfg = get_cfg()

    ds = get_ds(cfg.dataset)(cfg.bs, cfg, cfg.num_workers)

    centers = (
        gen_etf_centers(cfg.Kprime, cfg.emb)
        if is_batchwise_ot_method(cfg.method)
        else gen_centers(cfg.Kprime, cfg.emb)
    )
    model = get_method(cfg.method)(cfg, centers)

    model.cuda().train()
    if cfg.fname is not None:
        model.load_state_dict(load(cfg.fname))

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=cfg.adam_l2)
    critic = None
    critic_optimizer = None
    if cfg.method == "dm":
        critic = Critic(cfg.emb).cuda().train()
        critic_optimizer = optim.Adam(critic.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=1e-4)
    scheduler = (
        make_batchwise_ot_scheduler(optimizer, cfg)
        if is_batchwise_ot_method(cfg.method)
        else None
    )

    eval_every = cfg.eval_every
    lr_warmup = 0 if cfg.lr_warmup else 500
    cudnn.benchmark = True

    eps = cfg.eps

    for ep in range(cfg.epoch):
        if scheduler is not None:
            apply_batchwise_ot_late_drop(scheduler, ep, cfg)
        loss_ep = []
        critic_loss_ep = []
        iters = len(ds.train)
        for n_iter, (samples, _) in enumerate(tqdm(ds.train, position=1)):
            if lr_warmup < 500:
                lr_scale = (lr_warmup + 1) / 500
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg.lr * lr_scale
                lr_warmup += 1
            elif scheduler is not None:
                scheduler.step(ep + n_iter / iters)

            if is_batchwise_ot_method(cfg.method):
                optimizer.zero_grad()
                loss = model(samples, eps)
                loss.backward()
                optimizer.step()
            elif cfg.train_loop == "legacy":
                for i in range(cfg.critic_steps):
                    critic_optimizer.zero_grad()
                    _, critic_loss = model(samples, critic, eps)
                    critic_loss.backward(retain_graph=True)
                    critic_optimizer.step()
                    if i == cfg.critic_steps - 1:
                        critic_loss_ep.append(critic_loss.item())

                optimizer.zero_grad()
                loss, _ = model(samples, critic, eps)
                loss.backward()
                optimizer.step()
            else:
                critic_features = model.extract_features_no_grad(samples)
                for i in range(cfg.critic_steps):
                    critic_optimizer.zero_grad()
                    critic_loss = model.critic_loss_from_features(critic_features, critic, eps)
                    critic_loss.backward()
                    critic_optimizer.step()
                    if i == cfg.critic_steps - 1:
                        critic_loss_ep.append(critic_loss.item())

                optimizer.zero_grad()
                set_critic_requires_grad(critic, False)
                critic_optimizer.zero_grad()
                try:
                    loss = model.model_loss_from_samples(samples, critic, eps)
                    loss.backward()
                    optimizer.step()
                finally:
                    set_critic_requires_grad(critic, True)
            loss_ep.append(loss.item())
            
        if (ep + 1) % eval_every == 0:
            acc_knn, acc = model.get_acc(ds.clf, ds.test)
            print({"acc": acc[1], "acc_5": acc[5], "acc_knn": acc_knn})

        if (ep + 1) % 100 == 0:
            fname = f"models/{cfg.method}_{cfg.dataset}_{ep}_{acc[1]}_{acc_knn}.pt"
            save(model.state_dict(), fname)

        metrics = {"loss": mean(loss_ep), "ep": ep}
        if cfg.method == "dm":
            metrics["critic_loss"] = mean(critic_loss_ep)
        print(metrics)

