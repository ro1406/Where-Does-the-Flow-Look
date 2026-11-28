"""Adapters that plug the OFFICIAL CorrMLP / FSDiffReg / FlowReg models and losses into our pipeline.

Conventions (identical to every other method in this project)
  * volumes are (Z,H,W), intensities in [0,1] (our cache); fixed = ED, moving = ES.
  * predictors return a flow (3,Z,H,W) = (dx,dy,dz) in voxels with warped_ES(x) = ES(x + u(x)).
  * the three official codebases use tensor dimension order (Z,H,W) for the flow channels, i.e.
    channel 0 = dz, 1 = dy, 2 = dx. We convert with `to_ours` (a channel reversal) at the boundary.

Training protocols follow each official repo (see the *_CFG dicts) except for the deviations listed in
the summary: our data cache/splits, our flip+rot90 augmentation, evaluation direction only (ES -> ED).
"""
import numpy as np
import torch
import torch.nn as nn

from . import vendor

# --------------------------------------------------------------------------------------------------
# official hyper-parameters (read from the repos, see summary.md for sources)
CORRMLP_CFG = dict(  # Registration-CorrMLP: CorrMLP/train.py defaults + CorrMLP() constructor
    lr=1e-4, betas=(0.9, 0.999), epochs=100, steps_per_epoch=1000, batch_size=1,
    ncc_win=9, w_ncc=1.0, w_grad=1.0, enc_channels=8, dec_channels=16, use_checkpoint=True)
FSDIFFREG_CFG = dict(  # FSDiffReg: config/train_3D.json
    lr=2e-4, betas=(0.5, 0.999), epochs=700, batch_size=1, n_timestep=2000, linear_start=1e-6,
    linear_end=1e-2, loss_lambda=20, gamma=1, inner_channel=8, channel_multiplier=[1, 2, 4, 4],
    attn_res=[10], res_blocks=1, dropout=0)
FLOWREG_CFG = dict(  # FlowReg (arXiv 2603.01073): paper text + flowreg/train.yaml
    lr=1e-4, betas=(0.9, 0.999), epochs=100, warmup_epochs=2, batch_size=1,  # yaml says 4, paper says 1
    ncc_win=9, reg_weight=1.0, ema_momentum=0.99, clip_grad=1.0, t_channels=64, enc_channels=8,
    dec_channels=16, use_checkpoint=True)
# inference setting of the authors' example script (examples/inference_flowreg.py) = paper default
FLOWREG_INFER = dict(eta=5.0, recycle=True, no_heun=False, guidance_weight=0.05, guidance_ncc_win=7,
                     guidance_reg=True)


def to_ours(flow):
    """official (dz,dy,dx) channel order -> our (dx,dy,dz); works on (N,3,...) tensors."""
    return flow[:, [2, 1, 0]]


def to_np(t):
    return t[0].detach().float().cpu().numpy().astype(np.float32)


class _Pred3D:
    """Predictor base: __call__(ed, es) -> (3,Z,H,W) float32 numpy flow in OUR convention."""
    is3d = True
    name = "?"

    def __init__(self, device="cpu"):
        self.device = device

    def _tensors(self, ed, es):
        f = torch.from_numpy(np.ascontiguousarray(ed, np.float32))[None, None].to(self.device)
        m = torch.from_numpy(np.ascontiguousarray(es, np.float32))[None, None].to(self.device)
        return f, m


# ==================================================================================================
# CorrMLP
# ==================================================================================================

def build_corrmlp(device="cpu", use_checkpoint=None):
    nets, _ = vendor.corrmlp()
    c = CORRMLP_CFG
    m = nets.CorrMLP(in_channels=1, enc_channels=c["enc_channels"], dec_channels=c["dec_channels"],
                     use_checkpoint=c["use_checkpoint"] if use_checkpoint is None else use_checkpoint)
    return m.to(device)


def corrmlp_losses():
    _, losses = vendor.corrmlp()
    c = CORRMLP_CFG
    return losses.NCC(win=c["ncc_win"]).loss, losses.Grad("l2").loss


class CorrMLPPredictor(_Pred3D):
    name = "corrmlp"

    def __init__(self, model, device="cpu"):
        super().__init__(device)
        self.model = model

    @torch.no_grad()
    def __call__(self, ed, es):
        self.model.eval()
        f, m = self._tensors(ed, es)
        _, flow = self.model(f, m)
        return to_np(to_ours(flow))


def corrmlp_step_fn(model, opt, stream, device):
    """One official CorrMLP iteration: loss = 1.0*NCC(win 9) + 1.0*Grad-L2 (voxel units)."""
    ncc, grad = corrmlp_losses()
    c = CORRMLP_CFG

    def step(i):
        fixed, moving = stream.next(device)
        model.train()
        warped, flow = model(fixed, moving)
        l_ncc = ncc(fixed, warped) * c["w_ncc"]
        l_reg = grad(None, flow) * c["w_grad"]
        loss = l_ncc + l_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {"loss": loss.item(), "ncc": l_ncc.item(), "reg": l_reg.item()}
    return step


# ==================================================================================================
# FSDiffReg
# ==================================================================================================

class FSDiffRegNet(nn.Module):
    """Thin holder around the official GaussianDiffusion (denoise_fn = dual-branch UNet, stn, losses)."""

    def __init__(self, device="cpu", image_size=(128, 128, 32)):
        super().__init__()
        unet, diff, loss, init = vendor.fsdiffreg(device)
        c = FSDIFFREG_CFG
        score = unet.UNet(in_channel=3, out_channel=1, inner_channel=c["inner_channel"],
                          channel_mults=c["channel_multiplier"], attn_res=c["attn_res"],
                          res_blocks=c["res_blocks"], dropout=c["dropout"], image_size=list(image_size), opt=None)
        stn = unet.Dense3DSpatialTransformer()
        self.g = diff.GaussianDiffusion(score, stn, channels=None, loss_type="l2", conditional=True,
                                        schedule_opt=None, loss_lambda=c["loss_lambda"], gamma=c["gamma"])
        # exactly what the official define_G does for a fresh run (networks.py)
        init.init_weights(self.g.denoise_fn, init_type="orthogonal")
        init.init_weights(self.g.stn, init_type="normal")
        self.g.set_loss(device)
        self.g.set_new_noise_schedule(dict(schedule="linear", n_timestep=c["n_timestep"],
                                           linear_start=c["linear_start"], linear_end=c["linear_end"]), device)

    @staticmethod
    def pack(fixed, moving):
        """Official convention: images in [-1,1] ('centered'), 'M' moving, 'F' fixed."""
        return {"M": moving * 2 - 1, "F": fixed * 2 - 1}

    def losses(self, fixed, moving):
        """Official p_losses: l_pix (noise MSE) + 20*NCC(score-weighted) + 20*Grad-L2. -> [..], [l_pix, l_sim, l_smt, tot]"""
        return self.g(self.pack(fixed, moving))

    @torch.no_grad()
    def register(self, fixed, moving):
        """Official inference (GaussianDiffusion.registration / p_sample_loop): ONE deterministic network
        evaluation at t = 0 with the clean fixed image as the 'noisy' input (no sampling loop)."""
        d = self.pack(fixed, moving)
        _, flow, _, _ = self.g.registration(torch.cat([d["M"], d["F"]], dim=1))
        return flow


class FSDiffRegPredictor(_Pred3D):
    name = "fsdiffreg"
    n_network_evals = 1

    def __init__(self, net, device="cpu"):
        super().__init__(device)
        self.net = net

    @torch.no_grad()
    def __call__(self, ed, es):
        self.net.eval()
        f, m = self._tensors(ed, es)
        return to_np(to_ours(self.net.register(f, m)))


def fsdiffreg_step_fn(net, opt, stream, device):
    def step(i):
        fixed, moving = stream.next(device)
        net.train()
        opt.zero_grad(set_to_none=True)
        _, (l_pix, l_sim, l_smt, l_tot) = net.losses(fixed, moving)
        l_tot.backward()
        opt.step()
        return {"loss": l_tot.item(), "sim": l_sim.item(), "reg": l_smt.item()}
    return step


# ==================================================================================================
# FlowReg
# ==================================================================================================

def build_flowreg(device="cpu", use_checkpoint=None):
    nets, _, _, _ = vendor.flowreg()
    c = FLOWREG_CFG
    m = nets.FlowReg(in_chs=1, enc_chs=c["enc_channels"], dec_chs=c["dec_channels"], t_chs=c["t_channels"],
                     use_checkpoint=c["use_checkpoint"] if use_checkpoint is None else use_checkpoint)
    return m.to(device)


class FlowRegTrainer:
    """Port of flowreg/train.py (warmup -> reflow). The student is trained with L_reg = NCC + Grad-L2 on the
    DDF it predicts from (noise, t) ; during reflow the input is t*teacher_ddf + (1-t)*noise, with the teacher
    an EMA copy of the student (copied from the student once, when warmup ends). Gradient clipping at 1.0.
    (The repo also computes l_fm_mse / l_fm_ncc but only logs them; they are not in the optimised loss.)"""

    def __init__(self, model, teacher, opt, stream, device, warmup_steps, spacing):
        _, losses, _, _ = vendor.flowreg()
        nets, _, _, _ = vendor.flowreg()
        c = FLOWREG_CFG
        self.model, self.teacher, self.opt, self.stream, self.device = model, teacher, opt, stream, device
        self.warmup_steps = warmup_steps
        self.stn = nets.SpatialTransformer(mode="bilinear").to(device)
        self.ncc = losses.NCC(win=c["ncc_win"])
        self.grad = losses.Grad("l2")
        mn = min(spacing)
        self.noise_scale = torch.tensor([mn / s for s in spacing], device=device).view(1, 3, 1, 1, 1)
        self.c = c

    @staticmethod
    @torch.no_grad()
    def ema_update(teacher, student, momentum):
        for t_p, s_p in zip(teacher.parameters(), student.parameters()):
            t_p.data.mul_(momentum).add_(s_p.data, alpha=1 - momentum)

    def step(self, i):
        c, dev = self.c, self.device
        fixed, moving = self.stream.next(dev)
        B = fixed.shape[0]
        self.model.train()
        warm = i <= self.warmup_steps
        noise = torch.randn(B, 3, *fixed.shape[2:], device=dev) * self.noise_scale * 5
        t_zero = torch.zeros(B, device=dev)
        if warm:
            pred = self.model(fixed, moving, noise, t_zero)
        else:
            with torch.no_grad():
                target = self.teacher(fixed, moving, noise, t_zero)
            t = torch.sigmoid(torch.randn(B, device=dev))  # logit-normal
            te = t[:, None, None, None, None]
            noisy = (te * target + (1 - te) * noise).detach()
            pred = self.model(fixed, moving, noisy, t)
        warped = self.stn(moving, pred)
        l_ncc = self.ncc.loss(fixed, warped)
        l_reg = self.grad.loss(None, pred) * c["reg_weight"]
        loss = l_ncc + l_reg
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=c["clip_grad"])
        self.opt.step()
        self.ema_update(self.teacher, self.model, c["ema_momentum"])
        if i == self.warmup_steps:  # end of warmup: teacher := student
            self.teacher.load_state_dict(self.model.state_dict())
        return {"loss": loss.item(), "ncc": l_ncc.item(), "reg": l_reg.item(), "phase": 0.0 if warm else 1.0}


class FlowRegPredictor(_Pred3D):
    """N-step FlowReg inference with the authors' own Sampler (flowreg/test.py, imported verbatim)."""

    def __init__(self, model, num_steps, device="cpu", seed=0, **kw):
        super().__init__(device)
        _, _, test, _ = vendor.flowreg()
        self.model, self.num_steps, self.seed = model, num_steps, seed
        args = dict(FLOWREG_INFER)
        args.update(kw)
        self.sampler = test.Sampler(model, num_steps, **args)
        self.name = f"flowreg_{num_steps}step" + ("" if num_steps == 1 else "s")

    def __call__(self, ed, es):
        self.model.eval()
        f, m = self._tensors(ed, es)
        torch.manual_seed(self.seed)  # same noise for every volume's run, as the repo's test.py (seed 0)
        flow = self.sampler(f, m)[-1]  # intermediates[-1] = DDF after the last step
        return to_np(to_ours(flow))


# ==================================================================================================
# data stream (shared by the three trainers): our cache, our augmentation
# ==================================================================================================

class PairStream:
    """Endless stream of augmented (fixed, moving) batches from the TRAIN patients' ED/ES frames.

    fixed = ED, moving = ES (the evaluation direction); both_directions=True also draws (ES, ED).
    Epoch-wise shuffling (no replacement within a pass over the patients), same flip/rot90 for the pair
    (train_voxelmorph.augment), no other preprocessing: the cache is already on the benchmark grid."""

    def __init__(self, cache, pids, seed=0, batch_size=1, both_directions=False):
        self.imgs = {}
        for p in pids:
            d = cache.load(p)
            self.imgs[p] = (d["ed_img"], d["es_img"])
        self.pids = list(pids)
        self.bs, self.both = batch_size, both_directions
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.RandomState(seed)
        self.queue = []

    def _one(self):
        if not self.queue:
            self.queue = list(self.rng.permutation(len(self.pids)))
        p = self.pids[self.queue.pop()]
        ed, es = self.imgs[p]
        fixed, moving = (ed, es) if not (self.both and self.rng.rand() < 0.5) else (es, ed)
        from train_voxelmorph import augment
        return augment(self.rng, fixed, moving)

    def next(self, device):
        fs, ms = zip(*[self._one() for _ in range(self.bs)])
        f = torch.from_numpy(np.stack(fs))[:, None].to(device)
        m = torch.from_numpy(np.stack(ms))[:, None].to(device)
        return f, m
