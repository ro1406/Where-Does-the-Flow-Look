"""Minimal PyTorch VoxelMorph (Balakrishnan et al. 2019): 3D U-Net + spatial transformer.

vxm-1 style features: encoder [16,32,32,32] (stride-2 convs), decoder [32,32,32,32] with skips,
then [32,16,16] at full resolution. Output: displacement (N,3,Z,H,W), channels (dx,dy,dz) in
voxels, used as warped_moving(x) = moving(x + u(x)). Fixed = ED, moving = ES at test time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.LeakyReLU(0.2))


class VoxelMorph(nn.Module):
    def __init__(self, enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), extra=(32, 16, 16)):
        super().__init__()
        self.down = nn.ModuleList()
        c = 2
        enc_ch = []
        for f in enc:
            self.down.append(nn.Sequential(nn.Conv3d(c, f, 3, stride=2, padding=1), nn.LeakyReLU(0.2)))
            enc_ch.append(f)
            c = f
        skip_ch = list(reversed([2] + enc_ch[:-1]))  # coarse -> fine
        self.up = nn.ModuleList()
        for i, f in enumerate(dec):
            self.up.append(_block(c + skip_ch[i], f))
            c = f
        ins = (c,) + tuple(extra[:-1])
        self.extra = nn.Sequential(*[_block(ci, co) for ci, co in zip(ins, extra)])
        self.flow = nn.Conv3d(extra[-1], 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, 0, 1e-5)
        nn.init.zeros_(self.flow.bias)

    def forward(self, fixed, moving):
        x = torch.cat([fixed, moving], 1)
        skips = [x]
        for d in self.down:
            x = d(x)
            skips.append(x)
        skips.pop()  # deepest feature is x itself
        for u in self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = u(torch.cat([x, skips.pop()], 1))
        return self.flow(self.extra(x))
