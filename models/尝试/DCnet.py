import torch
from torch import nn
import torch.nn.functional as F


def convblock(in_, out_, ks, st, pad):
    return nn.Sequential(
        nn.Conv2d(in_, out_, ks, st, pad),
        nn.BatchNorm2d(out_),
        nn.ReLU(inplace=True)
    )

class STN(nn.Module):
    def __init__(self, in_ch, mode='low'):
        super(STN, self).__init__()
        self.mode = mode
        self.down_block_1 = nn.Sequential(
            convblock(in_ch, in_ch//2, 3, 2, 1),
            convblock(in_ch//2, in_ch//2, 1, 1, 0)
        )
        self.fuse = convblock(in_ch*2,in_ch,1,1,0)
        if mode =='low':
            self.down_block_2 = nn.Sequential(
                convblock(in_ch // 2, in_ch // 4, 3, 2, 1),
                convblock(in_ch // 4, in_ch // 4, 1, 1, 0)
            )
            self.down_block_3 = nn.Sequential(
                convblock(in_ch//4, in_ch//8, 3, 2, 1),
                convblock(in_ch//8, in_ch//8, 1, 1, 0),
            )
            self.deta = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_ch//8, 6, 1, 1, 0)
            )
            # Start with identity transformation
            self.deta[-1].weight.data.normal_(mean=0.0, std=5e-4)
            self.deta[-1].bias.data.zero_()
            self.affine_matrix = None
            self.wrap_grid = None
        elif mode =='high':
            self.down_block_2 = nn.Sequential(
                convblock(in_ch // 2, in_ch // 4, 3, 1, 1),
            )
            self.down_block_3 = nn.Sequential(
                convblock(in_ch // 4, in_ch // 8, 3, 2, 1),
            )
            self.deta = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_ch//8,6,1,1,0)
            )
            # Start with identity transformation
            self.deta[-1].weight.data.normal_(mean=0.0, std=5e-4)
            self.deta[-1].bias.data.zero_()
            self.affine_matrix = None
            self.wrap_grid = None

    def forward(self, x):
        rgb = x[0]
        t = x[1]
        in_ = torch.cat([rgb,t],dim=1)
        size = in_.shape[2:]
        n1 = self.down_block_1(in_)
        if self.mode=="low":
            n2 = self.down_block_2(n1)
            identity_theta = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float).requires_grad_(False)
            if in_.is_cuda:
                identity_theta = identity_theta.cuda()
            n3 = self.down_block_3(n2)
            deta = self.deta(n3)
            bsize = deta.shape[0]
            self.affine_matrix = deta.view(bsize, -1) + identity_theta.unsqueeze(0).repeat(bsize, 1)
            self.wrap_grid = F.affine_grid(self.affine_matrix.view(-1, 2, 3), in_.size(), align_corners=True).permute(0, 3,1,2)
            wrap_x = F.grid_sample(rgb, self.wrap_grid.permute(0, 2, 3, 1), mode='bilinear', padding_mode='zeros', align_corners=True)
            fuse = self.fuse(torch.cat([wrap_x,t],dim=1))
            return fuse
        elif self.mode=="high":
            identity_theta = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float).requires_grad_(False)
            if in_.is_cuda:
                identity_theta = identity_theta.cuda()
            n2 = self.down_block_2(n1)
            n3 = self.down_block_3(n2)
            deta = self.deta(n3)
            bsize = deta.shape[0]
            self.affine_matrix = deta.view(bsize,-1) + identity_theta.unsqueeze(0).repeat(bsize, 1)
            self.wrap_grid = F.affine_grid(self.affine_matrix.view(-1, 2, 3), in_.size(),align_corners=True).permute(0, 3, 1, 2)
            wrap_x = F.grid_sample(rgb, self.wrap_grid.permute(0, 2, 3, 1), mode='bilinear', padding_mode='zeros', align_corners=True)
            fuse = self.fuse(torch.cat([wrap_x, t], dim=1))
            return fuse


if __name__ == "__main__":
    rgb = torch.rand(2, 3, 352, 352)
    t = rgb