###################### unet #########################
import torch
from torch import nn
import torch.nn.functional as F

enc_nf = [16, 32, 32, 32]
dec_nf = [32, 32, 32, 32, 16, 16]
class U_Network(nn.Module):
    def __init__(self, dim, enc_nf, dec_nf, bn=None):
        super(U_Network, self).__init__()
        self.bn = bn                                               # bn标准化
        self.dim = dim                                             # 特征图
        self.enc_nf = enc_nf                                       # encoding
        self.vm2 = len(dec_nf) == 7
        # Encoder部分
        # input的尺寸    （Batchsize，in_channel,z,y,x）(batchsize, 1, 160, 192, 160)
        # output的尺寸   （Batchsize，out_channel,z_o,y_o,x_o）(batchsize, 16, z_o,y_o,x_o)
        self.enc = nn.ModuleList()
        for i in range(len(enc_nf)):
            if i == 0:
            # encoding部分每一层会进行下采样，图像尺寸会变为上一层的一半2
            # 第一层将moving和fixed拼接，1通道变2通道  Conv3d(2, 16, kernel_size=(3, 3, 3)) 尺寸：160, 192, 160
                prev_nf = 2
                self.enc.append(self.conv_block(dim, prev_nf, enc_nf[i], 3, 1, batchnorm=bn))
            else:
            # 第二层 Conv3d(16, 32, kernel_size=(3, 3, 3))   尺寸：80, 96, 80
            # 第三层 Conv3d(32, 32, kernel_size=(3, 3, 3))   尺寸：40, 48, 40
            # 第四层 Conv3d(32, 32, kernel_size=(3, 3, 3))   尺寸：20, 24, 20
            # 第五层 Conv3d(32, 32, kernel_size=(3, 3, 3))   尺寸：10, 12, 10
                prev_nf = enc_nf[i - 1]
                self.enc.append(self.conv_block(dim, prev_nf, enc_nf[i], 3, 2, batchnorm=bn))
        self.enc.append(self.conv_block(dim, enc_nf[-1], enc_nf[-1], 3, 2, batchnorm=bn))
        # Decoder函数
        self.dec = nn.ModuleList()
        self.dec.append(self.conv_block(dim, enc_nf[-1], dec_nf[0], batchnorm=bn))   # 1
        self.dec.append(self.conv_block(dim, dec_nf[0] * 2, dec_nf[1], batchnorm=bn)) # 2
        self.dec.append(self.conv_block(dim, dec_nf[1] * 2, dec_nf[2], batchnorm=bn)) # 3
        self.dec.append(self.conv_block(dim, dec_nf[2] * 2, dec_nf[3], batchnorm=bn))# 4
        self.dec.append(self.conv_block(dim, dec_nf[3] + enc_nf[0], dec_nf[4], batchnorm=bn)) # 5
        if self.vm2:
            self.vm2_conv = self.conv_block(dim, dec_nf[4], dec_nf[5], batchnorm=bn) # 6
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, src, tgt):  # input_moving, input_fixed
        x = torch.cat([src, tgt], dim=1)  # 合并input_moving, input_fixed (1,2,160,192,160)
        # 编码部分
        x_enc = [x]
        for i, l in enumerate(self.enc):  # enc = [16, 32, 32, 32]
            x = l(x_enc[-1])
            print(i, x.shape)
            x_enc.append(x)  # 经过4层的encoding
        y = x_enc[-1]
        # 解码部分，每一层会进行拼接和上采样
        for i in range(3):
            # 卷积
            y = self.dec[i](y)
            # 上采样
            y = self.upsample(y)
            # 拼接
            y = torch.cat([y, x_enc[-(i + 2)]], dim=1)
        y = self.dec[3](y)
        y = self.upsample(y)
        y = torch.cat([y, x_enc[1]], dim=1)
        y = self.dec[4](y)
        if self.vm2:
            y = self.vm2_conv(y)
        self.flow = conv_fn(dec_nf[-1], dim, kernel_size=3, padding=1)
        flow = self.flow(y)
        if self.bn:
            flow = self.batch_norm(flow)
        return flow


class SpatialTransformer(nn.Module):
    def __init__(self, size, mode='bilinear'):
        super(SpatialTransformer, self).__init__()
        vectors = [torch.arange(0, s) for s in size] #(160, 192, 160)
        # 创建一个三维的张量
        # vectors = [[0,1,2,...,160]
        #            [0,1,2,...,192]
        #            [0,1,2,...,160]]

        grids = torch.meshgrid(vectors) # 生成网格(坐标)，一个元组，包含三个张量，
        # 以便获取图像对应位置的坐标，这三个张量分别是三个坐标轴，刚好对应我们熟悉的x，y，z轴的坐标定位。
        grid = torch.stack(grids)  #  [C D H W] (3, 160, 192, 160) 扩张成一个三维张量
        grid = torch.unsqueeze(grid, 0)  # 增加batchsize维度 (1, 3, 160, 192, 160)

        grid = grid.type(torch.FloatTensor) # 将网格数据变换为浮点型
        self.register_buffer('grid', grid)  # 将grid写入内存且不随优化器优化而改变

        self.mode = mode

    def forward(self, src, flow):
        new_locs = self.grid + flow # 网格加上一个位移（网格加上形变场）
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
            # 标准化为[-1,1]

        if len(shape) == 2:
            # 二维情况
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]

        return F.grid_sample(src, new_locs, mode=self.mode)