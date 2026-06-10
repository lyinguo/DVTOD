import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

# from model.MobileNetV2 import mobilenet_v2
from torch.hub import load_state_dict_from_url
from torch.nn import Parameter

from torch import nn
import torch

# try:
#     from torchvision.models.utils import load_state_dict_from_url  # torchvision 0.4+
# except ModuleNotFoundError:
#     try:
#         from torch.hub import load_state_dict_from_url  # torch 1.x
#     except ModuleNotFoundError:
#         from torch.utils.model_zoo import load_url as load_state_dict_from_url  # torch 0.4.1
from models.common import MAM2

model_urls = {
    'mobilenet_v2': 'https://download.pytorch.org/models/mobilenet_v2-b0353104.pth',
}


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1, dilation=1):
        padding = (kernel_size - 1) // 2
        if dilation != 1:
            padding = dilation
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, dilation=dilation,
                      bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True)
        )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, dilation=1):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))
        layers.extend([
            # dw
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, dilation=dilation),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, pretrained=None, num_classes=1000, width_mult=1.0):
        super(MobileNetV2, self).__init__()
        block = InvertedResidual
        input_channel = 32
        last_channel = 1280
        inverted_residual_setting = [
            # t, c, n, s, d
            [1, 16, 1, 1, 1], # conv1 112*112*16
            [6, 24, 2, 2, 1], # conv2 56*56*24
            [6, 32, 3, 2, 1], # conv3 28*28*32
            [6, 64, 4, 2, 1],
            [6, 96, 3, 1, 1], # conv4 14*14*96
            [6, 160, 3, 2, 1],
            [6, 320, 1, 1, 1], # conv5 7*7*320
        ]

        # building first layer
        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * max(1.0, width_mult))
        features = [ConvBNReLU(3, input_channel, stride=2)]
        # building inverted residual blocks
        for t, c, n, s, d in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                dilation = d if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t, dilation=d))
                input_channel = output_channel
        # building last several layers
        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1))
        # make it nn.Sequential
        self.features = nn.Sequential(*features)

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        res = []
        for idx, m in enumerate(self.features):
            x = m(x)
            if idx in [1, 3, 6, 13, 17]:
                res.append(x)
        return res


def mobilenet_v2(pretrained=True, progress=True, **kwargs):
    model = MobileNetV2(**kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls['mobilenet_v2'],
                                              progress=progress)
        print("loading imagenet pretrained mobilenetv2")
        model.load_state_dict(state_dict, strict=False)
        print("loaded imagenet pretrained mobilenetv2")
    return model


class convbnrelu(nn.Module):
    def __init__(self, in_channel, out_channel, k=3, s=1, p=1, g=1, d=1, bias=False, bn=True, relu=True):
        super(convbnrelu, self).__init__()
        conv = [nn.Conv2d(in_channel, out_channel, k, s, p, dilation=d, groups=g, bias=bias)]
        if bn:
            conv.append(nn.BatchNorm2d(out_channel))
        if relu:
            conv.append(nn.PReLU(out_channel))
        self.conv = nn.Sequential(*conv)

    def forward(self, x):
        return self.conv(x)


class DSConv3x3(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, dilation=1, relu=True):
        super(DSConv3x3, self).__init__()
        self.conv = nn.Sequential(
            convbnrelu(in_channel, in_channel, k=3, s=stride, p=dilation, d=dilation, g=in_channel),
            convbnrelu(in_channel, out_channel, k=1, s=1, p=0, relu=relu)
        )

    def forward(self, x):
        return self.conv(x)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=4):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)


# Channel-wise Correlation
class CCorrM(nn.Module):
    def __init__(self, all_channel=24, all_dim=128):
        super(CCorrM, self).__init__()
        self.linear_e = nn.Linear(all_channel, all_channel, bias=False) #weight
        self.channel = all_channel
        self.dim = all_dim * all_dim
        self.conv1 = DSConv3x3(all_channel, all_channel, stride=1)
        self.conv2 = DSConv3x3(all_channel, all_channel, stride=1)

    def forward(self, exemplar, query):  # exemplar: f1, query: f2
        fea_size = query.size()[2:]
        exemplar = F.interpolate(exemplar, size=fea_size, mode="bilinear", align_corners=True)
        all_dim = fea_size[0] * fea_size[1]
        exemplar_flat = exemplar.view(-1, self.channel, all_dim)  # N,C1,H,W -> N,C1,H*W
        query_flat = query.view(-1, self.channel, all_dim)  # N,C2,H,W -> N,C2,H*W
        exemplar_t = torch.transpose(exemplar_flat, 1, 2).contiguous()  # batchsize x dim x num, N,H*W,C1
        exemplar_corr = self.linear_e(exemplar_t)  # batchsize x dim x num, N,H*W,C1
        A = torch.bmm(query_flat, exemplar_corr)  # ChannelCorrelation: N,C2,H*W x N,H*W,C1 = N,C2,C1

        A1 = F.softmax(A.clone(), dim=2)  # N,C2,C1. dim=2 is row-wise norm. Sr
        B = F.softmax(torch.transpose(A, 1, 2), dim=2)  # N,C1,C2 column-wise norm. Sc
        query_att = torch.bmm(A1, exemplar_flat).contiguous()  # N,C2,C1 X N,C1,H*W = N,C2,H*W
        exemplar_att = torch.bmm(B, query_flat).contiguous()  # N,C1,C2 X N,C2,H*W = N,C1,H*W

        exemplar_att = exemplar_att.view(-1, self.channel, fea_size[0], fea_size[1])  # N,C1,H*W -> N,C1,H,W
        exemplar_out = self.conv1(exemplar_att + exemplar)

        query_att = query_att.view(-1, self.channel, fea_size[0], fea_size[1])  # N,C2,H*W -> N,C2,H,W
        query_out = self.conv1(query_att + query)

        return exemplar_out, query_out


# Edge-based Enhancement Unit (EEU)
class EEU(nn.Module):
    def __init__(self, in_channel):
        super(EEU, self).__init__()
        self.avg_pool = nn.AvgPool2d((3, 3), stride=1, padding=1)
        self.conv_1 = nn.Conv2d(in_channel, in_channel, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(in_channel)
        self.sigmoid = nn.Sigmoid()
        self.PReLU = nn.PReLU(in_channel)

    def forward(self, x):
        edge = x - self.avg_pool(x)  # Xi=X-Avgpool(X)
        weight = self.sigmoid(self.bn1(self.conv_1(edge)))
        out = weight * x + x
        return self.PReLU(edge), out


# Edge Self-Alignment Module (ESAM)
class ESAM(nn.Module):
    def __init__(self, channel1=16, channel2=24):
        super(ESAM, self).__init__()

        self.smooth1 = DSConv3x3(channel1, channel2, stride=1, dilation=1)  # 16channel-> 24channel

        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.smooth2 = DSConv3x3(channel2, channel2, stride=1, dilation=1)  # 24channel-> 24channel

        self.eeu1 = EEU(channel2)
        self.eeu2 = EEU(channel2)
        self.ChannelCorrelation = CCorrM(channel2, 128)

    def forward(self, x1, x2):  # x1 16*144*14; x2 24*72*72

        x1_1 = self.smooth1(x1)
        edge1, x1_2 = self.eeu1(x1_1)

        x2_1 = self.smooth2(self.upsample2(x2))
        edge2, x2_2 = self.eeu2(x2_1)

        # Channel-wise Correlation
        x1_out, x2_out = self.ChannelCorrelation(x1_2, x2_2)

        return edge1, edge2, torch.cat([x1_out, x2_out], 1)  # (24*2)*144*144


# Dynamic Semantic Matching Module (DSMM)
class DSMM(nn.Module):
    def __init__(self, in_channel):
        super(DSMM, self).__init__()
        self.fuse4 = convbnrelu(in_channel, in_channel, k=1, s=1, p=0, relu=True)
        self.smooth4 = DSConv3x3(in_channel, in_channel, stride=1, dilation=1)  # 96channel-> 96channel
        self.fuse3 = convbnrelu(in_channel, in_channel, k=1, s=1, p=0, relu=True)
        self.smooth3 = DSConv3x3(in_channel, in_channel, stride=1, dilation=1)  # 32channel-> 96channel
        self.pool = nn.AdaptiveAvgPool2d(5)
        self.mam = MAM2(in_channel)
    def forward(self, x3, x4):  # x4:96*18*18 k4:96*5*5; x3:32*36*36 k3:32*5*5
        k4 = self.pool(x3)  # 96*5*5
        k3 = self.pool(x4)  # 32*5*5
        B4, C4, H4, W4 = k4.size()
        B3, C3, H3, W3 = k3.size()

        x_B4, x_C4, x_H4, x_W4 = x4.size()  # 8*96*18*18
        x_B3, x_C3, x_H3, x_W3 = x3.size()  # 8*32*36*36

        x4_new = x4.clone()
        x3_new = x3.clone()
        for i in range(1, B4):
            kernel4 = k4[i, :, :, :]
            kernel3 = k3[i, :, :, :]
            kernel4 = kernel4.view(C4, 1, H4, W4)
            kernel3 = kernel3.view(C3, 1, H3, W3)
            # DDconv
            x4_r1 = F.conv2d(x4[i, :, :, :].view(1, C4, x_H4, x_W4), kernel4, stride=1, padding=2, dilation=1,
                             groups=C4)
            x4_r2 = F.conv2d(x4[i, :, :, :].view(1, C4, x_H4, x_W4), kernel4, stride=1, padding=4, dilation=2,
                             groups=C4)
            x4_r3 = F.conv2d(x4[i, :, :, :].view(1, C4, x_H4, x_W4), kernel4, stride=1, padding=6, dilation=3,
                             groups=C4)
            x4_new[i, :, :, :] = x4_r1 + x4_r2 + x4_r3

            # DDconv
            x3_r1 = F.conv2d(x3[i, :, :, :].view(1, C3, x_H3, x_W3), kernel3, stride=1, padding=2, dilation=1,
                             groups=C3)
            x3_r2 = F.conv2d(x3[i, :, :, :].view(1, C3, x_H3, x_W3), kernel3, stride=1, padding=4, dilation=2,
                             groups=C3)
            x3_r3 = F.conv2d(x3[i, :, :, :].view(1, C3, x_H3, x_W3), kernel3, stride=1, padding=6, dilation=3,
                             groups=C3)
            x3_new[i, :, :, :] = x3_r1 + x3_r2 + x3_r3
        # Pconv
        x4_all = self.fuse4(x4_new)
        x4_smooth = self.smooth4(x4_all)
        # Pconv
        x3_all = self.fuse3(x3_new)
        x3_smooth = self.smooth3(x3_all)
        x = [x3_smooth,x4_smooth]
        # Channel-wise Correlation
        final = self.mam(x)

        return final  # (96*2)*32*32


model = DSMM(64)
x = torch.randn(4,64,80,80)
y = torch.randn(4,64,80,80)
x = x.to('cuda:0')
y = y.to('cuda:0')
model.to('cuda')
print(model(x,y))