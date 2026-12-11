from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        if mid_channels is None:
            mid_channels = out_channels
        super(DoubleConv, self).__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class Down(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__(
            nn.MaxPool2d(2, stride=2),
            DoubleConv(in_channels, out_channels)
        )


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # [N, C, H, W]
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        # padding_left, padding_right, padding_top, padding_bottom
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


class OutConv(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__(
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )


class new_Spatial_Att_Bridge(nn.Module):
    """
    共享空间注意力：为多尺度输入特征生成共享参数的空间注意力权重

    核心设计：
        - 共享卷积核：所有尺度特征共用一个 7×7 膨胀卷积，减少参数量，保证注意力模式一致性
        - 自适应加权池化：可学习参数 a/b 平衡平均池化（全局统计）与最大池化（局部峰值）特征
        - 膨胀卷积增强：dilation=3 扩大感受野，精准捕捉大范围空间依赖
        - Sigmoid 激活：生成 0~1 空间权重，自适应强化关键区域
        - 灵活输入：支持任意数量的尺度特征（*features）
    """

    def __init__(self):
        super().__init__()
        self.shared_conv2d = nn.Sequential(
            nn.Conv2d(1, 1, 7, stride=1, padding=9, dilation=3),
            nn.Sigmoid()
        )
        self.a = nn.Parameter(torch.tensor(1.0))  # 可训练的标量 a
        self.b = nn.Parameter(torch.tensor(1.0))  # 可训练的标量 b

    def forward(self, *features):
        """
        支持任意数量的尺度特征输入
        Args:
            *features: 任意数量的特征图 [B, C, H, W]
        Returns:
            tuple: 对应数量的空间注意力权重图
        """
        att_list = []
        for t in features:
            avg_out = torch.mean(t, dim=1, keepdim=True)
            max_out, _ = torch.max(t, dim=1, keepdim=True)
            att = self.a * avg_out + self.b * max_out
            att = self.shared_conv2d(att)
            att_list.append(att)
        return tuple(att_list)


class SASAM_Bridge(nn.Module):
    """
    共享自适应空间注意力模块（SASAM）核心载体

    功能：集成共享空间注意力，对多尺度特征进行注意力加权 + 残差融合

    核心设计：
        - 多尺度同步增强：同时处理任意数量不同尺度的特征，适配多尺度架构
        - 注意力加权：空间权重与原特征逐元素相乘，强化关键区域
        - 残差连接：保留原始特征信息，缓解过度注意力导致的特征失真
        - 灵活输入：支持任意数量的尺度特征（*features）
    """

    def __init__(self):
        super().__init__()
        self.satt = new_Spatial_Att_Bridge()

    def forward(self, *features):
        """
        Args:
            *features: 任意数量的特征图 [B, C, H, W]
        Returns:
            tuple: 加权后的特征图，数量与输入一致
        """
        residuals = list(features)
        att_weights = self.satt(*features)
        out = []
        for feat, att, res in zip(features, att_weights, residuals):
            out.append(att * feat + res)
        return tuple(out)


import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialAttentionModule(nn.Module):
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        return out * x


class PPA(nn.Module):
    def __init__(self, in_features, filters) -> None:
         super().__init__()

         self.skip = conv_block(in_features=in_features,
                                out_features=filters,
                                kernel_size=(1, 1),
                                padding=(0, 0),
                                norm_type='bn',
                                activation=False)
         self.c1 = conv_block(in_features=in_features,
                                out_features=filters,
                                kernel_size=(3, 3),
                                padding=(1, 1),
                                norm_type='bn',
                                activation=True)
         self.c2 = conv_block(in_features=filters,
                                out_features=filters,
                                kernel_size=(3, 3),
                                padding=(1, 1),
                                norm_type='bn',
                                activation=True)
         self.c3 = conv_block(in_features=filters,
                                out_features=filters,
                                kernel_size=(3, 3),
                                padding=(1, 1),
                                norm_type='bn',
                                activation=True)
         self.sa = SpatialAttentionModule()
         self.cn = ECA(filters)
         self.lga2 = LocalGlobalAttention(filters, 2)
         self.lga4 = LocalGlobalAttention(filters, 4)

         self.bn1 = nn.BatchNorm2d(filters)
         self.drop = nn.Dropout2d(0.1)
         self.relu = nn.ReLU()

         self.gelu = nn.GELU()

    def forward(self, x):
        x_skip = self.skip(x)
        x_lga2 = self.lga2(x_skip)
        x_lga4 = self.lga4(x_skip)
        x1 = self.c1(x)
        x2 = self.c2(x1)
        x3 = self.c3(x2)
        x = x1 + x2 + x3 + x_skip + x_lga2 + x_lga4
        x = self.cn(x)
        x = self.sa(x)
        x = self.drop(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x

class DASI(nn.Module):
    def __init__(self, in_features, out_features) -> None:
         super().__init__()
         self.bag = Bag()
         self.tail_conv = nn.Sequential(
             conv_block(in_features=out_features,
                        out_features=out_features,
                        kernel_size=(1, 1),
                        padding=(0, 0),
                        norm_type=None,
                        activation=False)
         )
         self.conv = nn.Sequential(
             conv_block(in_features = out_features // 2,
                        out_features = out_features // 4,
                        kernel_size=(1, 1),
                        padding=(0, 0),
                        norm_type=None,
                        activation=False)
         )
         self.bns = nn.BatchNorm2d(out_features)

         self.skips = conv_block(in_features=in_features,
                                                out_features=out_features,
                                                kernel_size=(1, 1),
                                                padding=(0, 0),
                                                norm_type=None,
                                                activation=False)
         self.skips_2 = conv_block(in_features=in_features * 2,
                                 out_features=out_features,
                                 kernel_size=(1, 1),
                                 padding=(0, 0),
                                 norm_type=None,
                                 activation=False)
         self.skips_3 = nn.Conv2d(in_features//2, out_features,
                                  kernel_size=3, stride=2, dilation=2, padding=2)
         # self.skips_3 = nn.Conv2d(in_features//2, out_features,
         #                          kernel_size=3, stride=2, dilation=1, padding=1)
         self.relu = nn.ReLU()

         self.gelu = nn.GELU()
    def forward(self, x, x_low, x_high):
        if x_high != None:
            x_high = self.skips_3(x_high)
            x_high = torch.chunk(x_high, 4, dim=1)
        if x_low != None:
            x_low = self.skips_2(x_low)
            x_low = F.interpolate(x_low, size=[x.size(2), x.size(3)], mode='bilinear', align_corners=True)
            x_low = torch.chunk(x_low, 4, dim=1)
        x_skip = self.skips(x)
        x = self.skips(x)
        x = torch.chunk(x, 4, dim=1)
        if x_high == None:
            x0 = self.conv(torch.cat((x[0], x_low[0]), dim=1))
            x1 = self.conv(torch.cat((x[1], x_low[1]), dim=1))
            x2 = self.conv(torch.cat((x[2], x_low[2]), dim=1))
            x3 = self.conv(torch.cat((x[3], x_low[3]), dim=1))
        elif x_low == None:
            x0 = self.conv(torch.cat((x[0], x_high[0]), dim=1))
            x1 = self.conv(torch.cat((x[0], x_high[1]), dim=1))
            x2 = self.conv(torch.cat((x[0], x_high[2]), dim=1))
            x3 = self.conv(torch.cat((x[0], x_high[3]), dim=1))
        else:
            x0 = self.bag(x_low[0], x_high[0], x[0])
            x1 = self.bag(x_low[1], x_high[1], x[1])
            x2 = self.bag(x_low[2], x_high[2], x[2])
            x3 = self.bag(x_low[3], x_high[3], x[3])

        x = torch.cat((x0, x1, x2, x3), dim=1)
        x = self.tail_conv(x)
        x += x_skip
        x = self.bns(x)
        x = self.relu(x)

        return x

class LocalGlobalAttention(nn.Module):
    def __init__(self, output_dim, patch_size):
        super().__init__()
        self.output_dim = output_dim
        self.patch_size = patch_size
        self.mlp1 = nn.Linear(patch_size*patch_size, output_dim // 2)
        self.norm = nn.LayerNorm(output_dim // 2)
        self.mlp2 = nn.Linear(output_dim // 2, output_dim)
        self.conv = nn.Conv2d(output_dim, output_dim, kernel_size=1)
        self.prompt = torch.nn.parameter.Parameter(torch.randn(output_dim, requires_grad=True)) 
        self.top_down_transform = torch.nn.parameter.Parameter(torch.eye(output_dim), requires_grad=True)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape
        P = self.patch_size

        # Local branch
        local_patches = x.unfold(1, P, P).unfold(2, P, P)  # (B, H/P, W/P, P, P, C)
        local_patches = local_patches.reshape(B, -1, P*P, C)  # (B, H/P*W/P, P*P, C)
        local_patches = local_patches.mean(dim=-1)  # (B, H/P*W/P, P*P)

        local_patches = self.mlp1(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.norm(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.mlp2(local_patches)  # (B, H/P*W/P, output_dim)

        local_attention = F.softmax(local_patches, dim=-1)  # (B, H/P*W/P, output_dim)
        local_out = local_patches * local_attention # (B, H/P*W/P, output_dim)

        cos_sim = F.normalize(local_out, dim=-1) @ F.normalize(self.prompt[None, ..., None], dim=1)  # B, N, 1
        mask = cos_sim.clamp(0, 1)
        local_out = local_out * mask
        local_out = local_out @ self.top_down_transform

        # Restore shapes
        local_out = local_out.reshape(B, H // P, W // P, self.output_dim)  # (B, H/P, W/P, output_dim)
        local_out = local_out.permute(0, 3, 1, 2)
        local_out = F.interpolate(local_out, size=(H, W), mode='bilinear', align_corners=False)
        output = self.conv(local_out)

        return output

class Bag(nn.Module):
    def __init__(self):
        super(Bag, self).__init__()
    def forward(self, p, i, d):
        edge_att = torch.sigmoid(d)
        return edge_att * p + (1 - edge_att) * i


class ECA(nn.Module):
    def __init__(self,in_channel,gamma=2,b=1):
        super(ECA, self).__init__()
        k=int(abs((math.log(in_channel,2)+b)/gamma))
        kernel_size=k if k % 2 else k+1
        padding=kernel_size//2
        self.pool=nn.AdaptiveAvgPool2d(output_size=1)
        self.conv=nn.Sequential(
            nn.Conv1d(in_channels=1,out_channels=1,kernel_size=kernel_size,padding=padding,bias=False),
            nn.Sigmoid()
        )

    def forward(self,x):
        out=self.pool(x)
        out=out.view(x.size(0),1,x.size(1))
        out=self.conv(out)
        out=out.view(x.size(0),x.size(1),1,1)
        return out*x


class conv_block(nn.Module):
    def __init__(self,
                 in_features,
                 out_features,
                 kernel_size=(3, 3),
                 stride=(1, 1),
                 padding=(1, 1),
                 dilation=(1, 1),
                 norm_type='bn',
                 activation=True,
                 use_bias=True,
                 groups = 1
                 ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_features,
                              out_channels=out_features,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding,
                              dilation=dilation,
                              bias=use_bias,
                              groups = groups)

        self.norm_type = norm_type
        self.act = activation

        if self.norm_type == 'gn':
            self.norm = nn.GroupNorm(32 if out_features >= 32 else out_features, out_features)
        if self.norm_type == 'bn':
            self.norm = nn.BatchNorm2d(out_features)
        if self.act:
            # self.relu = nn.GELU()
            self.relu = nn.ReLU(inplace=False)


    def forward(self, x):
        x = self.conv(x)
        if self.norm_type is not None:
            x = self.norm(x)
        if self.act:
            x = self.relu(x)
        return x


class MDCR(nn.Module):
    def __init__(self, in_features, out_features, norm_type='bn', activation=True, rate=[1, 6, 12, 18]):
        super().__init__()

        self.block1 = conv_block(
            in_features=in_features//4,
            out_features=out_features//4,
            padding=rate[0],
            dilation=rate[0],
            norm_type=norm_type,
            activation=activation,
            groups = 128
            )
        self.block2 = conv_block(
            in_features=in_features//4,
            out_features=out_features//4,
            padding=rate[1],
            dilation=rate[1],
            norm_type=norm_type,
            activation=activation,
            groups=128
            )
        self.block3 = conv_block(
            in_features=in_features//4,
            out_features=out_features//4,
            padding=rate[2],
            dilation=rate[2],
            norm_type=norm_type,
            activation=activation,
            groups=128
            )
        self.block4 = conv_block(
            in_features=in_features//4,
            out_features=out_features//4,
            padding=rate[3],
            dilation=rate[3],
            norm_type=norm_type,
            activation=activation,
            groups=128
            )
        self.out_s = conv_block(
            in_features=4,
            out_features=4,
            kernel_size=(1, 1),
            padding=(0, 0),
            norm_type=norm_type,
            activation=activation,
        )
        self.out = conv_block(
            in_features=out_features,
            out_features=out_features,
            kernel_size=(1, 1),
            padding=(0, 0),
            norm_type=norm_type,
            activation=activation,
            )

    def forward(self, x):
        split_tensors = []
        x = torch.chunk(x, 4, dim=1)
        x1 = self.block1(x[0])
        x2 = self.block2(x[1])
        x3 = self.block3(x[2])
        x4 = self.block4(x[3])
        for channel in range(x1.size(1)):
            channel_tensors = [tensor[:, channel:channel + 1, :, :] for tensor in [x1, x2, x3, x4]]
            concatenated_channel = self.out_s(torch.cat(channel_tensors, dim=1))  # 拼接在 batch_size 维度上
            split_tensors.append(concatenated_channel)
        x = torch.cat(split_tensors, dim=1)
        x = self.out(x)
        return x

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MEEM(nn.Module):
    def __init__(self, in_dim, hidden_dim, width, norm=LayerNorm2d, act=nn.GELU):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.width = width
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )

        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

        self.mid_conv = nn.ModuleList()
        self.edge_enhance = nn.ModuleList()
        for i in range(width - 1):
            self.mid_conv.append(nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
                norm(hidden_dim),
                nn.Sigmoid()
            ))
            self.edge_enhance.append(EdgeEnhancer(hidden_dim, norm, act))

        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * width, in_dim, 1, bias=False),
            norm(in_dim),
            act()
        )

    def forward(self, x):
        mid = self.in_conv(x)

        out = mid
        # print(out.shape)

        for i in range(self.width - 1):
            mid = self.pool(mid)
            mid = self.mid_conv[i](mid)

            out = torch.cat([out, self.edge_enhance[i](mid)], dim=1)

        out = self.out_conv(out)

        return out


class EdgeEnhancer(nn.Module):
    def __init__(self, in_dim, norm, act):
        super().__init__()
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, 1, bias=False),
            norm(in_dim),
            nn.Sigmoid()
        )
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

    def forward(self, x):
        edge = self.pool(x)
        edge = x - edge
        edge = self.out_conv(edge)
        return x + edge


class DetailEnhancement(nn.Module):
    def __init__(self, img_dim, feature_dim, norm, act):
        super().__init__()
        self.img_in_conv = nn.Sequential(
            nn.Conv2d(img_dim, img_dim, 3, padding=1, bias=False),
            norm(img_dim),
            act()
        )
        self.img_er = MEEM(img_dim, img_dim // 2, 4, norm, act)

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(feature_dim + img_dim, img_dim, 3, padding=1, bias=False),
            norm(img_dim),
            act(),
        )


        self.feature_upsample = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1, bias=False),
            norm(feature_dim),
            act(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1, bias=False),
            norm(feature_dim),
            act(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1, bias=False),
            norm(feature_dim),
            act(),
        )

    def forward(self, img, feature, b_feature):
        feature = torch.cat([feature, b_feature], dim=1)
        feature = self.feature_upsample(feature)

        img_feature = self.img_in_conv(img)
        img_feature = self.img_er(img_feature) + img_feature

        out_feature = torch.cat([feature, img_feature], dim=1)
        out_feature = self.fusion_conv(out_feature)

        return out


class MLFusion(nn.Module):
    def __init__(self, norm, act):
        super().__init__()
        self.fusi_conv = nn.Sequential(
            nn.Conv2d(1024, 256, 1, bias=False),
            norm(256),
            act(),
        )

        self.attn_conv = nn.ModuleList()
        for i in range(4):
            self.attn_conv.append(nn.Sequential(
                nn.Conv2d(256, 256, 1, bias=False),
                norm(256),
                act(),
            ))

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, feature_list):
        fusi_feature = torch.cat(feature_list, dim=1).contiguous()
        fusi_feature = self.fusi_conv(fusi_feature)

        for i in range(4):
            x = feature_list[i]
            attn = self.attn_conv[i](x)
            attn = self.pool(attn)
            attn = self.sigmoid(attn)

            x = attn * x + x
            feature_list[i] = x

        return feature_list[0] + feature_list[1] + feature_list[2] + feature_list[3]


class ModifyPPM(nn.Module):
    def __init__(self, in_dim, reduction_dim, bins):
        super(ModifyPPM, self).__init__()
        self.features = []
        for bin in bins:
            self.features.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(bin),
                nn.Conv2d(in_dim, reduction_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(reduction_dim, reduction_dim, kernel_size=3, bias=False, groups=reduction_dim),
                nn.GELU()
            ))
        self.features = nn.ModuleList(self.features)
        self.local_conv = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1, bias=False, groups=in_dim),
            nn.GELU(),
        )

    def forward(self, x):
        x_size = x.size()
        out = [self.local_conv(x)]
        for f in self.features:
            out.append(F.interpolate(f(x), x_size[2:], mode='bilinear', align_corners=True))
        return torch.cat(out, 1)


class LMSA(nn.Module):
    def __init__(self, in_dim, hidden_dim, patch_num):
        super().__init__()
        self.down_project = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.mppm = ModifyPPM(hidden_dim, hidden_dim // 4, [3, 6, 9, 12])
        self.patch_num = patch_num
        self.up_project = nn.Linear(hidden_dim, in_dim)
        self.down_conv = nn.Sequential(nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
                                       nn.GELU())

    def forward(self, x):
        down_x = self.down_project(x)
        down_x = self.act(down_x)

        down_x = down_x.permute(0, 3, 1, 2).contiguous()
        down_x = self.mppm(down_x).contiguous()
        down_x = self.down_conv(down_x)
        down_x = down_x.permute(0, 2, 3, 1).contiguous()

        up_x = self.up_project(down_x)
        return x + up_x




# ---------- MSEF 辅助组件 -------------
class LayerNormalization(nn.Module):
    """适配CNN的层归一化：解决PyTorch原生LayerNorm默认通道最后格式的问题
    输入输出均为 (B, C, H, W) 格式，对应结构图中的 Layer Norm. 模块
    """
    def __init__(self, dim):
        super(LayerNormalization, self).__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # 通道优先 -> 通道最后，适配LayerNorm计算
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        # 通道最后 -> 通道优先，还原CNN标准格式
        return x.permute(0, 3, 1, 2)


class SEBlock(nn.Module):
    """改进版Squeeze-and-Excitation通道注意力模块
    核心改进：将原始SE的Sigmoid激活替换为Tanh，输出范围[-1,1]，支持特征增强+抑制
    对应结构图中的 GAP+ReLU+tanh 分支，输出注意力权重Z
    """
    def __init__(self, input_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
        # 全局平均池化：压缩空间维度，提取全局通道统计特征
        self.pool = nn.AdaptiveAvgPool2d(1)
        # 两个全连接层：通道维度压缩-扩张，学习通道间的依赖关系
        self.fc1 = nn.Linear(input_channels, input_channels // reduction_ratio)
        self.fc2 = nn.Linear(input_channels // reduction_ratio, input_channels)

    def forward(self, x):
        batch_size, num_channels, _, _ = x.size()
        # Squeeze阶段：(B,C,H,W) -> (B,C,1,1) -> (B,C)
        y = self.pool(x).reshape(batch_size, num_channels)
        # Excitation阶段：学习通道权重
        y = F.relu(self.fc1(y))
        # 核心改进：Tanh激活替代Sigmoid，输出[-1,1]
        y = torch.tanh(self.fc2(y))
        # 重塑为广播格式，用于后续逐元素相乘
        y = y.reshape(batch_size, num_channels, 1, 1)
        return x * y


class MSEFBlock(nn.Module):
    """Multi-stage Squeeze and Excite Fusion (MSEF) 核心模块
    双分支并行融合架构：空间局部特征(DWConv) + 全局通道特征(改进SE)
    输入输出维度完全一致，即插即用，对应上方完整结构图
    """
    def __init__(self, ch, reduction_ratio=16):
        super(MSEFBlock, self).__init__()
        # 前置层归一化：Pre-LN结构，训练更稳定
        self.layer_norm = LayerNormalization(ch)
        # 空间分支：3x3深度可分离卷积，提取单通道内的空间局部上下文
        self.depthwise_conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
        # 通道分支：改进版SE注意力，提取全局通道依赖
        self.se_attn = SEBlock(ch, reduction_ratio)

    def forward(self, x):
        # 前置归一化：统一特征分布
        x_norm = self.layer_norm(x)
        # 分支1：空间局部特征提取
        x1 = self.depthwise_conv(x_norm)
        # 分支2：全局通道注意力加权
        x2 = self.se_attn(x_norm)
        # 核心融合：逐元素相乘（哈达玛积），实现空间-通道自适应融合
        x_fused = x1 * x2
        # 残差连接：保证梯度流通，避免梯度消失
        x_out = x_fused + x
        return x_out


class SELayer(nn.Module):
    """
    通道注意力模块（Squeeze-and-Excitation, SE）
    功能：通过全局平均池化捕捉通道依赖，生成通道权重，筛选关键通道特征
    核心设计：
        - 挤压（Squeeze）：全局平均池化聚合空间信息，得到通道统计特征
        - 激励（Excitation）：MLP压缩-激活-恢复，生成通道注意力权重
        - 轻量化：仅含两个线性层，参数量少，计算效率高
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ScaleAwareModule(nn.Module):
    """
    尺度感知模块：多尺度膨胀卷积分支+自适应注意力融合
    功能：通过不同膨胀率的卷积捕捉多尺度空间依赖，用注意力加权融合最优尺度特征
    核心设计：
        - 多膨胀率分支：1/3/5膨胀率，覆盖从局部到全局的感受野
        - 分支内SE增强：每个分支后插入SE模块，强化分支内关键通道
        - 自适应注意力融合：基于分支特征总和生成注意力权重，动态平衡多尺度贡献
    """

    def __init__(self, channels, dilation_rates=(1, 3, 5), se_reduction=16):
        super().__init__()
        self.channels = channels
        self.dil_rates = dilation_rates  # 多尺度膨胀率（默认1、3、5）
        self.branches = nn.ModuleList()  # 多尺度分支容器

        # 构建多膨胀率分支
        for d in dilation_rates:
            branch = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=False),  # 膨胀卷积
                nn.BatchNorm2d(channels),  # 归一化
                nn.ReLU(inplace=True),  # 激活
                SELayer(channels, reduction=se_reduction),  # 通道注意力增强
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),  # 特征投影
                nn.BatchNorm2d(channels),  # 归一化
                nn.ReLU(inplace=True)  # 激活
            )
            self.branches.append(branch)

        # 注意力权重生成卷积（基于分支特征总和）
        self.attn_conv = nn.Conv2d(channels, len(dilation_rates), kernel_size=1, bias=True)

    def forward(self, x):
        # 多分支特征提取
        outs = []
        for br in self.branches:
            outs.append(br(x))  # 每个分支输出：[b, c, h, w]

        # 生成注意力权重：基于分支特征总和
        sum_feats = outs[0]
        for o in outs[1:]:
            sum_feats = sum_feats + o  # 分支特征求和：[b, c, h, w]
        logits = self.attn_conv(sum_feats)  # 投影为权重对数：[b, num_branches, h, w]
        attn = F.softmax(logits, dim=1)  # 归一化生成注意力权重

        # 注意力加权融合多尺度特征
        fused = 0
        for i, o in enumerate(outs):
            a = attn[:, i:i + 1, :, :]  # 第i个分支的注意力权重
            fused = fused + o * a  # 加权累加

        return fused, outs, attn  # 返回融合特征、分支特征、注意力权重


class SCPP(nn.Module):
    """
    尺度感知金字塔池化模块（Scale-aware Pyramid Pooling, SCPP）
    功能：融合局部特征、多尺度特征、全局特征，强化特征的多维度表达
    核心设计：
        - 三特征分支：局部特征（1×1卷积）、多尺度特征（ScaleAwareModule）、全局特征（全局池化+MLP）
        - 特征拼接融合：三分支特征沿通道维度拼接，经1×1卷积压缩，避免维度膨胀
        - 无下采样设计：保持输入输出空间尺寸一致，支持即插即用
    """

    def __init__(self, in_channels, out_channels=None, se_reduction=16, dilation_rates=(1, 3, 5)):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels  # 输出通道数（默认与输入一致）

        # 1. 局部特征提取分支（1×1卷积，强化局部细节）
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # 2. 多尺度特征提取分支（尺度感知模块）
        self.scale_module = ScaleAwareModule(in_channels, dilation_rates=dilation_rates, se_reduction=se_reduction)

        # 3. 全局特征聚合分支（全局池化+MLP，强化全局一致性）
        self.global_fc = nn.Sequential(
            nn.Linear(in_channels, in_channels, bias=True),
            nn.ReLU(inplace=True)
        )

        # 4. 三特征融合与输出投影（3C→out_channels）
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        前向传播：SCPP三特征融合流程
        Args:
            x: 输入特征，shape=[b, in_channels, h, w]
        Returns:
            增强后的特征，shape=[b, out_channels, h, w]（与输入空间尺寸一致）
        """
        B, C, H, W = x.shape

        # 1. 局部特征提取：[b, C, h, w]→[b, C, h, w]
        local_feat = self.conv1x1(x)

        # 2. 多尺度特征提取与注意力融合：[b, C, h, w]→[b, C, h, w]
        scale_fused, _, _ = self.scale_module(x)

        # 3. 全局特征聚合：[b, C, h, w]→[b, C, h, w]
        gap = F.adaptive_avg_pool2d(x, 1).view(B, C)  # 全局平均池化：[b, C]
        global_feat = self.global_fc(gap)  # MLP增强：[b, C]
        global_feat = global_feat.view(B, C, 1, 1).expand(-1, -1, H, W)  # 广播至空间尺寸

        # 4. 三特征拼接融合：[b, 3C, h, w]→[b, out_channels, h, w]
        cat_feat = torch.cat([scale_fused, local_feat, global_feat], dim=1)  # 通道拼接
        out = self.out_conv(cat_feat)  # 特征压缩与增强

        return out


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()

    def forward(self, x):#1 256 32 32

        batch_size, channels, height, width = x.size()
        x_ = x.clone()#1 256 32 32

        mean_values = torch.mean(x_, dim=(2,3), keepdim=True)

        max_values, _ = torch.max(x_, dim=2, keepdim=True)
        max_values, _ = torch.max(max_values, dim=3, keepdim=True)

        min_values, _ = torch.min(x_, dim=2, keepdim=True)
        min_values, _ = torch.min(min_values, dim=3, keepdim=True)
        var = torch.var(x_, dim=(-2, -1), keepdim=True)#1 1 1 1
        U_ij = (x_ - mean_values) ** 2#1 1 32 32

        q_ij = (U_ij / (max_values - min_values + 1e-8)) * var# 1 1 32 32

        q = torch.sigmoid(q_ij)

        return q * x

def convrelubn(in_channel, out_channel,kernel_size, dirate):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size, stride=1, padding=dirate,
                  dilation=dirate),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True)
    )

class DMSSP(nn.Module):
    def __init__(self, in_channels, out_channels, channel_split=[1, 1, 2]):
        super(DMSSP, self).__init__()

        self.split_ratio = [i / sum(channel_split) for i in channel_split]
        self.embed_dims_1 = int(self.split_ratio[1] * in_channels)#192 atrous 12
        self.embed_dims_2 = int(self.split_ratio[2] * in_channels)#256 atrous 6
        self.embed_dims_0 = in_channels - self.embed_dims_1 - self.embed_dims_2#64 atrous 18
        self.embed_dims = in_channels

        self.SpatialAtt = SpatialAttention()
        self.belt = nn.Parameter(torch.zeros((1, in_channels, 1, 1)))
        #-------------------------------
        assert in_channels % sum(channel_split) == 0
        self.mean = nn.AdaptiveAvgPool2d((1, 1))  # (1,1)means ouput_dim
        self.conv = nn.Conv2d(in_channels, in_channels, 1, 1)

        # atrousconv
        self.atrous_block6 = convrelubn(in_channel=self.embed_dims_2, out_channel=self.embed_dims_2, kernel_size=3, dirate=6)
        self.atrous_block12 = convrelubn(in_channel=self.embed_dims_1, out_channel=self.embed_dims_1, kernel_size=3, dirate=12)
        self.atrous_block18 = convrelubn(in_channel=self.embed_dims_0, out_channel=self.embed_dims_0, kernel_size=3, dirate=18)

        self.PW_conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)

        self.proj = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=2, padding=1)
    def forward(self, x):#1 256 64 64
        size = x.shape[2:]
        # channel aspect
        image_features = self.mean(x)#1 256 1 1
        image_features = self.conv(image_features)#1 256 1 1
        image_features = F.upsample(image_features, size=size, mode='bilinear')
        #Spatial aspect
        image_features2 = self.SpatialAtt(x)
        x_s =  image_features + self.belt * image_features2
        #------------------------------

        x_6 =self.atrous_block6(
            x[:, :self.embed_dims_2, ...]
        )
        x_12 =self.atrous_block12(
            x[:, self.embed_dims_2:self.embed_dims_2+self.embed_dims_1, ...]
        )
        x_18 = self.atrous_block18(
            x[:, self.embed_dims-self.embed_dims_0:, ...]
        )


        x = self.PW_conv(torch.cat([x_6,x_12,x_18], dim=1))
        #without_noparabranch
        # x = x + image_features
        #------------
        x = x + x_s
        #------------
        return self.proj(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class BF(nn.Module):
    """Boundary-aware Fusion (BF)"""
    def __init__(self, channels):
        super().__init__()
        self.boundary_detector = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1, bias=False),
            nn.BatchNorm2d(channels // 8),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 8, 1, 3, padding=1, bias=False),
            nn.Sigmoid()
        )
        
        self.region_fusion = nn.Sequential(
            DepthwiseSeparableConv(channels * 2, channels, kernel_size=3),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        self.boundary_enhance = nn.Sequential(
            DepthwiseSeparableConv(channels, channels, kernel_size=3),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
    def forward(self, dec_feat, enc_feat):
        boundary_map = self.boundary_detector(enc_feat)
        region_feat = self.region_fusion(torch.cat([dec_feat, enc_feat], dim=1))
        boundary_feat = self.boundary_enhance(enc_feat)
        output = region_feat * (1 - boundary_map) + boundary_feat * boundary_map
        
        return output



class UpBF(nn.Module):
    """
    带边界感知融合（BF）的解码器上采样块

    结构：
      1. 上采样解码器特征
      2. BF 边界感知融合（dec_feat + enc_feat）
      3. DoubleConv 调整通道数

    与原始 Up 的区别：
      原始 Up: cat(dec, enc) → DoubleConv
      UpBF:    BF(dec, enc) → DoubleConv（边界区域增强，非边界区域融合）
    """

    def __init__(self, in_channels, out_channels, bilinear=True):
        super(UpBF, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            feat_channels = in_channels // 2
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            feat_channels = in_channels // 2

        # BF 边界感知融合（dec 和 enc 通道数相同，都是 feat_channels）
        self.bf = BF(feat_channels)
        # BF 输出 feat_channels，再用 DoubleConv 调整到 out_channels
        self.conv = DoubleConv(feat_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # x1: 解码器特征（需要上采样），x2: 编码器 skip 特征
        x1 = self.up(x1)
        # 尺寸对齐
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
                        

        # BF 边界感知融合（替代原始的 cat）
        x = self.bf(x1, x2)
        # 通道调整
        x = self.conv(x)
        return x


 
import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
def autopad(k, p=None, d=1):
    """自动计算padding，保证卷积输出尺寸与输入一致"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p
 
 
class Conv(nn.Module):
    """标准CBS卷积块：Conv + BatchNorm + SiLU"""
    default_act = nn.SiLU()
 
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
 
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
 
 
def channel_shuffle(x, groups):
    """
    通道混洗操作，实现跨分支的特征信息交互，打破通道冗余
    核心功能：打乱通道顺序，让不同分支的特征充分交互
    """
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    # 通道分组-转置-展平，实现混洗
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x
 
 
class DeformConv2d(nn.Module):
    """
    带调制的可变形卷积V2（Deformable ConvNets v2）
    核心功能：自适应学习卷积核的采样偏移，精准捕捉形变目标、不规则边缘的局部特征
    """
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        super(DeformConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        # 主卷积层，对偏移后的特征做卷积
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)
        # 偏移量预测卷积：输出每个采样点的x/y偏移
        self.p_conv = nn.Conv2d(inc, 2 * kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_full_backward_hook(self._set_lr)
        # 调制门控（V2核心）：学习每个采样点的权重
        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_full_backward_hook(self._set_lr)
 
    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        """偏移量学习率缩放，保证训练稳定性"""
        if grad_input is not None:
            grad_input = (grad_input[i] * 0.1 if grad_input[i] is not None else None 
                         for i in range(len(grad_input)))
        if grad_output is not None:
            grad_output = (grad_output[i] * 0.1 if grad_output[i] is not None else None 
                          for i in range(len(grad_output)))
 
    def forward(self, x):
        # 预测采样偏移量
        offset = self.p_conv(x)
        # 预测调制权重（V2）
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))
 
        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2
 
        if self.padding:
            x = self.zero_padding(x)
 
        # 计算最终采样坐标
        p = self._get_p(offset, dtype)
        p = p.contiguous().permute(0, 2, 3, 1)
        # 双线性插值的四个邻域坐标
        q_lt = p.detach().floor()
        q_rb = q_lt + 1
        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2) - 1), 
                         torch.clamp(q_lt[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2) - 1), 
                         torch.clamp(q_rb[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)
 
        # 裁剪坐标避免越界
        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2) - 1), 
                      torch.clamp(p[..., N:], 0, x.size(3) - 1)], dim=-1)
 
        # 双线性插值核计算
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))
 
        # 获取四个邻域的特征值
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)
 
        # 双线性插值聚合特征
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt
 
        # 调制权重加权（V2核心）
        if self.modulation:
            m = m.contiguous().permute(0, 2, 3, 1)
            m = m.unsqueeze(dim=1)
            m = torch.cat([m for _ in range(x_offset.size(1))], dim=1)
            x_offset *= m
 
        # 特征维度重整，适配主卷积
        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)
        return out
 
    def _get_p_n(self, N, dtype):
        """生成卷积核的基准采样坐标"""
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
            indexing='ij'
        )
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        p_n = p_n.view(1, 2 * N, 1, 1).type(dtype)
        return p_n
 
    def _get_p_0(self, h, w, N, dtype):
        """生成每个像素的基准中心坐标"""
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride),
            torch.arange(1, w * self.stride + 1, self.stride),
            indexing='ij'
        )
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)
        return p_0
 
    def _get_p(self, offset, dtype):
        """生成最终采样坐标 = 基准坐标 + 核偏移 + 学习到的偏移量"""
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        p_n = self._get_p_n(N, dtype)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p
 
    def _get_x_q(self, x, q, N):
        """根据采样坐标获取对应特征"""
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset
 
    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        """重整偏移特征，适配卷积输入格式"""
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s + ks].contiguous().view(b, c, h, w * ks) 
                             for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h * ks, w * ks)
        return x_offset
 
 
class LFEMModule(nn.Module):
    """
    LFEM核心模块：局部特征增强
    通过多分支卷积提取多尺度、形变、细节特征，实现局部特征的全面增强
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        
        # 输入1×1卷积，调整通道、降低计算量
        self.CBSk1 = Conv(channels, channels, 1, 1)
        
        # 分支1：标准3×3卷积，捕捉常规局部特征
        self.CBSk3 = Conv(channels, channels, 3, 1)
        
        # 分支2：空洞卷积（D-Conv），扩大感受野，捕捉大尺度/上下文特征
        self.dconv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        
        # 分支3：可变形卷积（Df-Conv），捕捉形变目标、不规则边缘特征
        self.dfconv = DeformConv2d(channels, channels, kernel_size=3, padding=1, bias=False, modulation=True)
        self.bn = nn.BatchNorm2d(channels)
        self.silu = nn.SiLU()
        
        # 分支4：深度可分离卷积（Dw-Conv），轻量化捕捉细节特征
        self.dwconv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        
        # 特征融合1×1卷积，将多分支特征融合为原始通道数
        self.CBS4C = Conv(4 * channels, channels, 1, 1)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """单模态特征增强"""
        # 步骤1：1×1卷积预处理
        fea0 = self.CBSk1(x)
        
        # 步骤2：四分支并行特征提取
        fea1 = self.CBSk3(fea0)                    # 标准3×3卷积分支
        fea2 = self.dconv(fea0)                    # 空洞卷积分支
        fea3 = self.silu(self.bn(self.dfconv(fea0)))  # 可变形卷积分支
        fea4 = self.dwconv(fea0)                   # 深度可分离卷积分支
        
        # 步骤3：多分支特征拼接
        fea_cat = torch.cat([fea1, fea2, fea3, fea4], dim=1)
        
        # 步骤4：通道混洗，实现跨分支特征交互
        fea_cat = channel_shuffle(fea_cat, 32)
        
        # 步骤5：1×1卷积融合多分支特征
        new_fea = self.CBS4C(fea_cat)
        
        # 步骤6：残差连接
        return new_fea + x
 

    
        
class Downour(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downour, self).__init__()
        self.don = nn.MaxPool2d(2, stride=2)
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))
            
        # SASAM 多尺度空间注意力 Bridge
        # self.mdcr = MDCR(in_features=int(512),out_features=int(512))
        # self.mdcr = MEEM(512,512,4)  #butaixing
        # self.mdcr = MSEFBlock(512)  #
        # self.mdcr = SCPP(512,512)
        # self.mdcr = DMSSP(512,512)  #
        self.mdcr = LFEMModule(out_channels)

    def forward(self, x):
        out = self.don(x)
        out = self.conv1(out)
        out = self.mdcr(out)
        out = self.conv2(out)
        return out



class UNetgai(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64,
                 use_sasam: bool = True):
        super(UNetgai, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.use_sasam = use_sasam

        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Downour(base_c * 8, base_c * 16 // factor)

        # SASAM 多尺度空间注意力 Bridge
        # self.mdcr = MDCR(in_features=int(512),out_features=int(512))
        # self.mdcr = MEEM(512,512,4)  #butaixing
        # self.mdcr = MSEFBlock(512)  #
        # self.mdcr = SCPP(512,512)
        # self.mdcr = DMSSP(512,512)  #
        if use_sasam:
            self.sasam = SASAM_Bridge()

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码器
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # SASAM：只对 4 个跳跃连接特征（x1~x4）做空间注意力加权
        # x5 是 bottleneck 纯语义特征，不经过空间注意力
        # x5 = self.mdcr(x5)
        if self.use_sasam:
            x1, x2, x3, x4 = self.sasam(x1, x2, x3, x4)
            

        # 解码器（加权后的 skip 特征 + 原始 bottleneck）
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        return logits
        
        

class UNetgaixiaorong(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64,
                 use_sasam: bool = True):
        super(UNetgaixiaorong, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.use_sasam = use_sasam

        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)


        if use_sasam:
            self.sasam = SASAM_Bridge()

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码器
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # SASAM：只对 4 个跳跃连接特征（x1~x4）做空间注意力加权
        if self.use_sasam:
            x1, x2, x3, x4 = self.sasam(x1, x2, x3, x4)
            

        # 解码器（加权后的 skip 特征 + 原始 bottleneck）
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        return logits
        
        


class UNetgaixiaorong2(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64,
                 use_sasam: bool = False):
        super(UNetgaixiaorong2, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.use_sasam = use_sasam

        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Downour(base_c * 8, base_c * 16 // factor)

        if use_sasam:
            self.sasam = SASAM_Bridge()

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码器
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        if self.use_sasam:
            x1, x2, x3, x4 = self.sasam(x1, x2, x3, x4)
            
        # 解码器（加权后的 skip 特征 + 原始 bottleneck）
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        return logits
        