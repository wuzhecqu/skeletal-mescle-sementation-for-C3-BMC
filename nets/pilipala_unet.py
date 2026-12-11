from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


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




class WeakSymmetryModule(nn.Module):
    """Soft left-right symmetry prior for feature maps.

    The module uses the horizontally flipped feature as a weak reference, then
    learns a spatial-channel gate to decide where symmetry should help. The
    residual scale starts from zero, so an enabled module initially behaves like
    the original UNet and can be safely fine-tuned from existing checkpoints.
    """

    def __init__(self, channels, reduction=4):
        super(WeakSymmetryModule, self).__init__()
        hidden_channels = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        flipped = torch.flip(x, dims=[-1])
        difference = torch.abs(x - flipped)
        gate = self.gate(torch.cat([x, flipped, difference], dim=1))
        symmetric_feature = self.refine(torch.cat([x, flipped], dim=1))
        return x + torch.tanh(self.gamma) * gate * (symmetric_feature - x)


# class UNet(nn.Module):
    # def __init__(self,
                 # in_channels: int = 1,
                 # num_classes: int = 2,
                 # bilinear: bool = True,
                 # base_c: int = 64,
                # ):
        # super(UNet, self).__init__()
        # self.in_channels = in_channels
        # self.num_classes = num_classes
        # self.bilinear = bilinear

        # self.in_conv = DoubleConv(in_channels, base_c)
        # self.down1 = Down(base_c, base_c * 2)
        # self.down2 = Down(base_c * 2, base_c * 4)
        # self.down3 = Down(base_c * 4, base_c * 8)
        # factor = 2 if bilinear else 1
        # bottleneck_channels = base_c * 16 // factor
        # self.down4 = Down(base_c * 8, bottleneck_channels)
        # self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        # self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        # self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        # self.up4 = Up(base_c * 2, base_c, bilinear)
        # self.bottleneck_symmetry = WeakSymmetryModule(bottleneck_channels)
        # self.out_conv = OutConv(base_c, num_classes)

    # def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x1 = self.in_conv(x)
        # x2 = self.down1(x1)
        # x3 = self.down2(x2)
        # x4 = self.down3(x3)
        # x5 = self.down4(x4)
        # x5 = self.bottleneck_symmetry(x5)
        # x = self.up1(x5, x4)
        # x = self.up2(x, x3)
        # x = self.up3(x, x2)
        # x = self.up4(x, x1)
        # logits = self.out_conv(x)
        # return logits






class UNet(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 2,
                 bilinear: bool = True,
                 base_c: int = 64):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear

        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.out_conv(x)
        return logits

        # return {"out": logits}

# if __name__ == '__main__':
    # a = torch.rand(3,1,224,224)
    # b = UNet(1,2,True,64)
    # c=b(a)
    # print(c['out'].shape)


from thop import profile
cnn=UNet(3, 2, True, 64).cuda()
# summary(cnn)

dummy_input = torch.randn(2, 3, 320, 320).cuda()

flops, params = profile(cnn,(dummy_input,))
print('flops: ', flops/1000000000, 'params: ', params/1000000)