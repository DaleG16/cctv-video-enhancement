import torch
import torch.nn as nn
import torch.nn.functional as F


class enhance_net_nopool(nn.Module):
    def __init__(self):
        super(enhance_net_nopool, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x, fast_scale=1.0):
        # Optional Zero-DCE++ trick: estimate lighting curves at lower res (e.g. 0.5)
        if fast_scale < 1.0:
            x_in = F.interpolate(x, scale_factor=fast_scale, mode="bilinear", align_corners=False)
        else:
            x_in = x

        x1 = self.relu(self.e_conv1(x_in))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))

        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        if fast_scale < 1.0:
            x_r = F.interpolate(x_r, size=x.shape[2:], mode="bilinear", align_corners=False)

        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)

        # Faster element-wise multiplication instead of torch.pow(x, 2)
        x = x + r1 * (x * x - x)
        x = x + r2 * (x * x - x)
        x = x + r3 * (x * x - x)
        enhance_image_1 = x + r4 * (x * x - x)

        x = enhance_image_1 + r5 * (enhance_image_1 * enhance_image_1 - enhance_image_1)
        x = x + r6 * (x * x - x)
        x = x + r7 * (x * x - x)
        enhance_image = x + r8 * (x * x - x)

        # Return None for unused 'r' to avoid an unnecessary 24-channel torch.cat
        return enhance_image_1, enhance_image, None
