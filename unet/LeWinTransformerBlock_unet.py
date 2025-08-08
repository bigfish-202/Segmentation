import torch
import torch.nn as nn
from .resnet import resnet50
from .vgg import VGG16


# Define LeFF and W-MSA modules
class LeFF(nn.Module):
    def __init__(self, dim, hidden_dim):
        super(LeFF, self).__init__()
        self.conv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(self.dwconv(x))
        x = self.conv2(x)
        return x


class WindowMultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size):
        super(WindowMultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).permute(2, 0, 1)  # (HW, B, C)
        attn_out, _ = self.attention(x, x, x)
        attn_out = attn_out.permute(1, 2, 0).reshape(B, C, H, W)
        return attn_out


class LeWinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size, hidden_dim):
        super(LeWinTransformerBlock, self).__init__()

        self.dim = dim  # record the dim value for later use
        self.w_msa = WindowMultiHeadSelfAttention(dim, num_heads, window_size)

        # Modify LayerNorm's normalized_shape to be dim (often 768)
        self.norm1 = nn.LayerNorm(dim)  # normalization on the feature dimension
        self.norm2 = nn.LayerNorm(dim)
        self.leff = LeFF(dim, hidden_dim)

        # If embedding dimensions do not match, add a linear layer to adjust
        if dim != 768:
            self.adjust_dim = nn.Linear(dim, 768)

    def forward(self, x):
        B, C, H, W = x.shape  # B = batch_size, C = channels, H = height, W = width

        # Adjust input shape if necessary (flatten C dimension into 1D)
        if C != 768:
            x = x.view(B, C, H * W).permute(0, 2, 1)  # flatten to [B, H*W, C]
            x = self.adjust_dim(x)  # Adjust the channel size to 768
        x = x.permute(0, 2, 1).reshape(B, H, W, 768)  # reshape to [B, H, W, 768]

        # Apply LayerNorm and other operations
        x = x.flatten(2).permute(0, 2, 1)  # Flatten the input to [B, C, H*W] and permute it for LayerNorm
        x = self.norm1(x)  # Apply LayerNorm on the feature dimension (C)
        x = x.permute(0, 2, 1).reshape(B, H, W, 768)  # Restore the original shape

        x = self.w_msa(x)  # Window Multihead Self Attention

        x = x.flatten(2).permute(0, 2, 1)  # Flatten again for LayerNorm
        x = self.norm2(x)  # Apply second LayerNorm
        x = x.permute(0, 2, 1).reshape(B, H, W, 768)  # Restore the shape

        x = self.leff(x)  # LeFF operation

        return x





# Define the unetUp module
class unetUpLeWin(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUpLeWin, self).__init__()
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.transformer_block = LeWinTransformerBlock(in_size, num_heads=8, window_size=7, hidden_dim=out_size * 2)

    def forward(self, inputs1, inputs2):
        # Ensure the input channel sizes match before concatenation
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.transformer_block(outputs)
        return outputs


# Define Unet with LeWin Transformer Block
class UnetWithLeWinTB(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, backbone='vgg'):
        super(UnetWithLeWinTB, self).__init__()
        if backbone == 'vgg':
            self.vgg = VGG16(pretrained=pretrained)
            in_filters = [192, 384, 768, 1024]
        elif backbone == "resnet50":
            self.resnet = resnet50(pretrained=pretrained)
            in_filters = [192, 512, 1024, 3072]
        else:
            raise ValueError(f'Unsupported backbone - `{backbone}`, Use vgg or resnet50.')

        out_filters = [64, 128, 256, 512]

        # upsampling
        self.up_concat4 = unetUpLeWin(in_filters[3], out_filters[3])
        self.up_concat3 = unetUpLeWin(in_filters[2], out_filters[2])
        self.up_concat2 = unetUpLeWin(in_filters[1], out_filters[1])
        self.up_concat1 = unetUpLeWin(in_filters[0], out_filters[0])

        if backbone == 'resnet50':
            self.up_conv = nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2),
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size=3, padding=1),
                nn.ReLU(),
            )
        else:
            self.up_conv = None

        self.final = nn.Conv2d(out_filters[0], num_classes, 1)
        self.backbone = backbone

    def forward(self, inputs):
        if self.backbone == "vgg":
            [feat1, feat2, feat3, feat4, feat5] = self.vgg.forward(inputs)
        elif self.backbone == "resnet50":
            [feat1, feat2, feat3, feat4, feat5] = self.resnet.forward(inputs)

        up4 = self.up_concat4(feat4, feat5)
        up3 = self.up_concat3(feat3, up4)
        up2 = self.up_concat2(feat2, up3)
        up1 = self.up_concat1(feat1, up2)

        if self.up_conv is not None:
            up1 = self.up_conv(up1)

        final = self.final(up1)
        return final

    def freeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = False
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = True
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = True

    def print_all_parameters(self):
        # Iterate over all parameters and print them
        for name, param in self.named_parameters():
            print(f"Parameter name: {name}, Shape: {param.shape}, Requires grad: {param.requires_grad}")


# Instantiate and print parameters
model = UnetWithLeWinTB(backbone="vgg")
model.print_all_parameters()
