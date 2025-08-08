import torch
import torch.nn as nn

from nets.resnet import resnet50
from nets.vgg import VGG16
from .Ce import AttentionModule


class unetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUp, self).__init__()
        self.conv1  = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2  = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up     = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu   = nn.ReLU(inplace=True)


        self.MSCA = AttentionModule(out_size)



    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)

        
        outputs = self.MSCA(outputs)

        return outputs


class Unet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, backbone='vgg'):
        super(Unet, self).__init__()
        if backbone == 'vgg':
            self.vgg = VGG16(pretrained=pretrained)
            in_filters = [192, 384, 768, 1024]
        elif backbone == "resnet50":
            self.resnet = resnet50(pretrained=pretrained)
            in_filters = [192, 512, 1024, 3072]
        else:
            raise ValueError('Unsupported backbone - `{}`, Use vgg, resnet50.'.format(backbone))
        
        out_filters = [64, 128, 256, 512]

        # upsampling
        # 64,64,512
        self.up_concat4 = unetUp(in_filters[3], out_filters[3])
        # 128,128,256
        self.up_concat3 = unetUp(in_filters[2], out_filters[2])
        # 256,256,128
        self.up_concat2 = unetUp(in_filters[1], out_filters[1])
        # 512,512,64
        self.up_concat1 = unetUp(in_filters[0], out_filters[0])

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

        if self.up_conv != None:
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


# 测试模块
def test_unet_forward():
    """测试Unet模型的前向传播，确保模型正常运行并输出正确的尺寸"""
    # 测试VGG和ResNet50两种backbone
    for backbone in ['vgg', 'resnet50']:
        model = Unet(num_classes=2, pretrained=False, backbone=backbone)
        
        # 输入张量(batch_size=1, channels=3, height=512, width=512)
        input_tensor = torch.randn(1, 3, 512, 512)
        
        # 执行前向传播
        output = model(input_tensor)
        
        # 检查输出的形状是否正确 (batch_size, num_classes, height, width)
        assert output.shape == (1, 21, 512, 512), f"输出形状不符合预期，输出形状为: {output.shape}"
        print(f"Backbone '{backbone}' 的前向传播测试通过，输出形状为 {output.shape}")


if __name__ == "__main__":
    test_unet_forward()
