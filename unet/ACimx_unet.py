import torch
import torch.nn as nn

from .resnet import resnet50
from .vgg import VGG16
from .ACimx import ACmix
 

class unetUp(nn.Module):
    def __init__(self, in_size, out_size, target_size=None):
        super(unetUp, self).__init__()
        self.conv1  = nn.Conv2d(in_size, out_size, kernel_size = 3, padding = 1)
        self.conv2  = nn.Conv2d(out_size, out_size, kernel_size = 3, padding = 1)
        self.up     = nn.UpsamplingBilinear2d(scale_factor = 2)
        self.relu   = nn.ReLU(inplace = True)


        self.acmix = ACmix(512,512)  
        self.conv_map = nn.Conv2d(1024, 512, kernel_size=1)  # 输入通道是 in_size * 2（拼接后通道数）

        # 如果指定了 target_size，则添加一个卷积层调整输出通道
        self.target_size = target_size
        if self.target_size:
            self.target_conv = nn.Conv2d(out_size, target_size, kernel_size=1)

    def forward(self, inputs1, inputs2):
        
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        #print(f"After concatenation (o1): {outputs.shape}")
        #outputs = self.conv_map(outputs)  # 将通道数从 1024 映射到 512
        #print(f"After concatenation (o2): {outputs.shape}")
        outputs = self.conv1(outputs)
        #print(f"After concatenation (1): {outputs.shape}"
        outputs = self.relu(outputs)
        #print(f"After concatenation (1): {outputs.shape}")
        output1 = outputs
        # print(f"output1: {output1.shape}")
        #print(f"After concatenation (r): {outputs.shape}")
        outputs = self.conv2(outputs)
        #print(f"After concatenation (2): {outputs.shape}")
        outputs = self.relu(outputs)
        # print(f"output: {output1.shape}")
        #outputs = self.acmix(outputs)
        # CBAM 注意力机制
        # print(f"qian: {outputs.shape}")
        # outputs = torch.cat([outputs, output1], 1)
        # outputs = self.conv_map(outputs)
        if self.target_size:
            # 使用额外的卷积调整输出通道数
            outputs = self.target_conv(outputs)


        return outputs

class Unet(nn.Module):
    def __init__(self, num_classes = 2, pretrained = False, backbone = 'vgg'):
        super(Unet, self).__init__()
        if backbone == 'vgg':
            self.vgg    = VGG16(pretrained = pretrained)
            in_filters  = [192, 384, 768, 1024]
        elif backbone == "resnet50":
            self.resnet = resnet50(pretrained = pretrained)
            in_filters  = [192, 512, 1024, 3072]
        else:
            raise ValueError('Unsupported backbone - `{}`, Use vgg, resnet50.'.format(backbone))
        out_filters = [64, 128, 256, 512]

        # upsampling
        # 64,64,512
        self.up_concat4 = unetUp(in_filters[3], out_filters[3])
        # 128,128,256
        self.up_concat3 = unetUp(in_filters[2], out_filters[2], target_size=256)
        # 256,256,128
        self.up_concat2 = unetUp(in_filters[1], out_filters[1])
        # 512,512,64
        self.up_concat1 = unetUp(in_filters[0], out_filters[0])

        if backbone == 'resnet50':
            self.up_conv = nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor = 2), 
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size = 3, padding = 1),
                nn.ReLU(),
                nn.Conv2d(out_filters[0], out_filters[0], kernel_size = 3, padding = 1),
                nn.ReLU(),
            )
        else:
            self.up_conv = None

        self.final = nn.Conv2d(out_filters[0], num_classes, 1)

        self.backbone = backbone

    def forward(self, inputs):
        # 检查输入张量的形状
        # print(f"Input shape: {inputs.shape}")
        if self.backbone == "vgg":
            [feat1, feat2, feat3, feat4, feat5] = self.vgg.forward(inputs)
        elif self.backbone == "resnet50":
            [feat1, feat2, feat3, feat4, feat5] = self.resnet.forward(inputs)


        # # 打印每个特征层的形状
        # print(f"feat1 shape: {feat1.shape}")
        # print(f"feat2 shape: {feat2.shape}")
        # print(f"feat3 shape: {feat3.shape}")
        # print(f"feat4 shape: {feat4.shape}")
        # print(f"feat5 shape: {feat5.shape}")

        
        up4 = self.up_concat4(feat4, feat5)



        # print(f"up4 shape: {up4.shape}")  # 打印 up4 的形状
        # print(f"feat3 shape: {feat3.shape}")
        up3 = self.up_concat3(feat3, up4)



        # print(f"up3 shape: {up3.shape}")  # 打印 up3 的形状
    
        up2 = self.up_concat2(feat2, up3)
        # print(f"up2 shape: {up2.shape}")  # 打印 up2 的形状
        up1 = self.up_concat1(feat1, up2)
        # print(f"up1 shape: {up1.shape}")  # 打印 up1 的形状
        if self.up_conv != None:
            up1 = self.up_conv(up1)
            # print(f"up1 after up_conv shape: {up1.shape}")  # 打印上采样卷积后的形状
        final = self.final(up1)
        # print(f"final output shape: {final.shape}")  # 打印最终输出的形状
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
# 主函数：创建模型并测试
if __name__ == '__main__':
    # 设置输入参数
    batch_size = 2
    input_channels = 3  # 假设输入是RGB图像
    height, width = 128, 128  # 假设图像的高度和宽度为128

    # 创建一个示例输入
    input_tensor = torch.rand(batch_size, input_channels, height, width).cuda()  # 在GPU上生成一个输入张量

    # 创建一个Unet模型，使用vgg作为backbone
    model = Unet(num_classes=2, pretrained=True, backbone='vgg').cuda()  # 使用VGG作为backbone并将模型移至GPU

    # 打印模型架构
    print(model)

    # 执行前向传播并查看输出
    output = model(input_tensor)  # 将输入传递到网络

    # 输出预测的形状
    print(f"Output shape: {output.shape}")

    # 验证是否与预期一致，通常输出形状应该是 (batch_size, num_classes, height, width)
    assert output.shape == (batch_size, 2, height, width), f"Expected output shape (batch_size, 2, {height}, {width}), but got {output.shape}"