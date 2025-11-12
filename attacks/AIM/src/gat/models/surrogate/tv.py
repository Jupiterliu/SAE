from torchvision import models as tv_models

from .builder import SURROGATE_REGISTRY

weights_dict = dict(
    alexnet=tv_models.AlexNet_Weights.IMAGENET1K_V1,
    googlenet=tv_models.GoogLeNet_Weights.IMAGENET1K_V1,
    vgg16=tv_models.VGG16_Weights.IMAGENET1K_V1,
    vgg19=tv_models.VGG19_Weights.IMAGENET1K_V1,
    inception_v3=tv_models.Inception_V3_Weights.IMAGENET1K_V1,
    resnet18=tv_models.ResNet18_Weights.IMAGENET1K_V1,
    resnet34=tv_models.ResNet34_Weights.IMAGENET1K_V1,
    resnet50=tv_models.ResNet50_Weights.IMAGENET1K_V1,
    resnet152=tv_models.ResNet152_Weights.IMAGENET1K_V1,
    wide_resnet50_2=tv_models.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
    wide_resnet101_2=tv_models.Wide_ResNet101_2_Weights.IMAGENET1K_V1,
    densenet121=tv_models.DenseNet121_Weights.IMAGENET1K_V1,
    densenet169=tv_models.DenseNet169_Weights.IMAGENET1K_V1,
    mobilenet_v2=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1,
    mobilenet_v3_small=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    mobilenet_v3_large=tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
    squeezenet1_0=tv_models.SqueezeNet1_0_Weights.IMAGENET1K_V1,
    squeezenet1_1=tv_models.SqueezeNet1_1_Weights.IMAGENET1K_V1,
    shufflenet_v2_x0_5=tv_models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1,
    shufflenet_v2_x1_0=tv_models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
    shufflenet_v2_x1_5=tv_models.ShuffleNet_V2_X1_5_Weights.IMAGENET1K_V1,
    shufflenet_v2_x2_0=tv_models.ShuffleNet_V2_X2_0_Weights.IMAGENET1K_V1,
    efficientnet_b0=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    efficientnet_v2_s=tv_models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
    efficientnet_v2_m=tv_models.EfficientNet_V2_M_Weights.IMAGENET1K_V1,
    efficientnet_v2_l=tv_models.EfficientNet_V2_L_Weights.IMAGENET1K_V1,
    vit_b_16=tv_models.ViT_B_16_Weights.IMAGENET1K_V1,
    vit_b_32=tv_models.ViT_B_32_Weights.IMAGENET1K_V1,
    swin_b=tv_models.Swin_B_Weights.IMAGENET1K_V1)


@SURROGATE_REGISTRY.register()
def alexnet(pretrain=True):
    return tv_models.alexnet(
        weights=weights_dict['alexnet'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def googlenet(pretrain=True):
    return tv_models.googlenet(
        weights=weights_dict['googlenet'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def vgg16(pretrain=True):
    return tv_models.vgg16(weights=weights_dict['vgg16'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def vgg19(pretrain=True):
    return tv_models.vgg19(weights=weights_dict['vgg19'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def inception_v3(pretrain=True):
    return tv_models.inception_v3(
        weights=weights_dict['inception_v3'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def resnet18(pretrain=True):
    return tv_models.resnet18(
        weights=weights_dict['resnet18'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def resnet34(pretrain=True):
    return tv_models.resnet34(
        weights=weights_dict['resnet34'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def resnet50(pretrain=True):
    return tv_models.resnet50(
        weights=weights_dict['resnet50'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def resnet152(pretrain=True):
    return tv_models.resnet152(
        weights=weights_dict['resnet152'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def wide_resnet50_2(pretrain=True):
    return tv_models.wide_resnet50_2(
        weights=weights_dict['wide_resnet50_2'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def wide_resnet101_2(pretrain=True):
    return tv_models.wide_resnet101_2(
        weights=weights_dict['wide_resnet101_2'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def densenet121(pretrain=True):
    return tv_models.densenet121(
        weights=weights_dict['densenet121'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def densenet169(pretrain=True):
    return tv_models.densenet169(
        weights=weights_dict['densenet169'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def mobilenet_v2(pretrain=True):
    return tv_models.mobilenet_v2(
        weights=weights_dict['mobilenet_v2'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def mobilenet_v3_small(pretrain=True):
    return tv_models.mobilenet_v3_small(
        weights=weights_dict['mobilenet_v3_small'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def mobilenet_v3_large(pretrain=True):
    return tv_models.mobilenet_v3_large(
        weights=weights_dict['mobilenet_v3_large'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def squeezenet1_0(pretrain=True):
    return tv_models.squeezenet1_0(
        weights=weights_dict['squeezenet1_0'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def squeezenet1_1(pretrain=True):
    return tv_models.squeezenet1_1(
        weights=weights_dict['squeezenet1_1'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def shufflenet_v2_x0_5(pretrain=True):
    return tv_models.shufflenet_v2_x0_5(
        weights=weights_dict['shufflenet_v2_x0_5'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def shufflenet_v2_x1_0(pretrain=True):
    return tv_models.shufflenet_v2_x1_0(
        weights=weights_dict['shufflenet_v2_x1_0'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def shufflenet_v2_x1_5(pretrain=True):
    return tv_models.shufflenet_v2_x1_5(
        weights=weights_dict['shufflenet_v2_x1_5'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def shufflenet_v2_x2_0(pretrain=True):
    return tv_models.shufflenet_v2_x2_0(
        weights=weights_dict['shufflenet_v2_x2_0'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def efficientnet_b0(pretrain=True):
    return tv_models.efficientnet_b0(
        weights=weights_dict['efficientnet_b0'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def efficientnet_v2_s(pretrain=True):
    return tv_models.efficientnet_v2_s(
        weights=weights_dict['efficientnet_v2_s'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def efficientnet_v2_m(pretrain=True):
    return tv_models.efficientnet_v2_m(
        weights=weights_dict['efficientnet_v2_m'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def efficientnet_v2_l(pretrain=True):
    return tv_models.efficientnet_v2_l(
        weights=weights_dict['efficientnet_v2_l'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def vit_b_16(pretrain=True):
    return tv_models.vit_b_16(
        weights=weights_dict['vit_b_16'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def vit_b_32(pretrain=True):
    return tv_models.vit_b_32(
        weights=weights_dict['vit_b_32'] if pretrain else None)


@SURROGATE_REGISTRY.register()
def swin_b(pretrain=True):
    return tv_models.swin_b(
        weights=weights_dict['swin_b'] if pretrain else None)
