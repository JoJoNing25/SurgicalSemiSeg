import torch
import torch.nn as nn
from torch.nn import init
import numpy as np
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import random
from PIL import Image
from timm.models.layers import trunc_normal_
# from network.util import create_circular_mask


def create_circular_mask(b, h, w, centers=[], radius=None):
    Y, X = np.ogrid[:h, :w]
    mask = np.ones((b, 1, h, w))
    for center in centers:
        # print('each center', center)
        cur_b = center[0]
        dist_from_center = np.sqrt((Y - center[2])**2 + (X-center[3])**2)
        mask[cur_b][0][dist_from_center <= radius] = 0
    return mask

# https://github.com/ShawnBIT/UNet-family/issues/4

### initalize the module
def init_weights(net, init_type='normal'):
    #print('initialization method [%s]' % init_type)
    if init_type == 'kaiming':
        net.apply(weights_init_kaiming)
    else:
        raise NotImplementedError('initialization method [%s] is not implemented' % init_type)

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    #print(classname)
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)

def count_param(model):
    param_count = 0
    for param in model.parameters():
        param_count += param.view(-1).size()[0]
    return param_count

class unetConv2(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm, n=2, ks=3, stride=1, padding=1):
        super(unetConv2, self).__init__()
        self.n = n
        self.ks = ks
        self.stride = stride
        self.padding = padding
        s = stride
        p = padding
        if is_batchnorm:
            for i in range(1, n+1):
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),
                                     nn.BatchNorm2d(out_size),
                                     nn.ReLU(inplace=True),)
                setattr(self, 'conv%d'%i, conv)
                in_size = out_size

        else:
            for i in range(1, n+1):
                conv = nn.Sequential(nn.Conv2d(in_size, out_size, ks, s, p),
                                     nn.ReLU(inplace=True),)
                setattr(self, 'conv%d'%i, conv)
                in_size = out_size

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        x = inputs
        for i in range(1, self.n+1):
            conv = getattr(self, 'conv%d'%i)
            x = conv(x)

        return x

class unetUp(nn.Module):
    def __init__(self, in_size, out_size, is_deconv, n_concat=2):
        super(unetUp, self).__init__()
        self.conv = unetConv2(in_size+(n_concat-2)*out_size, out_size, False)
        if is_deconv:
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, padding=0)
        else:
            self.up = nn.Sequential(
                 nn.UpsamplingBilinear2d(scale_factor=2),
                 nn.Conv2d(in_size, out_size, 1))
           
        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('unetConv2') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, high_feature, *low_feature):
        outputs0 = self.up(high_feature)
        for feature in low_feature:
            outputs0 = torch.cat([outputs0, feature], 1)
        return self.conv(outputs0)

class UNet_Nested(nn.Module):

    def __init__(self, in_channels=3, n_classes=2, feature_scale=2, is_deconv=True, is_batchnorm=True, is_ds=True):
        super(UNet_Nested, self).__init__()
        self.in_channels = in_channels
        self.feature_scale = feature_scale
        self.is_deconv = is_deconv
        self.is_batchnorm = is_batchnorm
        self.is_ds = is_ds

        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / self.feature_scale) for x in filters]

        # downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv00 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv10 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv20 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.conv30 = unetConv2(filters[2], filters[3], self.is_batchnorm)
        self.conv40 = unetConv2(filters[3], filters[4], self.is_batchnorm)

        # upsampling
        self.up_concat01 = unetUp(filters[1], filters[0], self.is_deconv)
        self.up_concat11 = unetUp(filters[2], filters[1], self.is_deconv)
        self.up_concat21 = unetUp(filters[3], filters[2], self.is_deconv)
        self.up_concat31 = unetUp(filters[4], filters[3], self.is_deconv)

        self.up_concat02 = unetUp(filters[1], filters[0], self.is_deconv, 3)
        self.up_concat12 = unetUp(filters[2], filters[1], self.is_deconv, 3)
        self.up_concat22 = unetUp(filters[3], filters[2], self.is_deconv, 3)

        self.up_concat03 = unetUp(filters[1], filters[0], self.is_deconv, 4)
        self.up_concat13 = unetUp(filters[2], filters[1], self.is_deconv, 4)
        
        self.up_concat04 = unetUp(filters[1], filters[0], self.is_deconv, 5)
        
        # final conv (without any concat)
        self.final_1 = nn.Conv2d(filters[0], n_classes, 1)
        self.final_2 = nn.Conv2d(filters[0], n_classes, 1)
        self.final_3 = nn.Conv2d(filters[0], n_classes, 1)
        self.final_4 = nn.Conv2d(filters[0], n_classes, 1)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # column : 0
        print('input shape:', inputs.shape)
        X_00 = self.conv00(inputs)       # 16*512*512
        print('X_00 shape:', X_00.shape)
        maxpool0 = self.maxpool(X_00)    # 16*256*256
        print('X_00 after maxpool shape:', maxpool0.shape)
        X_10= self.conv10(maxpool0)      # 32*256*256
        maxpool1 = self.maxpool(X_10)    # 32*128*128
        X_20 = self.conv20(maxpool1)     # 64*128*128
        maxpool2 = self.maxpool(X_20)    # 64*64*64
        X_30 = self.conv30(maxpool2)     # 128*64*64
        maxpool3 = self.maxpool(X_30)    # 128*32*32
        X_40 = self.conv40(maxpool3)     # 256*32*32
        # column : 1
        X_01 = self.up_concat01(X_10,X_00)
        X_11 = self.up_concat11(X_20,X_10)
        print('X_20 shape:', X_20.shape)
        print('X_30 shape:', X_30.shape)
        X_21 = self.up_concat21(X_30,X_20)
        X_31 = self.up_concat31(X_40,X_30)
        # column : 2
        X_02 = self.up_concat02(X_11,X_00,X_01)
        X_12 = self.up_concat12(X_21,X_10,X_11)
        X_22 = self.up_concat22(X_31,X_20,X_21)
        # column : 3
        X_03 = self.up_concat03(X_12,X_00,X_01,X_02)
        X_13 = self.up_concat13(X_22,X_10,X_11,X_12)
        # column : 4
        X_04 = self.up_concat04(X_13,X_00,X_01,X_02,X_03)

        # final layer
        final_1 = self.final_1(X_01)
        final_2 = self.final_2(X_02)
        final_3 = self.final_3(X_03)
        final_4 = self.final_4(X_04)

        final = (final_1+final_2+final_3+final_4)/4

        if self.is_ds:
            return final
        else:
            return final_4

class UNet(nn.Module):

    def __init__(self, in_channels=3, n_classes=3, 
                    feature_scale=2, is_deconv=True, 
                    is_batchnorm=True, is_trunk=False,
                    classification=False):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.feature_scale = feature_scale
        self.is_deconv = is_deconv
        self.is_batchnorm = is_batchnorm
        self.is_trunk = is_trunk
        self.classification = classification

        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / self.feature_scale) for x in filters]

        # downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.conv4 = unetConv2(filters[2], filters[3], self.is_batchnorm)
        self.center = unetConv2(filters[3], filters[4], self.is_batchnorm)

        if not self.is_trunk:
            if not self.classification:
                # upsampling
                self.up_concat4 = unetUp(filters[4], filters[3], self.is_deconv)
                self.up_concat3 = unetUp(filters[3], filters[2], self.is_deconv)
                self.up_concat2 = unetUp(filters[2], filters[1], self.is_deconv)
                self.up_concat1 = unetUp(filters[1], filters[0], self.is_deconv)
                # final conv (without any concat)
                self.final = nn.Conv2d(filters[0], n_classes, 1)
            else:
                # no trunk and classification
                self.final = nn.Linear(filters[4], n_classes)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')


    def _get_layer_ids(self):
        layer_ids = []
        layer_ids.append('conv1')
        layer_ids.append('conv2')
        layer_ids.append('conv3')
        layer_ids.append('conv4')
        layer_ids.append('center')
        if not self.is_trunk:
            if not self.classification:
                layer_ids.append('up_concat1')
                layer_ids.append('up_concat2')
                layer_ids.append('up_concat3')
                layer_ids.append('up_concat4')
            layer_ids.append('final')
        return layer_ids

    def finetune(self):
        trunc_normal_(self.final.weight, std=2.e-5)

    def forward(self, inputs):
        conv1 = self.conv1(inputs)           # 16*512*512
        maxpool1 = self.maxpool(conv1)       # 16*256*256
        
        conv2 = self.conv2(maxpool1)         # 32*256*256
        maxpool2 = self.maxpool(conv2)       # 32*128*128

        conv3 = self.conv3(maxpool2)         # 64*128*128
        maxpool3 = self.maxpool(conv3)       # 64*64*64

        conv4 = self.conv4(maxpool3)         # 128*64*64
        maxpool4 = self.maxpool(conv4)       # 128*32*32

        center = self.center(maxpool4)       # 256*32*32
        # print(center.shape)
        if not self.is_trunk:
            if not self.classification:
                # 
                up4 = self.up_concat4(center,conv4)  # 128*64*64
                up3 = self.up_concat3(up4,conv3)     # 64*128*128
                up2 = self.up_concat2(up3,conv2)     # 32*256*256
                up1 = self.up_concat1(up2,conv1)     # 16*512*512
                final = self.final(up1)
                if self.training:
                    return final
                return {'pred': final}
            else:
                center = center.mean(dim=[2,3])
                # print('final tensor shape:', center.shape)
                final = self.final(center)
                return final
        else: 
            return center
        # return final


class UNetDAE(nn.Module):

    def __init__(self, in_channels=3, n_classes=3, 
                feature_scale=2, is_deconv=True, 
                is_batchnorm=True,
                mask_ratio=0.75, mask_patch_size=16, 
                dynamic_patch=False, grey_scale_prob=0.0,
                random_rotation_degree=0, dynamic_ratio=False,
                mask_shape='square', color_mask=False, 
                color_pixel_mask=False):
        super(UNetDAE, self).__init__()
        self.in_channels = in_channels
        self.feature_scale = feature_scale
        self.is_deconv = is_deconv
        self.is_batchnorm = is_batchnorm
        # dae hyperparameters
        self.dynamic_patch = dynamic_patch
        self.grey_scale_prob = grey_scale_prob
        self.mask_ratio = mask_ratio
        self.mask_patch_size = mask_patch_size
        self.random_rotation_degree = random_rotation_degree
        self.mask_shape = mask_shape
        self.color_mask = color_mask
        self.color_pixel_mask = color_pixel_mask
        self.dynamic_ratio = dynamic_ratio

        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / self.feature_scale) for x in filters]
        # downsampling
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv1 = unetConv2(self.in_channels, filters[0], self.is_batchnorm)
        self.conv2 = unetConv2(filters[0], filters[1], self.is_batchnorm)
        self.conv3 = unetConv2(filters[1], filters[2], self.is_batchnorm)
        self.conv4 = unetConv2(filters[2], filters[3], self.is_batchnorm)
        self.center = unetConv2(filters[3], filters[4], self.is_batchnorm)
        
        if not self.random_rotation_degree:
            # upsampling
            self.up_concat4 = unetUp(filters[4], filters[3], self.is_deconv)
            self.up_concat3 = unetUp(filters[3], filters[2], self.is_deconv)
            self.up_concat2 = unetUp(filters[2], filters[1], self.is_deconv)
            self.up_concat1 = unetUp(filters[1], filters[0], self.is_deconv)
            # final conv (without any concat)
            self.final = nn.Conv2d(filters[0], n_classes, 1)
        else:
            self.final = nn.Linear(filters[4], 1)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm2d):
                init_weights(m, init_type='kaiming')

    def _get_layer_ids(self):
        layer_ids = []
        layer_ids.append('conv1')
        layer_ids.append('conv2')
        layer_ids.append('conv3')
        layer_ids.append('conv4')
        layer_ids.append('center')
        layer_ids.append('up_concat1')
        layer_ids.append('up_concat2')
        layer_ids.append('up_concat3')
        layer_ids.append('up_concat4')
        layer_ids.append('final')
        return layer_ids

    def _grey_scale(self, x):
        # Convert Input tensor x to grey scale and back to rgb according to grey_scale_prob
        p = np.random.uniform(1.e-8, 1)
        if p < self.grey_scale_prob:
            x = x[:, 0, :, :] * 0.2989 + x[:, 1, :, :] * 0.5870 + x[:, 2, :, :] * 0.1140
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
        return x

    def _random_rotation(self, x):
        x_rotated = []
        rotation_degrees = []
        for i in range(x.shape[0]):
            rotate_degree = random.uniform(-1 * self.random_rotation_degree, self.random_rotation_degree)
            x_rotated.append(TF.rotate(x[i], rotate_degree, Image.BILINEAR))
            rotation_degrees.append(rotate_degree)
        rotated = torch.stack(x_rotated)
        degrees = torch.tensor(rotation_degrees)
        # print('rotated input shape:', rotated.shape, 'rotation degrees', degrees.shape)
        return rotated.to(x.device), degrees.to(x.device)

    def _get_rotation_loss(self, x, rotation):
        fn = nn.MSELoss(reduction='none')
        loss = fn(x.view(-1), rotation).mean()
        return loss

    def _get_dae_loss(self, x, x_re, mask):
        fn = nn.MSELoss()
        target = x
        loss = fn(x_re, target)
        return loss

    def _get_x_mask(self, x):
        x = self._grey_scale(x)
        b, c, h, w = x.shape
        # print('input shape', x.shape)
        if self.dynamic_patch:
            mask_patch_size = random.randint(self.mask_patch_size[0], self.mask_patch_size[1])
        else:
            # if circle, radius
            mask_patch_size = self.mask_patch_size
        if self.dynamic_ratio:
            mask_ratio = random.uniform(self.mask_ratio[0], self.mask_ratio[1])
        else:
            mask_ratio = self.mask_ratio
        if self.color_mask:
            color_mask = torch.rand(b, c, h//mask_patch_size, w//mask_patch_size)
            color_mask = color_mask.type(torch.FloatTensor).to(x.device)
            if color_mask.shape[2] != h and color_mask.shape[3] != w:
                color_mask = F.upsample(color_mask, size=(h, w), mode='nearest')
        if self.color_pixel_mask:
            color_mask = torch.rand(b, 3, h, w).to(x.device)
        if self.mask_shape == 'square':
            mask = torch.rand(b, 1, h//mask_patch_size, w//mask_patch_size).to(x.device)
            mask = mask > mask_ratio  # larger than ratio become 1, 0 is center
            mask = mask.type(torch.FloatTensor).to(x.device)
            if mask.shape[2] != h and mask.shape[3] != w:
                mask = F.upsample(mask, size=(h, w), mode='nearest')
            # x_masked = x * mask
        elif self.mask_shape == 'circle':
            mask = torch.rand(b, 1, h//mask_patch_size, w//mask_patch_size).to(x.device)
            mask = mask > mask_ratio  # larger than ratio become 1, 0 is mask center
            mask = mask.type(torch.FloatTensor).to(x.device)
            jo_mask = mask.detach().cpu().numpy()
            jo_centers = np.argwhere(jo_mask == 0)
            for i, center in enumerate(jo_centers):
                center[2] = center[2] * mask_patch_size + mask_patch_size//2
                center[3] = center[3] * mask_patch_size + mask_patch_size//2
            if mask.shape[2] != h and mask.shape[3] != w:
                mask = create_circular_mask(b, h, w, jo_centers, radius=mask_patch_size//2)
                mask = torch.tensor(mask).type(torch.FloatTensor).to(x.device)  # .view(1, 1, h, w)

        elif self.mask_shape == 'None':
            mask = torch.ones(b, 1, h, w).type(torch.FloatTensor).to(x.device)

        if self.color_mask:
            x_masked = x * mask + (1-mask) * color_mask
        else:
            x_masked = x * mask
        return x_masked, mask

    def forward(self, inputs):
        if self.training:
            if self.random_rotation_degree:
                x, rotation_degree = self._random_rotation(inputs)
            else:
                x, mask = self._get_x_mask(inputs)
        else:
            x = inputs
        conv1 = self.conv1(x)           # 16*512*512
        maxpool1 = self.maxpool(conv1)       # 16*256*256
        
        conv2 = self.conv2(maxpool1)         # 32*256*256
        maxpool2 = self.maxpool(conv2)       # 32*128*128

        conv3 = self.conv3(maxpool2)         # 64*128*128
        maxpool3 = self.maxpool(conv3)       # 64*64*64

        conv4 = self.conv4(maxpool3)         # 128*64*64
        maxpool4 = self.maxpool(conv4)       # 128*32*32

        center = self.center(maxpool4)       # 256*32*32

        if self.random_rotation_degree:
            x = center.mean(dim=[2, 3])
            x = x.view(x.size(0), -1)
            out = self.final(x)
            # print('before loss calculation:', out.shape, type(out))
            loss = self._get_rotation_loss(out, rotation_degree)
            return loss, out, rotation_degree
        else:
            up4 = self.up_concat4(center,conv4)  # 128*64*64
            up3 = self.up_concat3(up4,conv3)     # 64*128*128
            up2 = self.up_concat2(up3,conv2)     # 32*256*256
            up1 = self.up_concat1(up2,conv1)     # 16*512*512

            final = self.final(up1)

        if self.training:
            loss = self._get_dae_loss(inputs, final, mask)
            return loss, final, mask
        return final


# if __name__ == '__main__':
#     print('#### Test Case ###')
#     from torch.autograd import Variable
#     model = UNet().cuda()
#     from thop import profile
#     profile_inputs = (torch.rand(16,3,304,304).cuda(),)
#     flops, params = profile(model, inputs=profile_inputs, verbose=False)
#     print(flops / 1e6, params / 1e6)

#     # x = Variable(torch.rand(2,1,64,64)).cuda()
    
#     param = count_param(model)
#     # y = model(x)
#     # print('Output shape:',y.shape)
#     print('UNet totoal parameters: %.2fM (%d)'%(param/1e6,param))


# if __name__ == '__main__':
#     print('#### Test Case ###')
#     from torch.autograd import Variable
#     x = Variable(torch.rand(2,1,64,64)).cuda()
#     model = UNet_Nested().cuda()
#     param = count_param(model)
#     y = model(x)
#     print('Output shape:',y.shape)
#     print('UNet++ totoal parameters: %.2fM (%d)'%(param/1e6,param))
