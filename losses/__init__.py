import mlconfig
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
from losses.ntx_ent_loss import NTXentLoss, NTXentLossV2
from losses.ntxent import NTXentLossJoJoB
from losses.other_loss import get_tp_fp_fn
mlconfig.register(torch.nn.CrossEntropyLoss)
mlconfig.register(torch.nn.MSELoss)
mlconfig.register(NTXentLoss)
mlconfig.register(NTXentLossV2)
mlconfig.register(torch.nn.BCEWithLogitsLoss)
mlconfig.register(NTXentLossJoJoB)
# https://github.com/clcarwin/focal_loss_pytorch


if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

class CrossEntropyLoss2d(torch.nn.Module):
    """
    Cross Entroply NLL Loss
    """

    def __init__(self, weight=None, ignore_index=255,
                 reduction='mean'):
        super(CrossEntropyLoss2d, self).__init__()
        if weight is not None:
            self.weight = torch.Tensor(weight)
        else:
            self.weight = None
        self.nll_loss = torch.nn.NLLLoss(reduction=reduction,
                                         ignore_index=ignore_index)

    def forward(self, inputs, targets, do_rmi=None):
        if self.weight is not None:
            self.nll_loss.weight = self.weight
        return self.nll_loss(F.log_softmax(inputs, dim=1), targets)




# class FocalLoss(torch.nn.Module):
#     """
#     alpha (float): Weighting factor in range (0,1) to balance
#                 positive vs negative examples or -1 for ignore. 
#                 Default: ``0.25``.
#     gamma (float): Exponent of the modulating factor (1 - p_t) to
#                 balance easy vs hard examples. 
#                 Default: ``2``.
#     """
#     def __init__(self, gamma=2, alpha=0.25, size_average=True, weight=None):
#         super(FocalLoss, self).__init__()
#         self.weight = weight
#         self.gamma = gamma
#         self.alpha = alpha
#         if isinstance(alpha,(float,int)): self.alpha = torch.Tensor([alpha,1-alpha])
#         if isinstance(alpha,list): self.alpha = torch.Tensor(alpha)
#         self.size_average = size_average

#     def forward(self, input, target):
#         if input.dim()>2:
#             input = input.view(input.size(0),input.size(1),-1)  # N,C,H,W => N,C,H*W
#             input = input.transpose(1,2)    # N,C,H*W => N,H*W,C
#             input = input.contiguous().view(-1,input.size(2))   # N,H*W,C => N*H*W,C
#         target = target.view(-1,1) 

#         logpt = F.log_softmax(input)
#         logpt = logpt.gather(1,target)
#         logpt = logpt.view(-1)
#         pt = Variable(logpt.data.exp())

#         if self.alpha is not None:
#             # print('alpha before:', self.alpha.shape, self.alpha)
#             if self.alpha.type()!=input.data.type():
#                 self.alpha = self.alpha.type_as(input.data)
#             logpt = logpt * Variable(self.alpha[0])

#         loss = -1 * (1-pt)**self.gamma * logpt
#         if self.size_average: return loss.mean()
#         else: return loss.sum()

class FocalLoss(torch.nn.Module):
    '''
        https://github.com/clcarwin/focal_loss_pytorch/blob/master/focalloss.py
    '''

    def __init__(self, gamma=0.5, alpha=None, weight=None, size_average=True, ignore_index=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1-alpha])
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average
        self.ignore_index = ignore_index
        self.weight = weight
        self.ce_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)

    def forward(self, input, target):
        logpt = -self.ce_fn(input, target)
        pt = torch.exp(logpt)
        loss = -((1 - pt) ** self.gamma) * logpt
        return loss





class DiceLossV2(nn.Module):
    def __init__(self, scale=1.0, smooth=1., num_classes=20, ignore_index=None):
        super(DiceLossV2, self).__init__()
        self.scale = scale
        self.smooth = smooth
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, x, gt):
        pred = F.softmax(x, dim=1)
        y_onehot = torch.nn.functional.one_hot(gt, self.num_classes)
        y_onehot = y_onehot.permute(0, 3, 1, 2).float()
        y_onehot = y_onehot.to(device)
        numerator = torch.sum(pred*y_onehot, dim=1)
        denominator = torch.sum(torch.pow(pred, 2) + torch.pow(y_onehot, 2), dim=1)
        dice = 1 - 2 * numerator / denominator
        return self.scale * dice.mean()


class NormalizedFocalLoss(torch.nn.Module):
    def __init__(self, scale=1.0, alpha=None, gamma=0.5, 
                 weight=None, num_classes=10, size_average=True, ignore_index=None):
        super(NormalizedFocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.size_average = size_average
        self.num_classes = num_classes
        self.scale = scale
        self.weight = weight
        self.ignore_index = ignore_index
        if self.ignore_index is not None:
            if self.ignore_index >= self.num_classes:
                self.ignore_index = None
                # raise ValueError("ignore_index should be less than num_classes.")
            

    def forward(self, input, target):
        # input shape: [4, 27, 432, 784] target [4, 432, 784]
        label_one_hot = torch.nn.functional.one_hot(target, self.num_classes)
        # label_one_hot shape: [4, 432, 784, 27]
        label_one_hot = label_one_hot * self.weight if self.weight is not None else label_one_hot
        label_one_hot = label_one_hot.permute(0, 3, 1, 2).float()
        label_one_hot = label_one_hot.to(device)
        logpt = F.log_softmax(input, dim=1)
        # logpt shape: [4, 27, 432, 784]
        
        normalizor = torch.sum(-1 * (1 - logpt.exp()) ** self.gamma * logpt, dim=1).view(input.shape[0], 1, input.shape[2], input.shape[3])
        normalizor = normalizor.repeat(1, self.num_classes, 1, 1)

        logpt = logpt * label_one_hot
        pt = torch.autograd.Variable(logpt.exp(), requires_grad=True)
        loss = -1 * (1-pt)**self.gamma * logpt
        loss = self.scale * loss / normalizor

        # ignore labels
        if self.ignore_index is not None:
            loss[:, torch.arange(self.ignore_index, self.ignore_index+1), :, :] = 0
        del normalizor
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


class SoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin=None, batch_dice=True, do_bg=True, smooth=1.,
                 square=False, ignore_index=None, num_classes=20):
        """
        paper: https://arxiv.org/pdf/1606.04797.pdf
        """
        super(SoftDiceLoss, self).__init__()

        self.square = square
        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.num_classes = num_classes

    def forward(self, x, y, loss_mask=None):
        shp_x = x.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        x = F.softmax(x, dim=1)

        tp, fp, fn = get_tp_fp_fn(x, y, self.num_classes, axes, 
                                  loss_mask, self.square, 
                                  ignore_index=self.ignore_index)
        dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]

        dc = dc.mean()
        return 1-dc


class NFLandDice(torch.nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, num_classes=10, 
                 gamma=0.5, weight=None, size_average=True, 
                 ignore_index=None, ignore_index_dice=None):
        super(NFLandDice, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.nfl = NormalizedFocalLoss(scale=1.0, gamma=gamma, weight=weight, num_classes=num_classes, ignore_index=ignore_index)
        self.dice = SoftDiceLoss(apply_nonlin=F.softmax, batch_dice=True, do_bg=True, num_classes=num_classes,
                                 smooth=1., square=False, ignore_index=ignore_index_dice)

    def forward(self, pred, labels):
        return self.alpha * self.nfl(pred, labels) + self.beta * self.dice(pred, labels)

mlconfig.register(CrossEntropyLoss2d)
mlconfig.register(FocalLoss)
mlconfig.register(DiceLossV2)
mlconfig.register(NormalizedFocalLoss)
mlconfig.register(SoftDiceLoss)
mlconfig.register(NFLandDice)

# if __name__ == '__main__':
#     print('#### Test Case ###')
    
#     maxe = 0
#     import random
#     x = torch.rand(10, 5, 4, 4)
#     x = Variable(x.cuda())
#     l = torch.randint(5, (10, 4, 4))
#     l = Variable(l.cuda())

#     output0 = FocalLoss(gamma=0, alpha=1)(x,l)
#     output1 = torch.nn.CrossEntropyLoss()(x,l)
#     a = output0
#     b = output1
#     if abs(a-b)>maxe: maxe = abs(a-b)
#     print(a, b, maxe)


