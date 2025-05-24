import logging
import os
import numpy as np
import torch
import json
import math
from tabulate import tabulate
from scipy.spatial.distance import cdist
from torch.utils.data import DataLoader
np.seterr(divide='ignore', invalid='ignore')

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


def param_groups_lrd(model, weight_decay=0.05, no_weight_decay_list=[], layer_decay=.75):
    if model.__class__.__name__ != 'ViTDeeplabV3':
        layer_ids = model._get_layer_ids()
        layer_scales = list(layer_decay ** (len(layer_ids) - i - 1) for i in range(len(layer_ids)+1))
        param_groups = {}
        param_group_names = {}
        used = []
        for n, p in model.named_parameters():
            for i, layer_name in enumerate(layer_ids):
                if layer_name in n and n not in used and not n[len(layer_name)].isdigit():
                    this_scale = layer_scales[i]
                    if layer_name not in param_groups:
                        param_groups[layer_name] = {
                            "lr_scale": this_scale,
                            "weight_decay": weight_decay,
                            "params": [p],
                        }
                        param_group_names[layer_name] = {
                            "lr_scale": this_scale,
                            "weight_decay": weight_decay,
                            "params": [n],
                        }
                    else:
                        param_groups[layer_name]['params'].append(p)
                        param_group_names[layer_name]['params'].append(n)
                    used.append(n)
    else:
        param_groups = {}
        param_group_names = {}
        num_layers = len(model.blocks) + 1
        layer_scales = list(layer_decay ** (num_layers - i) for i in range(num_layers + 1))

        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue

            # no decay: all 1D parameters and model specific ones
            if p.ndim == 1 or n in no_weight_decay_list:
                g_decay = "no_decay"
                this_decay = 0.
            else:
                g_decay = "decay"
                this_decay = weight_decay

            layer_id = get_layer_id_for_vit(n, num_layers)
            group_name = "layer_%d_%s" % (layer_id, g_decay)

            if group_name not in param_group_names:
                this_scale = layer_scales[layer_id]

                param_group_names[group_name] = {
                    "lr_scale": this_scale,
                    "weight_decay": this_decay,
                    "params": [],
                 }
                param_groups[group_name] = {
                    "lr_scale": this_scale,
                    "weight_decay": this_decay,
                    "params": [],
                 }

            param_group_names[group_name]["params"].append(n)
            param_groups[group_name]["params"].append(p)
    print("parameter groups: \n%s" % json.dumps(param_group_names, indent=2))
    return list(param_groups.values())


def get_layer_id_for_vit(name, num_layers):
    """
    Assign a parameter with its layer id
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L33
    """
    if name in ['cls_token', 'pos_embed']:
        return 0
    elif name.startswith('patch_embed'):
        return 0
    elif name.startswith('blocks'):
        return int(name.split('.')[1]) + 1
    else:
        return num_layers


def format_evaluate_results_v2(hist, epoch=0, iou_per_scale=[1], eps=1e-8, id2cat=None):
    """
    If single scale:
       just print results for default scale
    else
       print all scale results

    Inputs:
    hist = histogram for default scale
    iu = IOU for default scale
    iou_per_scale = iou for all scales
    row=gt
    column=pd
    """
    iu, _, _, _ = calculate_iou(hist)
    if id2cat is not None:
        pass
    else:
        id2cat = {i: i for i in range(len(iu))}

    pixels_per_class = hist.sum(axis=0)
    predicts_per_class = hist.sum(axis=1)

    iu_FP = hist.sum(axis=0) - np.diag(hist)
    iu_FN = hist.sum(axis=1) - np.diag(hist)
    iu_TP = np.diag(hist)

    header = ['Id', 'label']
    header.extend(['iU_{}'.format(scale) for scale in iou_per_scale])
    header.extend(['TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])

    tabulate_data = []

    for class_id in range(len(iu)):
        class_data = []
        class_data.append(class_id)
        class_name = "{}".format(id2cat[class_id]) if class_id in id2cat else ''
        class_data.append(class_name)
        for scale in iou_per_scale:
            class_data.append(iu[class_id] * 100)
        total_pixels = hist.sum()
        # Jojo good, Jojo beautiful
        class_data.append(100 * iu_TP[class_id] / pixels_per_class[class_id])
        class_data.append(100 * iu_FP[class_id] / pixels_per_class[class_id])
        class_data.append(100 * iu_FN[class_id] / predicts_per_class[class_id])
        precision = iu_TP[class_id] / (iu_TP[class_id] + iu_FP[class_id] + eps)
        class_data.append(precision)
        recall = iu_TP[class_id] / (iu_TP[class_id] + iu_FN[class_id] + eps)
        class_data.append(recall)
        class_data.append(2*precision*recall/(precision+recall))
        tabulate_data.append(class_data)

    return str(tabulate((tabulate_data), headers=header, floatfmt='1.2f'))


def format_evaluate_results(hist, iu, epoch=0, iou_per_scale=[1], eps=1e-8, id2cat=None):
    """
    If single scale:
       just print results for default scale
    else
       print all scale results

    Inputs:
    hist = histogram for default scale
    iu = IOU for default scale
    iou_per_scale = iou for all scales
    row=gt
    column=pd
    """
    if id2cat is not None:
        pass
    else:
        id2cat = {i: i for i in range(len(iu))}

    pixels_per_class = hist.sum(axis=0)
    predicts_per_class = hist.sum(axis=1)

    iu_FP = hist.sum(axis=0) - np.diag(hist)
    iu_FN = hist.sum(axis=1) - np.diag(hist)
    iu_TP = np.diag(hist)
    dice = 2 * iu_TP / (2 * iu_TP + iu_FP + iu_FN + 1e-7)

    header = ['Id', 'label']
    header.extend(['iU_{}'.format(scale) for scale in iou_per_scale])
    header.extend(['Dice', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])

    tabulate_data = []

    for class_id in range(len(iu)):
        class_data = []
        class_data.append(class_id)
        class_name = "{}".format(id2cat[class_id]) if class_id in id2cat else ''
        class_data.append(class_name)
        for scale in iou_per_scale:
            class_data.append(iu[class_id] * 100)
        total_pixels = hist.sum()
        class_data.append(dice[class_id] * 100)
        class_data.append(100 * iu_TP[class_id] / pixels_per_class[class_id])
        class_data.append(100 * iu_FP[class_id] / pixels_per_class[class_id])
        class_data.append(100 * iu_FN[class_id] / predicts_per_class[class_id])
        precision = iu_TP[class_id] / (iu_TP[class_id] + iu_FP[class_id] + eps)
        class_data.append(precision)
        recall = iu_TP[class_id] / (iu_TP[class_id] + iu_FN[class_id] + eps)
        class_data.append(recall)
        class_data.append(2*precision*recall/(precision+recall))
        tabulate_data.append(class_data)

    return str(tabulate((tabulate_data), headers=header, floatfmt='1.2f'))


def fast_hist(pred, gtruth, num_classes):
    # mask indicates pixels we care about
    mask = (gtruth >= 0) & (gtruth < num_classes)
    hist = np.bincount(num_classes * gtruth[mask].astype(int) + pred[mask],
                       minlength=num_classes ** 2)
    hist = hist.reshape(num_classes, num_classes)
    return hist


def calculate_iou(hist_data, eps=1e-8):
    acc = np.diag(hist_data).sum() / hist_data.sum()
    acc_cls = np.diag(hist_data) / hist_data.sum(axis=1)
    acc_cls = np.nanmean(acc_cls)
    divisor = hist_data.sum(axis=1) + hist_data.sum(axis=0) - \
        np.diag(hist_data)
    iu = np.diag(hist_data) / divisor
    iu_FP = hist_data.sum(axis=0) - np.diag(hist_data)
    iu_FN = hist_data.sum(axis=1) - np.diag(hist_data)
    iu_TP = np.diag(hist_data)
    precision = iu_TP.sum() / (iu_TP + iu_FP + eps).sum()
    recall = iu_TP.sum() / (iu_TP + iu_FN + eps).sum()
    f1 = 2*precision*recall/(precision+recall)
    return iu, acc, acc_cls, f1

def calculate_iou_dice(hist_data, eps=1e-8):
    acc = np.diag(hist_data).sum() / hist_data.sum()
    acc_cls = np.diag(hist_data) / hist_data.sum(axis=1)
    acc_cls = np.nanmean(acc_cls)
    divisor = hist_data.sum(axis=1) + hist_data.sum(axis=0) - \
        np.diag(hist_data)
    iu = np.diag(hist_data) / divisor
    iu_FP = hist_data.sum(axis=0) - np.diag(hist_data)
    iu_FN = hist_data.sum(axis=1) - np.diag(hist_data)
    iu_TP = np.diag(hist_data)
    precision = iu_TP.sum() / (iu_TP + iu_FP + eps).sum()
    recall = iu_TP.sum() / (iu_TP + iu_FN + eps).sum()
    f1 = 2*precision*recall/(precision+recall)
    dice = 2 * iu_TP / (2 * iu_TP + iu_FP + iu_FN + 1e-7)
    # Ignore classes with no ground truth pixels (denominator = 0)
    valid_classes = iu_TP + iu_FN > 0
    mean_iou = np.mean(iu[valid_classes])
    mean_dice = np.mean(dice[valid_classes])
    return iu, dice, mean_iou, mean_dice


def setup_logger(name, log_file, level=logging.INFO):
    """To setup as many loggers as you want"""
    formatter = logging.Formatter('%(asctime)s %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    # logger.addHandler(console_handler)
    return logger


def log_display(epoch, global_step, time_elapse, **kwargs):
    display = 'epoch=' + str(epoch) + \
              ' global_step=' + str(global_step)
    for key, value in kwargs.items():
        if type(value) == str:
            display = ' ' + key + '=' + value
        else:
            display += ' ' + str(key) + '=%.6f' % value
    display += ' time=%.2fit/s' % (1. / time_elapse)
    return display


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)

    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].float().sum()
        res.append(correct_k.mul_(1/batch_size))
    return res


def count_parameters_in_MB(model):
    return sum(np.prod(v.size()) for name, v in model.named_parameters() if "auxiliary_head" not in name)/1e6


def build_dirs(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return


def adjust_learning_rate(optimizer, epoch, configs):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < configs.warmup_epochs:
        lr = configs.lr * epoch / configs.warmup_epochs
    elif 'lr_schdule' in configs and configs.lr_schdule == 'milestone':
        milestones = [int(s*configs.epochs)for s in [0.75, 0.95, 1.0]]
        if epoch < milestones[0]:
            lr = configs.lr
        elif epoch >= milestones[0] and epoch < milestones[1]:
            lr = configs.lr * 0.1
        else:
            lr = configs.lr * 0.01
    else:
        lr = configs.min_lr + (configs.lr - configs.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - configs.warmup_epochs) / (configs.epochs - configs.warmup_epochs)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.max = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.max = max(self.max, val)


def onehot(size, target):
    vec = torch.zeros(size, dtype=torch.float32)
    vec[target] = 1.
    return vec


def rand_bbox(size, lam):
    if len(size) == 4:
        W = size[2]
        H = size[3]
    elif len(size) == 3:
        W = size[1]
        H = size[2]
    else:
        raise Exception

    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int(W * cut_rat)
    cut_h = np.int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


class SegmentationEvaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2)

    def Pixel_Accuracy(self):
        Acc = np.diag(self.confusion_matrix).sum() / self.confusion_matrix.sum()
        return Acc

    def Pixel_Accuracy_Class(self):
        Acc = np.diag(self.confusion_matrix) / self.confusion_matrix.sum(axis=1)
        Acc = np.nanmean(Acc)
        return Acc

    def Mean_Intersection_over_Union(self):
        MIoU = np.diag(self.confusion_matrix) / (
                    np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0)
                    - np.diag(self.confusion_matrix))
        MIoU = np.nanmean(MIoU)
        return MIoU

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = np.sum(self.confusion_matrix, axis=1) / np.sum(self.confusion_matrix)
        iu = np.diag(self.confusion_matrix) / (
                    np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0)
                    - np.diag(self.confusion_matrix))

        FWIoU = (freq[freq > 0] * iu[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
