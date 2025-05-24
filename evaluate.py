import argparse
import mlconfig
import torch
import random
import numpy as np
import network
import datasets
import losses
import time
import util
import sys
import os
import misc
from exp_mgmt import ExperimentManager
from collections import OrderedDict
import torchvision.transforms as standard_transforms
from PIL import Image


if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


parser = argparse.ArgumentParser(description='SurgicalSeg')
# General Options
parser.add_argument('--seed', type=int, default=0, help='seed')
# Experiment Options
parser.add_argument('--exp_name', default='deeplabv3_rn101', type=str,
                    help='Name of the experiment, config yaml filename')
parser.add_argument('--exp_path', default='experiments',
                    type=str, help='Path to the experiment folder')
parser.add_argument('--exp_config', default='configs/SVHM_finalised',
                    type=str, help='Path to the config file folder')
parser.add_argument('--load_model', action='store_true', default=False,
                    help='Load model weights from last epoch checkpoint')
parser.add_argument('--load_best_model', action='store_true', default=False,
                    help='Load model weights from best epoch checkpoint')
parser.add_argument('--save_predictions', action='store_true', default=False,
                    help='Save predicted masks')

# distributed training parameters


def save_model(prefix=''):
    # Save model
    if misc.get_rank() == 0:
        exp.save_state(model, '{}model_state_dict'.format(prefix))
        exp.save_state(optimizer, '{}optimizer_state_dict'.format(prefix))


@torch.no_grad()
def evaluate(save_predictions, loader):
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="")
    hist_total = None
    for no, val_data in enumerate(loader):
        # Prepare batch data
        if len(val_data) == 2:
            images, labels = val_data
        elif len(val_data) == 4:
            images, labels, image_name, scale_float = val_data
        elif len(val_data) == 3:
            images, image_name, scale_float = val_data
            labels = None
        images = images.to(device)
        if labels is not None:
            labels = labels.to(device)
            print('labels', labels)

        output_dict = model(images)
        if type(output_dict) is dict:
            out = output_dict['pred']
        else:
            out, _ = output_dict
        if hasattr(criterion, 'weight'):
            if criterion.weight is not None:
                criterion.weight = criterion.weight.to(device)
        print('out.shape', out.shape)
        output_data = torch.nn.functional.softmax(out, dim=1).cpu().data
        max_probs, predictions = output_data.max(1)
        hist = util.fast_hist(predictions.cpu().numpy().flatten(),
                              labels.cpu().numpy().flatten(),
                              exp.config.num_classes)
        iu, acc, acc_cls, f1 = util.calculate_iou(hist)
        iou, dice, mean_iou, mean_dice = util.calculate_iou_dice(hist)
        miou = np.nanmean(iu)
        mf1 = np.nanmean(f1)
        # Update Meters
        batch_size = images.size(0) * images.size(2) * images.size(3)
        metric_logger.update(acc=acc, n=batch_size)
        metric_logger.update(acc_cls=acc_cls, n=batch_size)
        metric_logger.update(miou=mean_iou, n=batch_size)
        metric_logger.update(mf1=mf1, n=batch_size)
        metric_logger.update(mdice=mean_dice, n=batch_size)

        if hist_total is None:
            hist_total = hist
        else:
            hist_total += hist

    # hist_total = misc.all_reduce_sum(hist_total).detach().cpu().numpy()
    # metric_logger.synchronize_between_processes()
    payload = None
    miou = np.nanmean(iu)
    mf1 = np.nanmean(f1)
    print('miou', miou, 'mf1', mf1)
    id2cat = data.train_set.id_to_cls_name if hasattr(data.train_set, 'id_to_cls_name') else None
    table_results = util.format_evaluate_results(hist_total, iu, epoch=0, id2cat=id2cat)
    print('\033[33m\n %s \033[0m' % (table_results))
    print('\033[33mVal Acc: %.4f \033[0m' % (acc))
    print('\033[33mVal Acc CLS: %.4f \033[0m' % (acc_cls))
    print('\033[33mVal MIoU v2: %.4f \033[0m' % (miou))
    print('\033[33mVal MDICE v2: %.4f \033[0m' % (mean_dice))
    print('\033[33mVal MF1 v2: %.4f \033[0m' % (mf1))
    # print('saving predictions', predictions.shape, predictions)
        
        # """
        # save predictions
        # """
        # if save_predictions:
        #     print('saving predictions in', pred_comp_dir)
        #  ########
        #     temp = predictions.numpy()
        #     temp_mask = labels.numpy()
                                
        #     for i, p in enumerate(temp):

        #         p = data.test_set.colorize_mask(p)
        #         prediction_pil = p.convert('RGB')
                
        #         pred_fig = prediction_pil.save(os.path.join(pred_dir, image_name[i]+'.png'))
        #         input_image = standard_transforms.ToPILImage()(images[i])
        #         input_image = input_image.convert("RGB")
        #         composited = Image.blend(input_image, prediction_pil, 0.4)
        #         composited_fig = composited.save(os.path.join(pred_comp_dir, image_name[i]+'.png'))

        #         p = np.asarray(composited)
        #         p = torch.tensor(p).permute(2, 0, 1).float() / 255.0
        #         # predicts.append(p)
            
        #     for i in range(len(images)):
        #         input_image = standard_transforms.ToPILImage()(images[i])
        #         input_image = input_image.convert("RGB")
        #         image_fig = input_image.save(os.path.join(img_dir, image_name[i]+'.png'))
        #         if labels is not None:
        #             mask_dir = os.path.join(exp_dir, 'masks')
        #             mask_comp_dir = os.path.join(exp_dir, 'mask_compositions')
        #             if not os.path.exists(mask_dir):
        #                 os.makedirs(mask_dir)
        #             if not os.path.exists(mask_comp_dir):
        #                 os.makedirs(mask_comp_dir)
        #             mask = data.test_set.colorize_mask(temp_mask[i])
        #             mask = mask.convert("RGB")
        #             composited_mask = Image.blend(input_image, mask, 0.4)
        #             mask = mask.save(os.path.join(mask_dir, image_name[i]+'.png'))
        #             composited_mask_fig = composited_mask.save(os.path.join(mask_comp_dir, image_name[i]+'.png'))
            
        #     #########
        #     print(no+1, 'prediction saved!')



def main():
    # Set Global Vars
    global model, optimizer, criterion, scaler
    global train_loader, test_loader, val_loader, data
    global logger, start_epoch, global_step, best_metric
    global img_dir, mask_dir, mask_comp_dir, pred_dir, pred_comp_dir, exp_dir

    # Set up Experiments
    logger = exp.logger
    config = exp.config
    epoch=0

    # Set up Save Folders
    # if not os.path.exists(config.save_dir):
    #     os.makedirs(config.save_dir)

    # exp_dir = os.path.join(config.save_dir, config.save_folder)
    # if not os.path.exists(exp_dir):
    #     os.makedirs(exp_dir)
           
    # img_dir = os.path.join(exp_dir, 'images')
    # pred_dir = os.path.join(exp_dir, 'predictions')
    # pred_comp_dir = os.path.join(exp_dir, 'pred_composition')
    
    # if not os.path.exists(img_dir):
    #     os.makedirs(img_dir)

    # if not os.path.exists(pred_dir):
    #     os.makedirs(pred_dir)
    # if not os.path.exists(pred_comp_dir):
    #     os.makedirs(pred_comp_dir)

    # Prepare Data
    data = config.dataset(exp, seed=args.seed)
    if misc.get_rank() == 0:
        logger.info('Train size %d' % len(data.train_set))
        logger.info('Val size %d' % len(data.val_set))
        logger.info('Test size %d' % len(data.test_set))

    sampler_train = torch.utils.data.RandomSampler(data.train_set)
    sampler_val = torch.utils.data.SequentialSampler(data.val_set)
    sampler_test = torch.utils.data.SequentialSampler(data.test_set)

    loader = data.get_loader(train_sampler=sampler_train, val_sampler=sampler_val, test_sampler=sampler_test)
    train_loader, val_loader, test_loader = loader

    # Prepare Model and loss func
    if hasattr(exp.config, 'amp') and exp.config.amp:
        scaler = torch.cuda.amp.GradScaler() 
    else:
        scaler = None
    model = config.model().to(device)
    optimizer = config.optimizer(model.parameters())
    criterion = config.criterion()
    # print(model)

    start_epoch = 0
    global_step = 0
    best_epoch = 0
    best_val_metric = 0
    best_test_epoch = 0
    best_test_metric = 0

    # # Load pretrain weights
    # if 'pretrain_weight' in exp.config:
    #     model = model.to('cpu')
    #     state_dict = torch.load(exp.config.pretrain_weight, map_location='cpu')
    #     new_state_dict = OrderedDict()
    #     for k, v in state_dict.items():
    #         if k.startswith('module.'):
    #             remove_l = len('module.')
    #             name = k[remove_l:]  # remove encoder.
    #             # if name.startswith('fc') or name.startswith('final') or name.startswith('final.6') or name.startswith('decoder_pred'):
    #                 # Ignore FC
    #                 # continue
    #             if 'pos_embed' in name:
    #                 # Ignore pos_embed
    #                 continue
    #             else:
    #                 new_state_dict[name] = v
    #     msg = model.load_state_dict(new_state_dict, strict=False)
    #     if misc.get_rank() == 0:
    #         logger.info(msg)
    #         print(msg)
    #     del new_state_dict, state_dict
    #     # Adjust Layer Decays
    #     model = model.to(device)
    #     param_groups = util.param_groups_lrd(model, weight_decay=exp.config.weight_decay,
    #                                          layer_decay=exp.config.layer_decay)
    #     optimizer = config.optimizer(param_groups)
    #     # Init Finetune weights
    #     model.finetune()

    # Resume: Load models
    if args.load_model:
        exp_stats = exp.load_epoch_stats()
        start_epoch = exp_stats['epoch'] + 1
        global_step = exp_stats['global_step'] + 1
        model = exp.load_state(model, 'model_state_dict')
        # optimizer = exp.load_state(optimizer, 'optimizer_state_dict')
        # best_metric = exp_stats['best_metric']
        best_epoch = exp_stats['best_epoch']

    # Epoch Test
    if misc.get_rank() == 0:
        logger.info("="*20 + "Test Epoch %d" % (epoch) + "="*20)

    evaluate(args.save_predictions, test_loader)
        
    return


if __name__ == '__main__':
    global exp
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    # Setup Experiment
    config_filename = os.path.join(args.exp_config, args.exp_name+'.yaml')
    experiment = ExperimentManager(exp_name=args.exp_name,
                                   exp_path=args.exp_path,
                                   config_file_path=config_filename)
    if misc.get_rank() == 0:
        logger = experiment.logger
        logger.info("PyTorch Version: %s" % (torch.__version__))
        logger.info("Python Version: %s" % (sys.version))
        if torch.cuda.is_available():
            device_list = [torch.cuda.get_device_name(i)
                           for i in range(0, torch.cuda.device_count())]
            logger.info("GPU List: %s" % (device_list))
        for arg in vars(args):
            logger.info("%s: %s" % (arg, getattr(args, arg)))
        for key in experiment.config:
            logger.info("%s: %s" % (key, experiment.config[key]))
        logger.info("World Size: %d" % (misc.get_world_size()))
    start = time.time()
    exp = experiment
    main()
    end = time.time()
    cost = end - start
    if misc.get_rank() == 0:
        payload = "Running Cost %.4f sec" % cost
        logger.info(payload)
        print(payload)
