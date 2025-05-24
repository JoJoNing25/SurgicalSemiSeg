import argparse
import mlconfig
import torch
import numpy as np
import network
import datasets
import losses
import time
import util
import sys
import os
import misc
import timm.optim.optim_factory as optim_factory
from exp_mgmt import ExperimentManager

if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

parser = argparse.ArgumentParser(description='JomiSegmentation')
# General Options
parser.add_argument('--seed', type=int, default=0, help='seed')
# Experiment Options
parser.add_argument('--exp_name', default='deeplabv3_rn101', type=str,
                    help='Name of the experiment, config yaml filename')
parser.add_argument('--exp_path', default='experiments',
                    type=str, help='Path to the experiment folder')
parser.add_argument('--exp_config', default='configs/lc_supervised',
                    type=str, help='Path to the config file folder')
parser.add_argument('--load_model', action='store_true', default=False,
                    help='Load model weights from last epoch checkpoint')
parser.add_argument('--load_best_model', action='store_true', default=False,
                    help='Load model weights from best epoch checkpoint')
parser.add_argument('--ddp', action='store_true', default=False)
# distributed training parameters
parser.add_argument('--dist_eval', action='store_true', default=False)
parser.add_argument('--world_size', default=1, type=int,
                    help='number of distributed processes')
parser.add_argument('--local_rank', default=-1, type=int)
parser.add_argument('--dist_on_itp', action='store_true')
parser.add_argument('--dist_url', default='env://',
                    help='url used to set up distributed training')
parser.add_argument('--resume_epoch', default=17, type=int,
                    help='number of distributed processes')
parser.add_argument('--resume_step', default=341350, type=int,
                    help='number of distributed processes')


def save_model(is_best=False):
    # Save model
    if misc.get_rank() == 0:
        exp.save_state(model, 'model_state_dict')
        exp.save_state(optimizer, 'optimizer_state_dict')
        if is_best:
            exp.save_state(model, 'best_model_state_dict')
            exp.save_state(optimizer, 'best_optimizer_state_dict')

def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def train(epoch):
    global global_step
    # Set training metric meters
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))

    # Training
    model.train()
    if args.ddp:
        train_loader.sampler.set_epoch(epoch)

    for i, data in enumerate(train_loader):
        start = time.time()
        # Adjust Learning Rate
        util.adjust_learning_rate(optimizer, i / len(train_loader) + epoch, exp.config)
        # Prepare batch data
        if len(data) == 2:
            images, _ = data
        elif len(data) == 4:
            images, _, image_name, scale_float = data

        images = images.to(device)

        # Training
        batch_size = images.shape[0]
        model.zero_grad()
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            loss, out, mask = model(images)

        # # Optimize
        # loss.backward()
        # optimizer.step()

        # Optimize
        if scaler is not None:
            scaler.scale(loss).backward()
            if hasattr(exp.config, 'grad_clip'):
                # we should unscale the gradients of optimizer's assigned params if do gradient clipping
                scaler.unscale_(optimizer)
                if hasattr(exp.config, 'grad_clip'):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), exp.config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if hasattr(exp.config, 'grad_clip'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), exp.config.grad_clip)
            optimizer.step()  
        
        # Calculate metrics
        loss = loss.item()

        # Update Meters
        metric_logger.update(loss=loss, n=batch_size)

        if not random_rotation_degree:
            l1_dist = torch.abs(out-images).sum(dim=[1, 2, 3]).mean(dim=0).item()
            metric_logger.update(l1_dist=l1_dist, n=batch_size)

            # Write to Tensorboard
            if misc.get_rank() == 0:
                exp.tb_logger.add_scalar('train/loss', loss, global_step)
                exp.tb_logger.add_scalar('train/l1_dist', l1_dist, global_step)

        else:
            # Write to Tensorboard
            if misc.get_rank() == 0:
                exp.tb_logger.add_scalar('train/loss', loss, global_step)

        # track LR
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        # Log results
        end = time.time()
        time_used = end - start
        if global_step % exp.config.log_frequency == 0:
            metric_logger.synchronize_between_processes()
            loss = misc.all_reduce_mean(loss)
            if misc.get_rank() == 0:
                payload = {
                    "loss": loss,
                    "loss_avg": metric_logger.meters['loss'].avg,
                    "min_lr": min_lr,
                    'max_lr': max_lr,
                }
                if not random_rotation_degree:
                    payload["l1_dist"]: metric_logger.meters['l1_dist'].avg

                display = util.log_display(epoch=epoch,
                                           global_step=global_step,
                                           time_elapse=time_used,
                                           **payload)
                logger.info(display)

        # Update Global Step
        global_step += 1

    metric_logger.synchronize_between_processes()
    if not random_rotation_degree:
        payload = {
            'epoch': epoch,
            "loss_avg": metric_logger.meters['loss'].avg,
            "miou_avg": metric_logger.meters['l1_dist'].avg,
            "min_lr": min_lr,
            'max_lr': max_lr,
        }
    else:
        payload = {
            'epoch': epoch,
            "loss_avg": metric_logger.meters['loss'].avg,
            "min_lr": min_lr,
            'max_lr': max_lr,
        }
    return payload


def main():
    # Set Global Vars
    global model, optimizer, criterion, model_without_ddp, random_rotation_degree, scaler
    global train_loader, test_loader, val_loader, data
    global logger, start_epoch, global_step, best_metric

    # Set up Experiments
    logger = exp.logger
    config = exp.config

    # Prepare Data
    data = config.dataset(exp, seed=args.seed)
    if misc.get_rank() == 0:
        logger.info('Train size %d' % len(data.train_set))
        logger.info('Val size %d' % len(data.val_set))
        logger.info('Test size %d' % len(data.test_set))
    if args.ddp:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            data.train_set, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(data.test_set) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                data.val_set, num_replicas=num_tasks, rank=global_rank, shuffle=True)
            # shuffle=True to reduce monitor bias
            sampler_test = torch.utils.data.DistributedSampler(
                data.test_set, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_val = torch.utils.data.SequentialSampler(data.val_set)
            sampler_test = torch.utils.data.SequentialSampler(data.test_set)
    else:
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
    if hasattr(model, 'random_rotation_degree'):
        random_rotation_degree = model.random_rotation_degree
    else:
        random_rotation_degree = None
    param_groups = add_weight_decay(model, exp.config.weight_decay)
    optimizer = config.optimizer(param_groups)
    criterion = config.criterion()
    print(model)

    start_epoch = 0
    global_step = 0
    best_metric = 0

    # Resume: Load models
    if args.load_model:
        exp_stats = exp.load_epoch_stats()
        if args.resume_epoch:
            start_epoch = args.resume_epoch
        else:
            start_epoch = exp_stats['epoch'] + 1
        if args.resume_step:
            global_step = args.resume_step + 1
        else:
            global_step = exp_stats['global_step'] + 1
        model = exp.load_state(model, 'model_state_dict')
        optimizer = exp.load_state(optimizer, 'optimizer_state_dict')
        best_metric = exp_stats['best_metric']

    if args.ddp:
        if misc.get_rank() == 0:
            logger.info('DDP')
        if 'sync_bn' in exp.config and exp.config.sync_bn:
            if misc.get_rank() == 0:
                logger.info('Sync Batch Norm')
            sync_bn_network = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(sync_bn_network, broadcast_buffers=True)
        else:
            model = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=True)
        model_without_ddp = model.module

    # Train Loops
    for epoch in range(start_epoch, exp.config.epochs):
        # Epoch Train Func
        if misc.get_rank() == 0:
            logger.info("="*20 + "Training Epoch %d" % (epoch) + "="*20)

        stats = train(epoch)

        # Save Model and exp stats
        if misc.get_rank() == 0:
            save_model()
            exp.save_epoch_stats(epoch=epoch, exp_stats=stats)
    return


if __name__ == '__main__':
    global exp
    args = parser.parse_args()
    if args.ddp:
        misc.init_distributed_mode(args)
        seed = args.seed + misc.get_rank()
        torch.manual_seed(seed)
        np.random.seed(seed)
    else:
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
    cost = (end - start) / 86400
    if misc.get_rank() == 0:
        payload = "Running Cost %.2f Days" % cost
        logger.info(payload)
    misc.destroy_process_group()
