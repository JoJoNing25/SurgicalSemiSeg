import mlconfig
import torch
from . import deepv3, vit, simclr, unetpp, vit_updated

mlconfig.register(vit.MAE)
mlconfig.register(vit.MAEDAE)
mlconfig.register(vit.ViTDeeplabV3)
mlconfig.register(vit_updated.ViT)
mlconfig.register(vit.ViTSimCLR)
mlconfig.register(deepv3.DeepV3Plus)
mlconfig.register(deepv3.DeepV3PlusDAE)
mlconfig.register(simclr.SimCLR)
mlconfig.register(simclr.SimCLRLarge)
mlconfig.register(torch.optim.SGD)
mlconfig.register(torch.optim.Adam)
mlconfig.register(torch.optim.AdamW)
mlconfig.register(torch.optim.lr_scheduler.MultiStepLR)
mlconfig.register(torch.optim.lr_scheduler.CosineAnnealingLR)
mlconfig.register(torch.optim.lr_scheduler.StepLR)
mlconfig.register(torch.optim.lr_scheduler.ExponentialLR)
mlconfig.register(unetpp.UNet_Nested)
mlconfig.register(unetpp.UNet)
mlconfig.register(unetpp.UNetDAE)