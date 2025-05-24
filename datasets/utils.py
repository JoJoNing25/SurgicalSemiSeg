from datasets.transform import joint_transforms
from datasets.transform import transforms as extended_transform
from torchvision import transforms
from .m2caiseg import M2CAISEG
from .m2caiclass import M2CAICLASS
from .cholecseg8k import CholecSeg8k
from .endovis18 import EndoVis18
from .cholec80 import Cholec80
from torchvision.datasets.folder import ImageFolder
from torchvision.transforms import InterpolationMode
import torch
import os


M2CAI_MEAN = [0.2951, 0.2039, 0.1970]
M2CAI_STD = [0.2213, 0.1880, 0.1823]

transform_options = {
    "M2CAISEG224": {
        "train_transform": [
            # transforms.Resize((360, 640), interpolation=InterpolationMode.BICUBIC),
            extended_transform.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.0),
            # transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
            transforms.ToTensor(),
        ],
        "train_joint_transform": [
            joint_transforms.FreeScale((360, 640)),
            # transforms.TenCrop(224),
            joint_transforms.RandomRotate(40),
            joint_transforms.RandomHorizontallyFlip(),
        ],
        "test_transform": [
            transforms.ToTensor(),
        ],
        "test_joint_transform": [
            joint_transforms.FreeScale((360, 640)),
            # joint_transforms.Scale(480),
        ]
    },
    "CholecSeg8k448": {
        "train_transform": [
            # transforms.Resize((360, 640), interpolation=InterpolationMode.BICUBIC),
            extended_transform.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.0),
            # transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
            transforms.ToTensor(),
        ],
        "train_joint_transform": [
            joint_transforms.FreeScale((256, 448)),
            # transforms.TenCrop(224),
            joint_transforms.RandomRotate(40),
            joint_transforms.RandomHorizontallyFlip(),
        ],
        "test_transform": [
            transforms.ToTensor(),
        ],
        "test_joint_transform": [
            joint_transforms.FreeScale((256, 448)),
            # joint_transforms.Scale(480),
        ]
    },
    "cholec80_pretrain": {
        "train_transform": [
            extended_transform.FreeScale((480, 854)),
            # transforms.Resize((540, 960), interpolation=InterpolationMode.BICUBIC),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
        ],
        "train_joint_transform": [
        ],
        "test_transform": [extended_transform.FreeScale((480, 854)),
                           transforms.ToTensor()],
        "test_joint_transform": [

        ]
    },
    "ImageNet": {
        "train_transform": [transforms.RandomResizedCrop(224),
                            transforms.RandomHorizontalFlip(),
                            transforms.ColorJitter(brightness=0.4,
                                                   contrast=0.4,
                                                   saturation=0.4,
                                                   hue=0.2),
                            transforms.ToTensor()],
        "train_joint_transform": [
        ],
        "test_transform": [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor()
            ],
        "test_joint_transform": [
    
        ]},
}


dataset_options = {
    "EndoVis18": lambda seed, path, transform, joint_tf, split, kwargs:
        EndoVis18(root=path, split=split, transform=transform, joint_transform=joint_tf,
                        seed=seed, **kwargs),
    'M2CAISEG': lambda seed, path, transform, joint_tf, split, kwargs:
        M2CAISEG(root=path, split=split, transform=transform, joint_transform=joint_tf,
                 seed=seed, **kwargs),
    'M2CAICLASS': lambda seed, path, transform, joint_tf, split, kwargs:
        M2CAICLASS(root=path, split=split, transform=transform, joint_transform=joint_tf,
                   seed=seed, **kwargs),
    'CholecSeg8k': lambda seed, path, transform, joint_tf, split, kwargs:
        CholecSeg8k(root=path, split=split, transform=transform, joint_transform=joint_tf,
                    seed=seed, **kwargs),
    'CHOLEC80': lambda seed, path, transform, joint_tf, split, kwargs:
        Cholec80(root=path, split=split, transform=transform, joint_transform=joint_tf,
                    seed=seed, **kwargs),
    "ImageFolder": lambda seed, path, transform, joint_tf, split, kwargs:
        ImageFolder(root=path,
                    transform=transform),
}
