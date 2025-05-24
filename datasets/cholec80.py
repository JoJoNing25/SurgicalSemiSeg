import os
import numpy as np
import torch
import random
import json
from glob import glob
from torch.utils import data
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from datasets.transform import uniform
from datasets.transform import joint_transforms


class Cholec80(data.Dataset):
    def __init__(self, seed=0, root='~/cholec80/videos',
                 img_folder_pattern='*/images/*.png', mask_folder_pattern=None,
                 joint_transform=None, transform=None, label_transform=None,
                 split="train",
                 train_portion=0.8, filiter_list_file=None, 
                 **kwargs):
        self.root = root
        self.split = split
        self.id_to_trainid = {}
        self.joint_transform = joint_transform
        self.transform = transform
        self.label_transform = label_transform
        self.id_to_cls_name = None
        self.color_mapping = None
        self.centroids = None
        print('seed: ', seed)

        # Build images path from dirs
        self.imgs_path = glob(os.path.join(root, img_folder_pattern))

        # Filiter out samples in filiter_list
        if filiter_list_file is not None and split == 'train':
            f = open(filiter_list_file, "r")
            data = json.loads(f.read())
            target_imgs_path = data.values()
            count = 0
            for t in target_imgs_path:
                if t in self.imgs_path:
                    self.imgs_path.remove(t)
                    count += 1
            print('%d number of files removed from dataset' % count)

        self.masks_path = None


        # Split Train / Val
        test_size = 1 - train_portion
        if train_portion != 1.0:
            if self.masks_path is None:
                split_list = train_test_split(self.imgs_path, test_size=test_size, random_state=seed)
                if split == 'train':
                    self.imgs_path = split_list[0]
                elif split == 'val':
                    self.imgs_path = split_list[1]
                elif split == 'test':
                    pass
                else:
                    raise('Unknown mode %s' % split)
            else:
                split_list = train_test_split(self.imgs_path, self.masks_path, test_size=test_size, random_state=seed)
                if split == 'train':
                    self.imgs_path = split_list[0]
                    self.masks_path = split_list[2]
                elif split == 'val':
                    self.imgs_path = split_list[1]
                    self.masks_path = split_list[3]
                elif split == 'test':
                    pass
                else:
                    raise('Unknown mode %s' % split)
                if len(self.imgs_path) != len(self.masks_path):
                    raise('Incosistent number of files')


    def colorize_mask(self, image_array):
        """
        Colorize the segmentation mask
        """
        if self.color_mapping is not None:
            new_mask = Image.fromarray(image_array.astype(np.uint8)).convert('P')
            new_mask.putpalette(self.color_mapping)
        else:
            new_mask = Image.fromarray(image_array.astype(np.uint8)).convert('L')
        return new_mask

    def fill_colormap(self, palette):

        zero_pad = 256 * 3 - len(palette)
        for i in range(zero_pad):
            palette.append(0)
        self.color_mapping = palette

    def do_transforms(self, img, mask, centroid=None):
        """
        Do transformations to image and mask

        :returns: image, mask
        """
        scale_float = 1.0
        if self.joint_transform is not None:
            for idx, xform in enumerate(self.joint_transform):
                if centroid is not None and isinstance(xform, joint_transforms.RandomSizeAndCrop):
                    img, mask = xform(img, mask, centroid)
                else:
                    img, mask = xform(img, mask)
        if self.transform is not None:
            img = self.transform(img)
        if self.label_transform is not None:
            mask = self.label_transform(mask)
        elif mask is not None:
            mask = torch.from_numpy(np.array(mask, dtype=np.int32)).long()
        else:
            mask = img
        return img, mask, scale_float

    def read_images(self, img_path, mask_path):
        # Open Image
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        img = Image.open(img_path).convert('RGB')
        if img_path.endswith('JPG') or img_path.endswith('jpg'):
            img = ImageOps.exif_transpose(img)

        # Open Mask
        if mask_path is None:
            return img, None, img_name
        else:
            mask = Image.open(mask_path).convert(mode='P')
            mask = np.array(mask, np.uint8)
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]

            # Convert Masks
            mask_mark = mask.copy()
            for k, v in self.id_to_trainid.items():
                binary_mask = (mask_mark == k)
                mask[binary_mask] = v
            mask = Image.fromarray(mask.astype(np.uint8), mode='P')
        return img, mask, img_name

    def __getitem__(self, index):
        img_path = self.imgs_path[index]
        mask_path = self.masks_path[index] if self.masks_path is not None else None
        img, mask, img_name = self.read_images(img_path, mask_path)
        centroid = None
        img, mask, scale_float = self.do_transforms(img, mask, centroid=centroid)

        return img, mask, img_name, scale_float

    def __len__(self):
        return len(self.imgs_path)
