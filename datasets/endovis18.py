import os
import numpy as np
import torch
import random
import json
from glob import glob
from torch.utils import data
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from datasets.dataconfig import id_cls, color_mapping
from datasets.transform import uniform
from datasets.transform import joint_transforms
import cv2


class EndoVis18(data.Dataset):
    def __init__(self, seed=0, root='~/EndoVis2018',
                 img_folder_pattern='training_data/*/*/left_frames/*.png', 
                 mask_folder_pattern='training_data/*/*/labels/*.png',
                 resolution=(224,224), joint_transform=None, 
                 transform=None, label_transform=None,
                 num_classes=12, split="train", train_portion=0.8, **kwargs):
        
        self.root = root
        self.split = split
        self.id_to_trainid = {}
        self.resolution = resolution
        self.joint_transform = joint_transform
        self.transform = transform
        self.label_transform = label_transform
        self.num_classes = num_classes

        if 'type' in kwargs:
            self.id_to_cls_name = id_cls.id_to_cls_name[kwargs['type']]
            color_code = color_mapping.color_maps[kwargs['type']]
            color_palette = []
            for idx, i in enumerate(color_code):
                if idx < self.num_classes:
                    for j in i:
                        color_palette.append(j)
            self.fill_colormap(color_palette)
        else:
            self.id_to_cls_name = None
            self.color_mapping = None
        self.centroids = None
        print('seed: ', seed)

        # Build images path from dirs
        self.imgs_path = glob(os.path.join(root, img_folder_pattern))
        # print(os.path.join(root, img_folder_pattern))
        # print(self.imgs_path[0])

        # Build masks path and update imgs_path
        if mask_folder_pattern is not None:
            # print(os.path.join(root, mask_folder_pattern))
            self.masks_path = glob(os.path.join(root, mask_folder_pattern))
            # print(self.masks_path[0])
            # Rebuild img path
            new_imgs_path = []
            for mask_filename in self.masks_path:
                img_filename = mask_filename.replace('labels', 'left_frames')
                # print(mask_filename, img_filename)
                if img_filename not in self.imgs_path:
                    raise('%s not found' % img_filename)
                else:
                    new_imgs_path.append(img_filename)
            self.imgs_path = new_imgs_path
            if len(self.imgs_path) != len(self.masks_path):
                raise('Mask have %d items, Images have %d items' % (len(self.masks_path), len(self.imgs_path)))
        else:
            self.masks_path = None

        # Split Train / Val
        test_size = 1 - train_portion
        if train_portion != 1.0:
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
            
    def replace_color(self, orig, new, data):
        red, green, blue = data[:, :, 2], data[:, :, 1], data[:, :, 0]
        mask = (red == orig[0]) & (green == orig[1]) & (blue == orig[2])
        data[:, :, 0][mask] = new[0]
        data[:, :, 1][mask] = new[1]
        data[:, :, 2][mask] = new[2]
        return data

    def change_frame(self, in_frame):

        if len(in_frame.shape) > 2 and in_frame.shape[2] == 4:
            in_frame = in_frame[:, :, :3]

        out_frame = self.replace_color([0, 255, 0], [0, 0, 1], in_frame)  # shaft
        out_frame = self.replace_color([125, 255, 12], [0, 0, 2], out_frame)  # wrist
        out_frame = self.replace_color([0, 255, 255], [0, 0, 3], out_frame)  # clasper
        out_frame = self.replace_color(
            [255, 55, 0], [0, 0, 4], out_frame)  # kidney-parenchyma
        out_frame = self.replace_color(
            [24, 55, 125], [0, 0, 5], out_frame)  # covered-kidney
        out_frame = self.replace_color([187, 155, 25], [0, 0, 6], out_frame)  # thread
        out_frame = self.replace_color([0, 255, 125], [0, 0, 7], out_frame)  # clamps
        out_frame = self.replace_color(
            [255, 255, 125], [0, 0, 8], out_frame)  # suturing-needle
        out_frame = self.replace_color(
            [123, 15, 175], [0, 0, 9], out_frame)  # suction-instrument
        out_frame = self.replace_color(
            [123, 15, 255], [0, 0, 9], out_frame)  # suction-instrument

        out_frame = self.replace_color(
            [124, 155, 5], [0, 0, 10], out_frame)  # small-intestine
        out_frame = self.replace_color(
            [124, 155, 5], [0, 0, 10], out_frame)  # small-intestine
        out_frame = self.replace_color(
            [170, 211, 7], [0, 0, 10], out_frame)  # small-intestine
        out_frame = self.replace_color(
            [12, 255, 141], [0, 0, 11], out_frame)  # us-probe

        out_frame = self.replace_color(
            [169, 211, 7], [0, 0, 10], out_frame)
        out_frame = self.replace_color(
            [255, 211, 34], [0, 0, 10], out_frame)  # intestine
        out_frame = self.replace_color(
            [33, 75, 170], [0, 0, 5], out_frame)  # covered-kidney
        out_frame = self.replace_color(
            [204, 255, 8], [0, 0, 10], out_frame)  # covered-kidney
        
        out_frame = self.replace_color([204, 255, 80], [0, 0, 10], out_frame)  # intestine
        out_frame = self.replace_color([39, 90, 206], [0, 0, 5], out_frame)  # covered-kidney


        if np.max(out_frame) >= self.num_classes:
            print(np.unique(out_frame.reshape(-1, out_frame.shape[2]), axis=0))
            print(np.max(out_frame))
            raise Exception(
                    "Invalid mapping. Max value of {} found!".format(np.max(out_frame)))

        out_frame = out_frame[:, :, 2]

        return out_frame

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
                resize = joint_transforms.FreeScale(self.resolution)
                img, mask = resize(img, mask)

                if centroid is not None and isinstance(xform, joint_transforms.RandomSizeAndCrop):
                    img, mask = xform(img, mask, centroid)
                else:
                    # print('img:', img, 'mask:', mask)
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
        path_list = img_path.split(os.sep)
        img_name = path_list[-2] + '_' + os.path.splitext(path_list[-1])[0]
        img = Image.open(img_path).convert('RGB')
        if img_path.endswith('JPG') or img_path.endswith('jpg'):
            img = ImageOps.exif_transpose(img)

        # Open Mask
        if mask_path is None:
            return img, None, img_name
        else:
            mask = cv2.imread(mask_path)
    #         mask = Image.open(f)
            
            mask = np.array(mask, np.uint8)
            mask = self.change_frame(mask)
            # mask = Image.open(mask_path)
            # mask = np.array(mask, np.uint8)
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]
            # Convert Masks
            mask_mark = mask.copy()
            for k, v in self.id_to_trainid.items():
                binary_mask = (mask_mark == k)
                mask[binary_mask] = v
            mask = Image.fromarray(mask.astype(np.uint8), mode='L')

        return img, mask, img_name

    def __getitem__(self, index):
        img_path = self.imgs_path[index]
        mask_path = self.masks_path[index] if self.masks_path is not None else None
        img, mask, img_name = self.read_images(img_path, mask_path)
        if self.centroids is not None:
            print('centroids:', self.centroids)
            centroid = random.choice(self.centroids[index])
        else:
            centroid = None
        img, mask, scale_float = self.do_transforms(img, mask, centroid=None)

        return img, mask, img_name, scale_float

    def __len__(self):
        return len(self.imgs_path)
