import torch
import torch.nn as nn
import mlconfig
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image
import torchvision
import torchvision.transforms as T
from torchvision import transforms
from torchvision.transforms import functional as TF

import numpy as np
from PIL import ImageOps
from PIL import ImageFilter

imagenet_normalize = {
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225]
}


class Scale(object):
    """
    Scale image such that longer side is == size
    """

    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        w, h = img.size

        if w > h:
            long_edge = w
        else:
            long_edge = h

        if long_edge == self.size:
            return img

        scale = self.size / long_edge
        target_w = int(w * scale)
        target_h = int(h * scale)
        target_size = (target_w, target_h)

        return img.resize(target_size, Image.BILINEAR)

 
class FreeScale(object):
    def __init__(self, size, interpolation=Image.BILINEAR):
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img):
        return img.resize(self.size, self.interpolation)

class RandomRotate(object):
    """Implementation of random rotation.
    Randomly rotates an input image by a fixed angle. By default, we rotate
    the image by 90 degrees with a probability of 50%.
    This augmentation can be very useful for rotation invariant images such as
    in medical imaging or satellite imaginary.
    Attributes:
        prob:
            Probability with which image is rotated.
        angle:
            Angle by which the image is rotated. We recommend multiples of 90
            to prevent rasterization artifacts. If you pick numbers like
            90, 180, 270 the tensor will be rotated without introducing
            any artifacts.

    """

    def __init__(self, prob: float = 0.5, angle: int = 90):
        self.prob = prob
        self.angle = angle

    def __call__(self, sample):
        """Rotates the images with a given probability.
        Args:
            sample:
                PIL image which will be rotated.

        Returns:
            Rotated image or original image.
        """
        prob = np.random.random_sample()
        if prob < self.prob:
            sample = TF.rotate(sample, self.angle)
        return sample


class GaussianBlur(object):
    """Implementation of random Gaussian blur.
    Utilizes the built-in ImageFilter method from PIL to apply a Gaussian
    blur to the input image with a certain probability. The blur is further
    randomized as the kernel size is chosen randomly around a mean specified
    by the user.
    Attributes:
        kernel_size:
            Mean kernel size for the Gaussian blur.
        prob:
            Probability with which the blur is applied.
        scale:
            Fraction of the kernel size which is used for upper and lower
            limits of the randomized kernel size.
    """

    def __init__(self, kernel_size: float, prob: float = 0.5,
                 scale: float = 0.2):
        self.prob = prob
        self.scale = scale
        # limits for random kernel sizes
        self.min_size = (1 - scale) * kernel_size
        self.max_size = (1 + scale) * kernel_size
        self.kernel_size = kernel_size

    def __call__(self, sample):
        """Blurs the image with a given probability.
        Args:
            sample:
                PIL image to which blur will be applied.

        Returns:
            Blurred image or original image.
        """
        prob = np.random.random_sample()
        if prob < self.prob:
            # choose randomized kernel size
            kernel_size = np.random.normal(
                self.kernel_size, self.scale * self.kernel_size
            )
            kernel_size = max(self.min_size, kernel_size)
            kernel_size = min(self.max_size, kernel_size)
            radius = int(kernel_size / 2)
            # return blurred image
            return sample.filter(ImageFilter.GaussianBlur(radius=radius))
        # return original image
        return sample


class Jigsaw(object):
    """Implementation of Jigsaw image augmentation, inspired from PyContrast library.

    Generates n_grid**2 random crops and returns a list.

    This augmentation is instrumental to PIRL.

    Attributes:
        n_grid:
            Side length of the meshgrid, sqrt of the number of crops.
        img_size:
            Size of image.
        crop_size:
            Size of crops.
        transform:
            Transformation to apply on each crop.

    Examples:
        >>> from lightly.transforms import Jigsaw
        >>>
        >>> jigsaw_crop = Jigsaw(n_grid=3, img_size=255, crop_size=64, transform=transforms.ToTensor())
        >>>
        >>> # img is a PIL image
        >>> crops = jigsaw_crops(img)
    """

    def __init__(self, n_grid=3, img_size=255, crop_size=64, transform=transforms.ToTensor()):
        self.n_grid = n_grid
        self.img_size = img_size
        self.crop_size = crop_size
        self.grid_size = int(img_size / self.n_grid)
        self.side = self.grid_size - self.crop_size
        self.transform = transform

        yy, xx = np.meshgrid(np.arange(n_grid), np.arange(n_grid))
        self.yy = np.reshape(yy * self.grid_size, (n_grid * n_grid,))
        self.xx = np.reshape(xx * self.grid_size, (n_grid * n_grid,))

    def __call__(self, img):
        """Performs the Jigsaw augmentation
        Args:
            img:
                PIL image to perform Jigsaw augmentation on.
        Returns:
            Torch tensor with stacked crops.
        """
        r_x = np.random.randint(0, self.side + 1, self.n_grid * self.n_grid)
        r_y = np.random.randint(0, self.side + 1, self.n_grid * self.n_grid)
        img = np.asarray(img, np.uint8)
        crops = []
        for i in range(self.n_grid * self.n_grid):
            crops.append(img[self.xx[i] + r_x[i]: self.xx[i] + r_x[i] + self.crop_size,
                         self.yy[i] + r_y[i]: self.yy[i] + r_y[i] + self.crop_size, :])
        crops = [Image.fromarray(crop) for crop in crops]
        crops = torch.stack([self.transform(crop) for crop in crops])
        crops = crops[np.random.permutation(self.n_grid ** 2)]
        return crops


class RandomSolarization(object):
    """Implementation of random image Solarization.
    Utilizes the integrated image operation `solarize` from Pillow. Solarization
    inverts all pixel values above a threshold (default: 128).
    Attributes:
        probability:
            Probability to apply the transformation
        threshold:
            Threshold for solarization.
    """

    def __init__(self, prob: float = 0.5,
                 threshold: int = 128):
        self.prob = prob
        self.threshold = threshold

    def __call__(self, sample):
        """Solarizes the given input image
        Args:
            sample:
                PIL image to which solarize will be applied.
        Returns:
            Solarized image or original image.
        """
        prob = np.random.random_sample()
        if prob < self.prob:
            # return solarized image
            return ImageOps.solarize(sample, threshold=self.threshold)
        # return original image
        return sample


class BaseCollateFunction(nn.Module):
    """Base class for other collate implementations.
    Takes a batch of images as input and transforms each image into two
    different augmentations with the help of random transforms. The images are
    then concatenated such that the output batch is exactly twice the length
    of the input batch.
    Attributes:
        transform:
            A set of torchvision transforms which are randomly applied to
            each image.
    """

    def __init__(self, transform: torchvision.transforms.Compose):

        super(BaseCollateFunction, self).__init__()
        self.transform = transform

    def forward(self, batch: List[tuple]):
        """Turns a batch of tuples into a tuple of batches.
            Args:
                batch:
                    A batch of tuples of images, labels, and filenames which
                    is automatically provided if the dataloader is built from
                    a LightlyDataset.
            Returns:
                A tuple of images, labels, and filenames. The images consist of
                two batches corresponding to the two transformations of the
                input images.
            Examples:
                >>> # define a random transformation and the collate function
                >>> transform = ... # some random augmentations
                >>> collate_fn = BaseCollateFunction(transform)
                >>>
                >>> # input is a batch of tuples (here, batch_size = 1)
                >>> input = [(img, 0, 'my-image.png')]
                >>> output = collate_fn(input)
                >>>
                >>> # output consists of two random transforms of the images,
                >>> # the labels, and the filenames in the batch
                >>> (img_t0, img_t1), label, filename = output
        """
        batch_size = len(batch)
        # list of transformed images
        transforms = [self.transform(batch[i % batch_size][0]).unsqueeze_(0)
                      for i in range(2 * batch_size)]
        # list of labels
        # labels = torch.LongTensor([item[1] for item in batch])
        labels = None

        # list of filenames
        fnames = [item[2] for item in batch]

        # tuple of transforms
        transforms = (
            torch.cat(transforms[:batch_size], 0),
            torch.cat(transforms[batch_size:], 0)
        )

        return transforms, labels, fnames


class ImageCollateFunction(BaseCollateFunction):
    """Implementation of a collate function for images.
    This is an implementation of the BaseCollateFunction with a concrete
    set of transforms.
    The set of transforms is inspired by the SimCLR paper as it has shown
    to produce powerful embeddings.
    Attributes:
        input_size:
            Size of the input image in pixels.
        cj_prob:
            Probability that color jitter is applied.
        cj_bright:
            How much to jitter brightness.
        cj_contrast:
            How much to jitter constrast.
        cj_sat:
            How much to jitter saturation.
        cj_hue:
            How much to jitter hue.
        min_scale:
            Minimum size of the randomized crop relative to the input_size.
        random_gray_scale:
            Probability of conversion to grayscale.
        gaussian_blur:
            Probability of Gaussian blur.
        kernel_size:
            Sigma of gaussian blur is kernel_size * input_size.
        vf_prob:
            Probability that vertical flip is applied.
        hf_prob:
            Probability that horizontal flip is applied.
        rr_prob:
            Probability that random (+90 degree) rotation is applied.
        normalize:
            Dictionary with 'mean' and 'std' for torchvision.transforms.Normalize.
    """

    def __init__(self,
                 scale_size: int = 480,
                 input_size: int = 64,
                 cj_prob: float = 0.8,
                 cj_bright: float = 0.7,
                 cj_contrast: float = 0.7,
                 cj_sat: float = 0.7,
                 cj_hue: float = 0.2,
                 min_scale: float = 0.15,
                 random_gray_scale: float = 0.2,
                 gaussian_blur: float = 0.5,
                 kernel_size: float = 0.1,
                 vf_prob: float = 0.0,
                 hf_prob: float = 0.5,
                 rr_prob: float = 0.0,
                 normalize: dict = imagenet_normalize,
                 free_scale: Tuple[int, int] = (540, 960),):

        if not isinstance(input_size, tuple):
            input_size = tuple(input_size)

        if isinstance(input_size, tuple):
            input_size_ = max(input_size)
        else:
            
            input_size_ = input_size
        
        if not isinstance(free_scale, tuple):
            free_scale = tuple(free_scale)

        # print('type of free_scale:', type(free_scale), free_scale)

        if isinstance(free_scale, tuple):
            free_scale_ = max(free_scale)
        else:
            free_scale_ = free_scale
        # print('type of free_scale_:', type(free_scale_), free_scale_)

        color_jitter = T.ColorJitter(
            cj_bright, cj_contrast, cj_sat, cj_hue
        )
        # if free_scale:
        #     transform = [
        #              FreeScale(size=free_scale),
        #              T.RandomResizedCrop(size=free_scale,
        #                                  scale=(min_scale, 1.0)),
        #              RandomRotate(prob=rr_prob),
        #              T.RandomHorizontalFlip(p=hf_prob),
        #              T.RandomVerticalFlip(p=vf_prob),
        #              T.RandomApply([color_jitter], p=cj_prob),
        #              T.RandomGrayscale(p=random_gray_scale),
        #              GaussianBlur(
        #          kernel_size=kernel_size * free_scale_,
        #          prob=gaussian_blur),
        #         T.ToTensor()]

        # else:
        transform = [
                    Scale(size=scale_size),
                    T.RandomResizedCrop(size=scale_size,
                                        scale=(min_scale, 1.0)),
                    RandomRotate(prob=rr_prob),
                    T.RandomHorizontalFlip(p=hf_prob),
                    T.RandomVerticalFlip(p=vf_prob),
                    T.RandomApply([color_jitter], p=cj_prob),
                    T.RandomGrayscale(p=random_gray_scale),
                    GaussianBlur(
                kernel_size=kernel_size * input_size_,
                prob=gaussian_blur),
            T.ToTensor()
            ]

        # if normalize:
        #     transform += [
        #      T.Normalize(
        #         mean=normalize['mean'],
        #         std=normalize['std'])
        #      ]

        transform = T.Compose(transform)

        super(ImageCollateFunction, self).__init__(transform)


class SimCLRCollateFunction(ImageCollateFunction):
    """Implements the transformations for SimCLR.
    Attributes:
        input_size:
            Size of the input image in pixels.
        cj_prob:
            Probability that color jitter is applied.
        cj_strength:
            Strength of the color jitter.
        min_scale:
            Minimum size of the randomized crop relative to the input_size.
        random_gray_scale:
            Probability of conversion to grayscale.
        gaussian_blur:
            Probability of Gaussian blur.
        kernel_size:
            Sigma of gaussian blur is kernel_size * input_size.
        vf_prob:
            Probability that vertical flip is applied.
        hf_prob:
            Probability that horizontal flip is applied.
        rr_prob:
            Probability that random (+90 degree) rotation is applied.
        normalize:
            Dictionary with 'mean' and 'std' for torchvision.transforms.Normalize.
    Examples:
        >>> # SimCLR for ImageNet
        >>> collate_fn = SimCLRCollateFunction()
        >>>
        >>> # SimCLR for CIFAR-10
        >>> collate_fn = SimCLRCollateFunction(
        >>>     input_size=32,
        >>>     gaussian_blur=0.,
        >>> )
    """

    def __init__(self,
                 scale_size: int = 480,
                 input_size: int = 224,
                 cj_prob: float = 0.8,
                 cj_strength: float = 0.5,
                 min_scale: float = 0.08,
                 random_gray_scale: float = 0.2,
                 gaussian_blur: float = 0.5,
                 kernel_size: float = 0.1,
                 vf_prob: float = 0.0,
                 hf_prob: float = 0.5,
                 rr_prob: float = 0.0,
                 normalize: dict = imagenet_normalize,
                 free_scale: Tuple[int, int] = (540, 960)):

        super(SimCLRCollateFunction, self).__init__(
            scale_size=scale_size,
            input_size=input_size,
            cj_prob=cj_prob,
            cj_bright=cj_strength * 0.8,
            cj_contrast=cj_strength * 0.8,
            cj_sat=cj_strength * 0.8,
            cj_hue=cj_strength * 0.2,
            min_scale=min_scale,
            random_gray_scale=random_gray_scale,
            gaussian_blur=gaussian_blur,
            kernel_size=kernel_size,
            vf_prob=vf_prob,
            hf_prob=hf_prob,
            rr_prob=rr_prob,
            normalize=normalize,
            free_scale=free_scale
        )


@mlconfig.register
class SimCLRCollateFunctionV2(nn.Module):
    def __init__(self):
        super(SimCLRCollateFunctionV2, self).__init__()
        from torchvision.transforms import InterpolationMode
        cj_strength = 1.0
        color_jitter = transforms.ColorJitter(
                cj_strength * 0.8, cj_strength * 0.8, cj_strength * 0.8, cj_strength * 0.2
        )
        self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        (540, 960), scale=(0.4, 1.0), interpolation=InterpolationMode.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomApply(
                        [color_jitter],
                        p=0.8,
                    ),
                    transforms.RandomGrayscale(p=0.2),
                    GaussianBlur(kernel_size=23, prob=0.5),
                    transforms.ToTensor(),
                ]
            )


    def forward(self, batch: List[tuple]):
        batch_size = len(batch)
        # list of transformed images
        transforms = [self.transform(batch[i % batch_size][0]).unsqueeze_(0)
                      for i in range(2 * batch_size)]
        # list of labels
        # labels = torch.LongTensor([item[1] for item in batch])
        labels = None

        # list of filenames
        fnames = [item[2] for item in batch]

        # tuple of transforms
        transforms = (
            torch.cat(transforms[:batch_size], 0),
            torch.cat(transforms[batch_size:], 0)
        )
        return transforms, labels, fnames


class Solarization(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            return ImageOps.solarize(img)
        else:
            return img
        

class TwoViewCollateFunction(nn.Module):
    def __init__(self, transform1, transform2):
        super(TwoViewCollateFunction, self).__init__()
        self.transform1 = transform1
        self.transform2 = transform2
        
    def forward(self, batch):

        batch_size = len(batch)

        # list of transformed images
        transforms1 = [self.transform1(batch[i][0]).unsqueeze_(0)
                       for i in range(batch_size)]
        
        transforms2 = [self.transform2(batch[i][0]).unsqueeze_(0)
                       for i in range(batch_size)]
        
        # list of labels
        labels = torch.LongTensor([item[1] for item in batch])

        # tuple of transforms
        transforms = (
            torch.cat(transforms1, 0),
            torch.cat(transforms2, 0)
        )

        return transforms, labels

class BYOLCollateFunction(TwoViewCollateFunction):
    def __init__(self,
                 scale_size: int = 480,
                 input_size: int = 224,
                 cj_prob: float = 0.8,
                 cj_bright: float = 0.4,
                 cj_contrast: float = 0.4,
                 cj_sat: float = 0.2,
                 cj_hue: float = 0.1,
                 min_scale: float = 0.08,
                 random_gray_scale: float = 0.2,
                 hf_prob: float = 0.5,
                 **kwargs
                 ):
        color_jitter = T.ColorJitter(
            cj_bright, cj_contrast, cj_sat, cj_hue
        )

        transform1 = [
            Scale(size=scale_size),
            T.RandomResizedCrop(size=input_size, scale=(min_scale, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=hf_prob),
            T.RandomApply([color_jitter], p=cj_prob),
            T.RandomGrayscale(p=random_gray_scale),    
            GaussianBlur(p=1.0),
            T.ToTensor(),
        ]
        transform2 = [
            Scale(size=scale_size),
            T.RandomResizedCrop(size=input_size, scale=(min_scale, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=hf_prob),
            T.RandomApply([color_jitter], p=cj_prob),
            T.RandomGrayscale(p=random_gray_scale),    
            GaussianBlur(p=0.1),
            Solarization(p=0.2),
            T.ToTensor(),
        ]
        transform1 = T.Compose(transform1)
        transform2 = T.Compose(transform2)
        super(BYOLCollateFunction, self).__init__(transform1, transform2)
