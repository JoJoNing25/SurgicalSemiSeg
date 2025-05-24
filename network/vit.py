# Based on https://github.com/facebookresearch/mae/blob/main/models_mae.py
import torch
import torch.nn as nn
import timm
from timm.models.vision_transformer import PatchEmbed, Block
from functools import partial
import numpy as np
import torchvision.transforms as transforms
from network.util import get_aspp, Upsample, create_circular_mask
from timm.models.layers import trunc_normal_
import random
import torchvision.transforms.functional as TF
from PIL import Image
import torch.nn.functional as F


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate(
            [np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class MAE(nn.Module):
    def __init__(self, img_size=(540, 960), patch_size=15, in_chans=3,
                 embed_dim=768, depth=12, num_heads=12, mask_ratio=0.4,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6), 
                 norm_pix_loss=False, finetuning=False, out_chans=20):
        super().__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)  # fixed sin-cos embedding
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.out_chans = out_chans
        self.finetuning = finetuning 
        if self.finetuning:
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * out_chans, bias=True)
        else:
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True) # decoder to patch
        # --------------------------------------------------------------------------
        self.norm_pix_loss = norm_pix_loss
        self.mask_ratio = mask_ratio
        
        self.initialize_weights()

    def _get_layer_ids(self):
        layer_ids = []
        for block_id, block in enumerate(self.blocks):
            name = 'blocks.%d' % (block_id)
            layer_ids.append(name)

        layer_ids.append('norm')
        layer_ids.append('decoder_embed')
        layer_ids.append('decoder_norm')
        layer_ids.append('decoder_pred')

        return layer_ids
    
    def finetune(self):
        trunc_normal_(self.decoder_pred.weight, std=2.e-5)

    def initialize_weights(self):
        # initialization (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True
        self.pos_embed.requires_grad = False
        self.decoder_pos_embed.requires_grad = False

    def patchify(self, imgs, c=3):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size
        # assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        assert imgs.shape[2] % p[0] == 0 and imgs.shape[3] % p[1] == 0

        h = imgs.shape[2] // p[0]
        w = imgs.shape[3] // p[1]
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p[0], w, p[1]))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p[0]*p[1] * c))
        return x

    def unpatchify(self, x, c=3):
        """
        x: (N, L, patch_size[0]*[1] *3)
        imgs: (N, 3, H, W)
        """
        p = self.patch_embed.patch_size
        grid_size = self.patch_embed.grid_size
        h = grid_size[0]
        w = grid_size[1]
        # h = int(x.shape[1]**.5)
        # w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p[0], p[1], c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p[0], w * p[1]))
        return imgs

    def random_masking(self, x):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        mask_ratio = self.mask_ratio
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def _masking(self, x, mask):
        return x[mask == 0].view(x.shape[0], -1, x.shape[2])

    def forward_encoder(self, x):
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking: length -> length * mask_ratio
        x, mask, ids_restore = self.random_masking(x)
        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_encoder_with_mask(self, x, mask):
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking: length -> length * mask_ratio
        x = self._masking(x, mask)
        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x

    def forward_decoder(self, x, ids_restore):
        # embed tokens
        x = self.decoder_embed(x)

        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        # add pos embed
        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, 3, H, W]
        pred: [N, L, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove,
        """
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5
        
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch
        # loss = loss * mask
        loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return loss

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)  # [N, L, p*p*3]
        if not self.norm_pix_loss:
            pred = torch.sigmoid(pred)
       
        if self.finetuning:
            if self.training:
                return self.unpatchify(pred, c=self.out_chans)

            return {'pred': self.unpatchify(pred, c=self.out_chans)}
        
        loss = self.forward_loss(imgs, pred, mask)
        
        if self.training:
            return loss, self.unpatchify(pred), mask
        else:
            return self.unpatchify(pred)

class MAEDAE(nn.Module):
    def __init__(self, img_size=(540, 960), patch_size=15, in_chans=3,
                 embed_dim=768, depth=12, num_heads=12, mask_ratio=0,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6), 
                 norm_pix_loss=False, finetuning=False, out_chans=20,
                 mask_rho=0.4, mask_patch_size=64,
                 dynamic_patch=False, grey_scale_prob=0.0,
                 random_rotation_degree=0, dynamic_ratio=False,
                 mask_shape='square', color_mask=False, color_pixel_mask=False):
        super().__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)  # fixed sin-cos embedding
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.out_chans = out_chans
        self.finetuning = finetuning 
        if self.finetuning:
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * out_chans, bias=True)
        else:
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True) # decoder to patch
        # --------------------------------------------------------------------------
        self.norm_pix_loss = norm_pix_loss
        self.mask_ratio = mask_ratio

        self.dynamic_patch = dynamic_patch
        self.grey_scale_prob = grey_scale_prob
        self.mask_rho = mask_rho
        self.mask_patch_size = mask_patch_size
        self.random_rotation_degree = random_rotation_degree
        self.mask_shape = mask_shape
        self.color_mask = color_mask
        self.color_pixel_mask = color_pixel_mask
        self.dynamic_ratio = dynamic_ratio

        self.initialize_weights()

    def _get_layer_ids(self):
        layer_ids = []
        for block_id, block in enumerate(self.blocks):
            name = 'blocks.%d' % (block_id)
            layer_ids.append(name)

        layer_ids.append('norm')
        layer_ids.append('decoder_embed')
        layer_ids.append('decoder_norm')
        layer_ids.append('decoder_pred')

        return layer_ids
    
    def finetune(self):
        trunc_normal_(self.decoder_pred.weight, std=2.e-5)

    def initialize_weights(self):
        # initialization (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True
        self.pos_embed.requires_grad = False
        self.decoder_pos_embed.requires_grad = False

    def patchify(self, imgs, c=3):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size
        # assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        assert imgs.shape[2] % p[0] == 0 and imgs.shape[3] % p[1] == 0

        h = imgs.shape[2] // p[0]
        w = imgs.shape[3] // p[1]
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p[0], w, p[1]))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p[0]*p[1] * c))
        return x

    def unpatchify(self, x, c=3):
        """
        x: (N, L, patch_size[0]*[1] *3)
        imgs: (N, 3, H, W)
        """
        p = self.patch_embed.patch_size
        grid_size = self.patch_embed.grid_size
        h = grid_size[0]
        w = grid_size[1]
        # h = int(x.shape[1]**.5)
        # w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p[0], p[1], c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p[0], w * p[1]))
        return imgs

    def random_masking(self, x):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        mask_ratio = self.mask_ratio
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore
    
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
        if self.norm_pix_loss:
            mean = target.mean(dim=0, keepdim=True)
            var = target.var(dim=0, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5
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
            mask_ratio = random.uniform(self.mask_rho[0], self.mask_rho[1])
        else:
            mask_ratio = self.mask_rho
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
            return x_masked, (1-mask) * color_mask + mask
        else:
            x_masked = x * mask
        return x_masked, mask

    def _masking(self, x, mask):
        return x[mask == 0].view(x.shape[0], -1, x.shape[2])

    def forward_encoder(self, x):
        if self.training:
            x, mask = self._get_x_mask(x)
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking: length -> length * mask_ratio
        x, _, ids_restore = self.random_masking(x)
        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_encoder_with_mask(self, x, mask):
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking: length -> length * mask_ratio
        x = self._masking(x, mask)
        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x

    def forward_decoder(self, x, ids_restore):
        # embed tokens
        x = self.decoder_embed(x)

        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        # add pos embed
        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, 3, H, W]
        pred: [N, L, p*p*3]
        mask: [N, L], 0 is keep, 1 is remove,
        """
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5
        
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1).sum()  # [N, L], mean loss per patch
        # loss = loss * mask
        # loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return loss

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)  # [N, L, p*p*3]
        if not self.norm_pix_loss:
            pred = torch.sigmoid(pred)
       
        if self.finetuning:
            if self.training:
                return self.unpatchify(pred, c=self.out_chans)

            return {'pred': self.unpatchify(pred, c=self.out_chans)}
        
        loss = self.forward_loss(imgs, pred, mask)
        
        if self.training:
            return loss, self.unpatchify(pred), mask
        else:
            return self.unpatchify(pred)



class ViTDeeplabV3(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, img_size=(540, 960), patch_size=15, 
                 in_chans=3, embed_dim=768, 
                 depth=12, num_heads=12, 
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), 
                 global_pool=False, s2_ch=128, 
                 s2_patch=5, final_patch=2,
                 num_classes=26, **kwargs):
        super(ViTDeeplabV3, self).__init__(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                                           depth=depth, num_heads=num_heads, **kwargs)
        self.depth = depth
        self.global_pool = global_pool
        self.img_size = img_size
        self.encode_size = img_size[0]//patch_size, img_size[1]//patch_size
        self.s2_decoder_pred = nn.Linear(embed_dim, s2_patch**2*s2_ch, bias=True) # decoder to patch
        self.final_decoder_pred = nn.Linear(embed_dim, final_patch**2*embed_dim, bias=True) # decoder to patch
        del self.head
        del self.norm
        self.s2_ch = s2_ch
        self.s2_patch = s2_patch
        self.final_patch = final_patch
        high_level_ch = embed_dim
        self.aspp, aspp_out_ch = get_aspp(high_level_ch,
                                          bottleneck_ch=256,
                                          output_stride=8,
                                          bn_eps=1.e-6,
                                          dpc=False)
        self.bot_fine = nn.Conv2d(s2_ch, 48, kernel_size=1, bias=False)
        self.bot_aspp = nn.Conv2d(aspp_out_ch, 256, kernel_size=1, bias=False)
        self.final = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256, eps=1e-6),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256, eps=1e-6),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1, bias=False))

    def finetune(self):
        trunc_normal_(self.final[-1].weight, std=2.e-5)
    
    def unpatchify(self, x, p, c=3):
        """
        x: (N, L, patch_size[0]*[1] *3)
        imgs: (N, 3, H, W)
        """
        # p = self.patch_embed.patch_size
        grid_size = self.patch_embed.grid_size
        h = grid_size[0]
        w = grid_size[1]
        p = p, p
        # h = int(x.shape[1]**.5)
        # w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p[0], p[1], c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p[0], w * p[1]))
        return imgs
    
    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        s2_fe, s4_fe = None, None
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == self.depth // 2:
                s2_fe = x
            if i == self.depth - 1:
                s4_fe = x
        return s2_fe[:, 1:, :], s4_fe[:, 1:, :], x[:, 1:, :]
    
    def forward(self, x):
        x_size = x.size()
        s2_fe, _, latent = self.forward_features(x)
        s2_fe = self.s2_decoder_pred(s2_fe)
        s2_fe = self.unpatchify(s2_fe, p=self.s2_patch, c=self.s2_ch)

        latent = self.final_decoder_pred(latent)
        z = self.unpatchify(latent, p=self.final_patch, c=self.embed_dim)

        aspp = self.aspp(z)
        conv_aspp = self.bot_aspp(aspp)
        conv_s2 = self.bot_fine(s2_fe)
        conv_aspp = Upsample(conv_aspp, s2_fe.size()[2:])
        cat_s4 = [conv_s2, conv_aspp]
        cat_s4 = torch.cat(cat_s4, 1)
        final = self.final(cat_s4)
        out = Upsample(final, x_size[2:])

        if self.training:
            return out

        return {'pred': out}
        

class BatchNorm1dNoBias(nn.BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias.requires_grad = False

class ViTSimCLR(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, img_size=(540, 960), patch_size=15, 
                 in_chans=3, embed_dim=768, 
                 depth=12, num_heads=12, 
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), 
                 global_pool=False, s2_ch=128, 
                 s2_patch=5, final_patch=2,
                 num_classes=26, **kwargs):
        super(ViTSimCLR, self).__init__(img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                                           depth=depth, num_heads=num_heads, **kwargs)
        self.depth = depth
        self.global_pool = global_pool
        self.img_size = img_size
        self.encode_size = img_size[0]//patch_size, img_size[1]//patch_size
        self.s2_decoder_pred = nn.Linear(embed_dim, s2_patch**2*s2_ch, bias=True) # decoder to patch
        self.final_decoder_pred = nn.Linear(embed_dim, final_patch**2*embed_dim, bias=True) # decoder to patch
        high_level_ch = embed_dim
        self.get_features = False
        self.projection_head = nn.Sequential(
            nn.Linear(high_level_ch, high_level_ch, bias=False),
            nn.BatchNorm1d(high_level_ch),
            nn.ReLU(inplace=True),
            nn.Linear(high_level_ch, 128, bias=False),
            BatchNorm1dNoBias(128)
        )

    def finetune(self):
        trunc_normal_(self.final[-1].weight, std=2.e-5)
    
    def unpatchify(self, x, p, c=3):
        """
        x: (N, L, patch_size[0]*[1] *3)
        imgs: (N, 3, H, W)
        """
        # p = self.patch_embed.patch_size
        grid_size = self.patch_embed.grid_size
        h = grid_size[0]
        w = grid_size[1]
        p = p, p
        # h = int(x.shape[1]**.5)
        # w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p[0], p[1], c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p[0], w * p[1]))
        return imgs
    
    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        s2_fe, s4_fe = None, None
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == self.depth // 2:
                s2_fe = x
            if i == self.depth - 1:
                s4_fe = x
        return s2_fe[:, 1:, :], s4_fe[:, 1:, :], x[:, 1:, :], x[:, 0, :]
    
    def forward(self, x):
        x_size = x.size()
        _, _, _, cls = self.forward_features(x)
        z = self.projection_head(cls)
        if self.get_features:
            return z, z
        return z

        