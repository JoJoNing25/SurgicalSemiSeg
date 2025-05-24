# SurgicalSemiSeg: A Semi-Supervised Framework for Laparoscopic Image Segmentation

Code for MIDL2025 paper ["SurgicalSemiSeg: A Semi-Supervised Framework for Laparoscopic Image Segmentation"](https://openreview.net/pdf?id=ozFfz2PCtT)


---
## Reproduce results from the paper
We provide configuration files in the *configs* folder. Details of all necessary hyperparameters are also in the Appendix of the paper. 

Pretrained models are available here in this [Google Drive](https://drive.google.com/drive/folders/1OnjI0mVDRwqRbvIiS8vq3RJ8WKa1otXx) folder. 

An example of how to pretrain the denoising autoencoder on Cholec80 public dataset:
```
srun python3 -u dae_pretrain_ddp.py --exp_name      $exp_name     \
                                    --exp_path      $exp_path     \
                                    --exp_config    $exp_config   \
                                    --ddp --dist_eval
```

An example of how to run finetuning:
```
srun python3 -u train_ddp.py --exp_name      $exp_name     \
                             --exp_path      $exp_path     \
                             --exp_config    $exp_config   \
                             --seed          $seed         \
                             --ddp     
```

---

## Citation
If you use this code in your work, please cite the accompanying paper:
```
@inproceedings{
zhou2025surgical,
title={{SurgicalSemiSeg}: A Semi-Supervised Framework for Laparoscopic Image Segmentation},
author={Yuning Zhou and Henry Badgery and Matthew Read and James Bailey and Catherine Davey},
booktitle={Medical Imaging with Deep Learning},
year={2025}
}

```
