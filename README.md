# Outlier-Suppressed Transformer for Efficient 3D Medical Image Segmentation

This repository provides the implementation of **Outlier-Suppressed Transformer**, a framework for improving the low-bit post-training quantization of Transformer-based 3D medical image segmentation models.

## Overview

![Overview of the proposed method](./images/framework.png)

We introduce a lightweight **Attention-Gating (AG) block** that suppresses activation outliers at the architectural level. The AG block is inserted into the multi-head attention module and adaptively modulates attention outputs during full-precision training. After training, the model can be quantized using a standard PTQ pipeline without additional retraining.

## Implementation

This codebase is built upon the [MONAI](https://github.com/project-monai/monai) framework. The original MONAI source code has been adapted for our experiments. The implementation of the proposed Attention-Gating (AG) block can be
found in `monai/networks/blocks/selfattention.py`.

## Usage

Run the following command to train UNETR-AG on the BTCV dataset:

`python unetr_btcv_segmentation_3d.py`

## Acknowledgement

This repository builds upon the contribution of [MONAI](https://github.com/project-monai/monai). Thanks for the awesome work.
