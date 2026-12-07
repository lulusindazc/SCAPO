import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
import time
from collections import OrderedDict
import json
import vgtk
import SPConvNets.utils as M
import vgtk.spconv.functional as L

class ClsSO3ConvModel(nn.Module):
    def __init__(self, params):
        super(ClsSO3ConvModel, self).__init__()

        self.backbone = nn.ModuleList()
        for block_param in params['backbone']:
            self.backbone.append(M.BasicSO3ConvBlock(block_param))
        self.outblock = M.ClsOutBlockPointnet(params['outblock'])
        self.na_in = params['na']
        self.invariance = True

        self.check_equiv = params['check_equiv']

    def forward(self, x, rlabel=None):
        input_x = x
        x = M.preprocess_input(x, self.na_in, False)
        for block_i, block in enumerate(self.backbone):
            x = block(x)

        if self.check_equiv:
            y = self.outblock(x, rlabel)
            return x.feats, y
        else:
            x = self.outblock(x, None)
            return x

    def get_anchor(self):
        return self.backbone[-1].get_anchor()


def build_model(opt,
                mlps=[[32,32], [64,64], [128,128],[256]],
                out_mlps=[256],
                strides=[2,2,2,2],
                initial_radius_ratio = 0.2,
                sampling_ratio = 0.4,
                sampling_density = 0.5,
                kernel_density = 1,
                kernel_multiplier = 2,
                input_radius = 1.0,
                sigma_ratio= 0.5,
                xyz_pooling = None,
                so3_pooling = "max",
                to_file=None):

    device = opt.device
    input_num = opt.model.input_num
    dropout_rate = opt.model.dropout_rate
    temperature = opt.train_loss.temperature
    so3_pooling =  opt.model.flag
    na = 1 if opt.model.kpconv else opt.model.kanchor
    feat_all_anchors = opt.model.feat_all_anchors
    anchor_ab_loss = opt.train_loss.anchor_ab_loss
    fc_on_concat = opt.model.fc_on_concat
    sym_kernel = not opt.model.no_sym_kernel
    check_equiv = opt.debug_mode == 'check_equiv'
    drop_xyz = opt.model.drop_xyz

    if input_num > 1024:
        sampling_ratio /= (input_num / 1024)
        strides[0] = int(2 * (input_num / 1024))
        print("Using sampling_ratio:", sampling_ratio)
        print("Using strides:", strides)

    params = {'name': 'Invariant ZPConv Model',
              'backbone': [],
              'na': na,
              'check_equiv': check_equiv,
              }

    dim_in = 1

    n_layer = len(mlps)
    stride_current = 1
    stride_multipliers = [stride_current]
    for i in range(n_layer):
        stride_current *= 2
        stride_multipliers += [stride_current]

    num_centers = [int(input_num / multiplier) for multiplier in stride_multipliers]
    radius_ratio = [initial_radius_ratio * multiplier**sampling_density for multiplier in stride_multipliers]
    radii = [r * input_radius for r in radius_ratio]
    weighted_sigma = [sigma_ratio * radii[0]**2]

    for idx, s in enumerate(strides):
        weighted_sigma.append(weighted_sigma[idx] * 2)

    for i, block in enumerate(mlps):
        block_param = []
        for j, dim_out in enumerate(block):
            lazy_sample = i != 0 or j != 0
            stride_conv = i == 0 or xyz_pooling != 'stride'
            neighbor = int(sampling_ratio * num_centers[i] * radius_ratio[i]**(1/sampling_density))
            kernel_size = 1
            if j == 0:
                inter_stride = strides[i]
                nidx = i if i == 0 else i+1
                if stride_conv:
                    neighbor *= 2
            else:
                inter_stride = 1
                nidx = i+1

            print(f"At block {i}, layer {j}!")
            print(f'neighbor: {neighbor}')
            print(f'stride: {inter_stride}')
            sigma_to_print = weighted_sigma[nidx]**2 / 3
            print(f'sigma: {sigma_to_print}')
            print(f'radius ratio: {radius_ratio[nidx]}')

            if na == 60:
                block_type = 'separable_block'
            elif na == 12:
                block_type = 'separable_s2_block'
            elif na < 60:
                block_type = 'inter_block'
            else:
                raise ValueError(f"na={na} not supported.")
            conv_param = {
                'type': block_type,
                'args': {
                    'dim_in': dim_in,
                    'dim_out': dim_out,
                    'kernel_size': kernel_size,
                    'stride': inter_stride,
                    'radius': radii[nidx],
                    'sigma': weighted_sigma[nidx],
                    'n_neighbor': neighbor,
                    'lazy_sample': lazy_sample,
                    'dropout_rate': dropout_rate,
                    'multiplier': kernel_multiplier,
                    'activation': 'leaky_relu',
                    'pooling': xyz_pooling,
                    'kanchor': na,
                    'norm': 'BatchNorm2d',
                }
            }
            if na == 12:
                conv_param['args']['sym_kernel'] = sym_kernel
            block_param.append(conv_param)
            dim_in = dim_out

        params['backbone'].append(block_param)

    params['outblock'] = {
            'dim_in': dim_in,
            'mlp': out_mlps,
            'fc': [64],
            'k': 40,
            'pooling': so3_pooling,
            'temperature': temperature,
            'kanchor':na,
            'feat_all_anchors':feat_all_anchors,
            'anchor_ab_loss': anchor_ab_loss,
            'fc_on_concat': fc_on_concat,
            'drop_xyz': drop_xyz,
    }

    if to_file is not None:
        with open(to_file, 'w') as outfile:
            json.dump(params, outfile, indent=4)

    model = ClsSO3ConvModel(params).to(device)
    return model

def build_model_from(opt, outfile_path=None):
    return build_model(opt, to_file=outfile_path)
