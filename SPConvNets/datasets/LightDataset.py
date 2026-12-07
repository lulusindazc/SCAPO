import os
import json
from typing import Any
import numpy as np
import math
import sys
import torch
from torch.utils import data
import open3d as o3d
from glob import glob
from .data_utils import normalize_to_box_light


class LightDataset(data.Dataset):
    def __init__(
            self, root="./dataset/pc", npoints=1024, split='train', nmask=2, shape_type="laptop", partial = 0, args=None):
        super(LightDataset, self).__init__()

        self.root = os.environ.get('SCAPO_LIGHT_ROOT', root)
        self.npoints = npoints
        self.shape_type = shape_type
        self.split = split
        self.partial = partial
        self.args = args
        if self.partial:
            self.shape_root = os.path.join(self.root, 'partial', shape_type)
        else:
            self.shape_root = os.path.join(self.root, 'full', shape_type)
        self.instance_list = glob(os.path.join(self.shape_root, split, '*.pt'))

    def __len__(self):
        return len(self.instance_list)

    def __getitem__(self, index):
        instance_path = self.instance_list[index]
        instance_file = torch.load(instance_path)
        instance_file['color'] = 0.5 * torch.ones_like(instance_file['pc'])

        instance_file['pc'], centroid, furthest_distance = normalize_to_box_light(instance_file['pc'])
        instance_file['pose_segs'][:,:3,-1] = (instance_file['pose_segs'][:,:3,-1] - centroid)/ (furthest_distance+0.000001)

        instance_file['part_pv_point'] = (instance_file['part_pv_point'] - centroid)/ (furthest_distance+0.000001)

        pc_raw = instance_file['pc'] * (furthest_distance + 0.000001) + centroid
        pc_raw = pc_raw.reshape(-1, 3)
        mean_center_distance = torch.norm(pc_raw - pc_raw.mean(0, keepdim=True), dim=-1).mean()
        instance_file['expand'] = (mean_center_distance / (0.25 * (furthest_distance.reshape(()) + 0.000001))).float()

        instance_file['index'] = index

        name = os.path.basename(instance_path).replace('.pt', '')
        instance_file['name'] = name
        instance_file['path'] = os.path.dirname(instance_path)

        return instance_file
