import os
import json
from typing import Any
import numpy as np
import math
import sys
import torch
import copy
from torch.utils import data
import open3d as o3d
from glob import glob
from scipy.spatial.transform import Rotation as sciR
from .data_utils import normalize_to_box

class RealDataset(data.Dataset):
    def __init__(
            self, root="./dataset/", npoints=1024, split='train', nmask=2, shape_type="laptop", partial = 0, args=None):
        super(RealDataset, self).__init__()

        self.root = root
        self.npoints = npoints
        self.shape_type = shape_type
        self.split = split
        self.args = args
        self.shape_root = os.path.join(self.root, shape_type, self.split)
        self.instance_name_list = glob(os.path.join(self.shape_root, '*', '*', 'input_2', '*.npz'))
        if len(self.instance_name_list) == 0:
            # Check the category name!
            raise NotImplementedError
        
        self.instance_list = []
        for i in range(len(self.instance_name_list)):
            f = self.getitem(i)
            if len(f) >0:
                
                self.instance_list.append(f)

    
    def __len__(self):
        return len(self.instance_list)
    
    def __getitem__(self, index):
        
        f = copy.deepcopy(self.instance_list[index])

        #Sampling to Input Number
       
        sample_idx = np.random.choice(f['pc'].shape[0], self.npoints,replace=f['pc'].shape[0] < self.npoints)
        pc = f['pc'][sample_idx,:]
        # import pdb;pdb.set_trace()
        
        color = f['color'][sample_idx,:]
        label = f['label'][sample_idx]
        pose = f['pose_segs']
        expand = f['expand']
        center = f['center']
        part_pv_point = f['part_pv_point']
        part_axis = f['part_axis']
        name = f['name']

        ###########
        ###remove points with invalid and noisy segmentations
        # num_parts = pose.shape[0]#data1['label'].max().item() +1 #data1['pose_segs'].shape[0] #
        # if label.max().item() >= num_parts:
        #     noisy_labels = label.max().item() - num_parts
        #     label = label-(noisy_labels+1)
        # # else:
        # valid_mask = label>=0
        # pc = pc[valid_mask]
        # color = color[valid_mask]
        # label = label[valid_mask]


        output = {
            'pc': pc,
            'color': color,
            'label': label,
            'part_pv_point': part_pv_point,
            'part_axis': part_axis,
            'pose_segs': pose,
            'expand': expand,
            'center': center,
            'idx': torch.tensor(index, dtype=torch.int64),
            'name': name,
            'sample_idx': sample_idx,
        }

        return output

    def getitem(self, index):
        npz_path = self.instance_name_list[index]
        npz = np.load(npz_path, allow_pickle=True)['arr_0'].item()
        try:
            part_r = npz['part'][:,:9].reshape(-1,3,3)
            part_t = npz['part'][:,9:12]
            part_s = npz['part'][:,12:]
            joint_t = npz['joint'][:,:3]
            joint_d = npz['joint'][:,3:6]
        except:
            print('Load Fail at',npz_path)
            return self.getitem(index+1)
        # import pdb;pdb.set_trace()
        name = os.path.basename(npz_path).replace('.npz', '')
        #Capture detected valid points
        mask = np.logical_and(npz['pc'].sum(-1) != 0, npz['detection'])
        pc = npz['pc'][mask]
        color = npz['color'][mask]
        seg = npz['segmentation'][mask]

        pc, mean_center, mean_center_distance, mask_v=normalize_to_box(pc, output_mask=True)
        # if mask_v.sum()>=self.npoints:
        #     print(color)
        color = color[mask_v]
        seg = seg[mask_v]
        
        if color.shape[0]!=pc.shape[0]:
            print(pc.shape)
            print(color.shape)
            print(seg.shape)
            raise ValueError("Mismatch in number of points between color and xyz")

        # import pdb;pdb.set_trace()
        if pc.shape[0] >= self.npoints:
    
            part_t = (part_t-mean_center) / mean_center_distance 
            part_s = (part_s-mean_center) / mean_center_distance 
            joint_t = (joint_t-mean_center) / mean_center_distance

            # import pdb;pdb.set_trace()
            part_rt = np.concatenate([part_r, part_t.reshape(-1,3,1)],axis=-1)
            part_rt = np.concatenate([part_rt, np.array([[[0,0,0,1]]]).repeat(part_rt.shape[0],0)], axis=1)
            
            instance_file = {
                'pc': torch.tensor(pc, dtype=torch.float32),
                'color': torch.tensor(color, dtype=torch.float32),
                'label': torch.tensor(seg, dtype=torch.int64), # Part Segmentation
                'part_pv_point': torch.tensor(joint_t, dtype=torch.float32), # Joint Position
                'part_axis': torch.tensor(joint_d, dtype=torch.float32), # Joint Direction
                'pose_segs': torch.tensor(part_rt, dtype=torch.float32), # Part Transformation
                'expand': torch.tensor(1.0 / mean_center_distance, dtype=torch.float32), # errors / expand -> raw units (OP-Align protocol: 0.5 == 5cm)
                'center': torch.tensor(mean_center, dtype=torch.float32), # Normalize translation
                'name':name,
                #'label': torch.zeros((pc.shape[0]), dtype=torch.int64), # Part Segmentation
                #'part_pv_point': torch.zeros((1,3), dtype=torch.float32), # Joint Position
                #'part_axis': torch.zeros((1,3), dtype=torch.float32), # Joint Direction
                #'pose_segs': torch.eye(4, dtype=torch.float32), # Part Transformation
                }
            return instance_file
        else:
            return {}

    def augmentation_noise(self, pc, scale = 1e-3):
        noise = torch.randn_like(pc)
        noise *= scale
        return pc + noise
