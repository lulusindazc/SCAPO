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

        self.root = os.environ.get('SCAPO_LIGHT_ROOT', root)  # override for servers without the dataset symlink target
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


        # import pdb; pdb.set_trace()
   
    def __len__(self):
        return len(self.instance_list)
    
    def __getitem__(self, index):
        instance_path = self.instance_list[index]
        instance_file = torch.load(instance_path)
        #Dummy color
        instance_file['color'] = 0.5 * torch.ones_like(instance_file['pc'])

        #Normalize point cloud center / scale
        # pc = instance_file['pc']
        # pc = (pc -  pc.mean(0, keepdims=True))
        # mean_center_distance = np.linalg.norm(pc, axis=-1).mean()
        instance_file['pc'], centroid, furthest_distance = normalize_to_box_light(instance_file['pc'])
        instance_file['pose_segs'][:,:3,-1] = (instance_file['pose_segs'][:,:3,-1] - centroid)/ (furthest_distance+0.000001)
       
        instance_file['part_pv_point'] = (instance_file['part_pv_point'] - centroid)/ (furthest_distance+0.000001)

        # Evaluation scale: report translation / pivot errors in the units of OP-Align
        # (point cloud scaled so that the mean distance to its mean is 0.25). The metric divides
        # errors by `expand`, so err_opalign = err_box * furthest_distance * 0.25 / mean_center_distance.
        pc_raw = instance_file['pc'] * (furthest_distance + 0.000001) + centroid
        pc_raw = pc_raw.reshape(-1, 3)
        mean_center_distance = torch.norm(pc_raw - pc_raw.mean(0, keepdim=True), dim=-1).mean()
        instance_file['expand'] = (mean_center_distance / (0.25 * (furthest_distance.reshape(()) + 0.000001))).float()
       
        # ###
        #print(instance_file['idx'].item(), mean_center_distance)
        # instance_file['pc'] = instance_file['pc'] / mean_center_distance * 0.25
        # instance_file['pose_segs'][:,:3,-1] = instance_file['pose_segs'][:,:3,-1] / mean_center_distance * 0.25
        # instance_file['part_pv_point'] = instance_file['part_pv_point'] / mean_center_distance * 0.25

        instance_file['index'] = index

        # print("part_pv_point", instance_file['part_pv_point'].shape, instance_file['part_pv_point'].min(0), instance_file['part_pv_point'].max(0))
        
        # import pdb
        # pdb.set_trace()
        name = os.path.basename(instance_path).replace('.pt', '')
        instance_file['name'] = name
        instance_file['path'] = os.path.dirname(instance_path)


         # align the input with root pose to help learn the 
        # pc_int=instance_file['pc']
        # ones = torch.ones_like(pc_int[..., :1])  # shape [B, 1024, 1]
        # pc_homo = torch.cat([pc_int, ones], dim=-1).unsqueeze(0)
        # p2 = torch.bmm(pc_homo,instance_file['pose_segs'][:1,...])[..., :3]
        # instance_file['pc'] = p2[0,...]
        return instance_file




# def visualize_and_save_point_cloud(points, probs, save_path):
#     """
#     Visualize and save a point cloud with part segmentation probabilities (torch version).
    
#     Args:
#         points (torch.Tensor): (N, 3) tensor of xyz coordinates.
#         probs (torch.Tensor): (N, C) tensor of part segmentation probabilities.
#         filename (str): File name to save the segmented point cloud.
#     """
#     # Step 1: Predict the most likely part label for each point
#     probs = (probs / (probs.sum(dim=1, keepdim=True) + 1e-8)).cpu().numpy()
 
#     labels = np.argmax(probs, axis=1)

#     # Step 2: Convert points to numpy
#     # points_np = points.cpu().numpy()

#     # Step 3: Generate colors based on predicted labels
#     num_parts = probs.shape[1]
#     cmap = plt.get_cmap("tab20")  # Up to 20 colors
#     colors = cmap(labels % 20)[:, :3]  # Map labels to colors

#     # Step 4: Create the point cloud object
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points)
#     pcd.colors = o3d.utility.Vector3dVector(colors)

#     # Step 5: Save the point cloud
#     o3d.io.write_point_cloud(save_path, pcd)
#     print(f"Segmented point cloud saved as: {save_path}")