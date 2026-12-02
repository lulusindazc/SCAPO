import os
import torch
import itertools
import torch.nn as nn
import json
import SPConvNets.utils.pc_utils.pc_utils as pc_utils
import SPConvNets.models.atlas.utils as atlas_utils
from SPConvNets.models.encoder_decoder.networks import SimpleRot, ComplexRot
from SPConvNets.models.encoder_decoder.networks import VNTSimpleEncoder
from SPConvNets.models.encoder_decoder.networks import PointTransMLPAdjDecoder, PatchDeformMLPAdjDecoder
from SPConvNets.models.RandD.RandD import DeformKeypoint, RetrievalNet, KeypointExaction, RetrievalNetV2,KeypointExactionV2, RTHead, Encoder, RTExpMLP, DeltaSkinningWeights
import numpy as np
from sklearn.cluster import KMeans
import open3d as o3d
from SPConvNets.models.geom_utils import *

EPS = 1e-10

class ComposeNetwork(nn.Module):
    def __init__(self, block, layer):
        super().__init__()
        self.block = block        # nn.Sequential
        self.layer = layer        # nn.Module

    def forward(self, x):
        x = self.block(x)         # run block first
        x = self.layer(x)         # then the single layer
        return x

def get_canonical_prototypes(ply_path, num_parts):
    """
    Load canonical shape from .ply file and compute K canonical anchors via k-means.
    
    Args:
        ply_path (str): path to canonical shape file (.ply)
        num_parts (int): number of parts K

    Returns:
        canon_points: torch.Tensor (K, 3) canonical prototype positions
        pc_canon: torch.Tensor (M, 3) full canonical point cloud
    """
    # ---- Load .ply point cloud ----
    pcd = o3d.io.read_point_cloud(ply_path)
    pc_canon = np.asarray(pcd.points)  # (M, 3)
    # import pdb; pdb.set_trace()
    if pc_canon.shape[0] < num_parts:
        raise ValueError(f"Canonical shape has only {pc_canon.shape[0]} points, "
                         f"but you requested {num_parts} prototypes.")
    
    # ---- K-means clustering to find canonical anchors ----
    kmeans = KMeans(n_clusters=num_parts, random_state=0, n_init=10).fit(pc_canon)
    canon_points = kmeans.cluster_centers_  # (K, 3)

    # ---- Convert to torch tensors ----
    pc_canon = torch.from_numpy(pc_canon).float()
    canon_points = torch.from_numpy(canon_points).float()
    
    return canon_points#, pc_canon



class I_RED_rd_lbs_exe(nn.Module):
    def __init__(self, opt,save_path="",device=None):
        super(I_RED_rd_lbs_exe, self).__init__()
        self.opt = opt
        self.num_parts = opt.cross_seg_class
        self.device = device
        # learnable anchors (initialized from canonical)
        # import pdb; pdb.set_trace()
        if not os.path.exists(save_path):
            canon_prototypes = 2 * torch.rand(self.num_parts, 3) - 1
        else: #os.path.join(os.path.dirname(resume_path).replace("ckpt","viz_cano"),"shape_prior_test.ply")
            canon_prototypes =  get_canonical_prototypes(save_path, self.num_parts)  # (K, 3)
        # self.anchors = nn.Parameter(canon_prototypes.clone())  # (K, 3)
        # target (fixed) canonical anchors for regularization
        self.register_buffer("canon_targets", canon_prototypes)

        # part embeddings + decoder768
        self.part_embeddings = nn.Parameter(torch.randn(self.num_parts, 768))
        self.part_decoder = PointTransMLPAdjDecoder(opt, mode='full',extra_feature_dim=768)

        ###
        self.t_embed_dim = 128
        self.delta_skin = DeltaSkinningWeights(in_channels=opt.base_encoder_nlatent+self.t_embed_dim,
                                out_channels=self.num_parts)
        embed_net = nn.Embedding
        
        self.pose_code = nn.Sequential(
            nn.Linear(opt.base_encoder_nlatent, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.t_embed_dim),
        ) #embed_net(self.opt.num_fr, self.t_embed_dim)

        orient =  torch.Tensor([[1,0,0,0]])#.to(device)
        orient = orient.repeat(self.num_parts,1)
        scale = torch.zeros(self.num_parts,3)#.to(device)
        bones = torch.cat([canon_prototypes.clone(), orient, scale],-1)
        self.bones = nn.Parameter(bones)

        # self.body_rts = nn.Sequential(self.pose_code,
        #                         RTHead(use_quat=False, 
        #                         in_channels=self.t_embed_dim,
        #                         out_channels=6*self.num_parts))
        self.RTHead=RTHead(use_quat=False, 
                                in_channels=self.t_embed_dim,
                                out_channels=6*self.num_parts)
        self.body_rts = ComposeNetwork(self.pose_code,self.RTHead)
        self.obj_scale = 10.0
        skin_aux = torch.Tensor([0,self.obj_scale]) 
        self.skin_aux = nn.Parameter(skin_aux)
        self.rest_pose_code = embed_net(1, self.t_embed_dim)


        self.netEncoder = VNTSimpleEncoder(opt, global_feat=True, feature_transform=True)
        if self.opt.base_decoder_name == 'point':
            self.netDecoder = PointTransMLPAdjDecoder(opt, mode='full')
        else:
            self.netDecoder = PatchDeformMLPAdjDecoder(opt)
        self.netDecoder.apply(atlas_utils.weights_init)
        if self.opt.base_rot_net_name == 'simple':
            self.netRotation = SimpleRot(opt.base_rot_nlatent // 2 // 3, opt.base_rot_which_strict_rot)
        else:
            self.netRotation = ComplexRot((opt.base_nlatent // 3), opt.base_rot_which_strict_rot)
        

    def forward_test(self, pc_full, color = None, use_color=None, mode='cross'):
       
        # import pdb; pdb.set_trace()
        if use_color:
            pc_full1= torch.cat((pc_full,color.permute(0,2,1)),dim=1)
        else:
            pc_full1 = pc_full

        if mode == 'cross_full':
            inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full1, mode=mode)
        else:
            inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full1, mode='cross') # inv_z:(B,D_latent-768) eq_z:(B, 128, 3,1)  inv_z: (B,1,3)
            eq_z_all, x_center = None, None
        
        decoded_pc_inv, decoded_pc_inv_f = self.netDecoder(inv_z) #(B, N,3)  
        
        rot_mat = self.netRotation(eq_z) # (B, 3, 3)
        
        recon_pc = (torch.matmul(decoded_pc_inv, rot_mat) + t_vec).permute(0, 2, 1)
        pc_at_inv = torch.matmul(pc_full.permute(0, 2, 1) - t_vec, rot_mat.transpose(1, 2)).permute(0, 2, 1)
        recon_pc_inv = decoded_pc_inv.permute(0, 2, 1)
        # import pdb; pdb.set_trace()
        pred_recon = {
            'pc': pc_full,
            'recon_pc': recon_pc,
            'pc_at_inv': pc_at_inv,
            'recon_pc_inv': recon_pc_inv,
            'rot': rot_mat,
            'inv_z': inv_z,
            'inv_z_p': inv_z_p,
            'eq_z': eq_z,
            't_vec': t_vec,
            "eq_z_all": eq_z_all,
            "x_center": x_center,
        }
        ret={
            "pred_recon": pred_recon,
            'inv_f': inv_z,
            'inv_f_p': inv_z_p,
            'recon_pc': pc_at_inv,
            'rot':rot_mat,
            't':t_vec,
            'decoded_pc_inv_f':decoded_pc_inv_f
            }
           
        return ret

    def forward_full_base(self, pc_full, mode='cross'):
        # pc_full = torch.cat([input_list['pc_full'],self.pc_cano.unsqueeze(0).permute(0,2,1)],dim=0)
        # pc_full  = input_list['pc_full']
        # if mode == 'cross_full':
        #     inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full, mode=mode)
        # else:
        inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full, mode='cross') # inv_z:(B,D_latent-768) eq_z:(B, 128, 3,1)  inv_z: (B,1,3)
            # eq_z_all, x_center = None, None
        
        decoded_pc_inv, patches = self.netDecoder(inv_z) #(B, N,3)  
        
        rot_mat = self.netRotation(eq_z) # (B, 3, 3)
        
        recon_pc = (torch.matmul(decoded_pc_inv, rot_mat) + t_vec).permute(0, 2, 1)
        pc_at_inv = torch.matmul(pc_full.permute(0, 2, 1) - t_vec, rot_mat.transpose(1, 2)).permute(0, 2, 1)
        recon_pc_inv = decoded_pc_inv.permute(0, 2, 1)

        pred_recon = {
            'pc': pc_full,
            'recon_pc': recon_pc,
            'pc_at_inv': pc_at_inv,
            'recon_pc_inv': recon_pc_inv,
            'rot': rot_mat,
            'inv_z': inv_z,
            'inv_z_p': inv_z_p,
            'eq_z': eq_z,
            't_vec': t_vec,
            # 't_rand': input_list['rand_t'],
        }

        pred_add_noise = {}
        pred_fps = {}
        pred_remove_knn = {}
        pred_resample = {}
        pred_randRT = {}
        pred_can_rot = {}
        pred_rd_full = {
            "pred_recon": pred_recon,
            "pred_add_noise": pred_add_noise,
            "pred_fps": pred_fps,
            "pred_remove_knn": pred_remove_knn, 
            "pred_resample": pred_resample,
            "pred_randRT": pred_randRT,
            "pred_can_rot": pred_can_rot,
            'inv_f': inv_z,
            'inv_f_p': inv_z_p,
            'recon_pc': pc_at_inv,
            'rot':rot_mat,
            't':t_vec,
            'patches': patches,
        }

        return pred_rd_full
    
    def forward_full(self, input_list, mode='cross'):
        pc_full = input_list['pc_full']
        # if mode == 'cross_full':
        #     inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full, mode=mode)
        # else:
        inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full, mode='cross') # inv_z:(B,D_latent-768) eq_z:(B, 128, 3,1)  inv_z: (B,1,3)
            # eq_z_all, x_center = None, None
        
        decoded_pc_inv, patches = self.netDecoder(inv_z) #(B, N,3)  
        
        rot_mat = self.netRotation(eq_z) # (B, 3, 3)
        
        recon_pc = (torch.matmul(decoded_pc_inv, rot_mat) + t_vec).permute(0, 2, 1)
        pc_at_inv = torch.matmul(pc_full.permute(0, 2, 1) - t_vec, rot_mat.transpose(1, 2)).permute(0, 2, 1)
        recon_pc_inv = decoded_pc_inv.permute(0, 2, 1)

        pred_recon = {
            'pc_ori':input_list['pc_ori'],
            'pc': pc_full,
            'recon_pc': recon_pc,
            'pc_at_inv': pc_at_inv,
            'recon_pc_inv': recon_pc_inv,
            'rot': rot_mat,
            'rot_raw': self.netRotation.last_raw,
            'inv_z': inv_z,
            'inv_z_p': inv_z_p,
            'eq_z': eq_z,
            't_vec': t_vec,
            't_rand': input_list['rand_t'],
        }
        pred_add_noise = {}
        pred_fps = {}
        pred_remove_knn = {}
        pred_resample = {}
        pred_randRT = {}
        pred_can_rot = {}

        if self.opt.full_add_noise:
            noised_pc = input_list['pc_noised']
            # if color is not None:
            #     noised_pc= torch.cat((noised_pc,color.permute(0,2,1)),dim=1)
            noise_inv_z, _, noise_eq_z, t_noised_vec = self.netEncoder(noised_pc)
            noised_rot_mat = self.netRotation(noise_eq_z)
            pred_add_noise['rot_aug'] = noised_rot_mat
            pred_add_noise['t_aug'] = t_noised_vec
            pred_add_noise['rot'] = rot_mat
            pred_add_noise['t'] = t_vec
            
        if self.opt.full_randRT:
            randRT_pc = input_list['pc_randRT']
            # if color is not None:
            #     randRT_pc= torch.cat((randRT_pc,color.permute(0,2,1)),dim=1)
           
            randRT_inv_z, randRT_inv_z_p, randRT_eq_z, t_randRT_vec = self.netEncoder(randRT_pc, mode=mode)
            randRT_decoded_pc_inv, _ = self.netDecoder(randRT_inv_z)
            
            pred_randRT['pc'] = pc_at_inv
            pred_randRT['pc_randRT'] = randRT_decoded_pc_inv

        if self.opt.full_apply_can_rot:
            
            rotated_recon, trot, rand_t = pc_utils.rotate(recon_pc_inv, "so3", self.opt.base_device, return_trot=True)
           
            pred_can_rot = self.transform_apply_can_rot(rotated_recon,trot, rand_t)
    
            
        pred_rd_full = {
            "pred_recon": pred_recon,
            "pred_add_noise": pred_add_noise,
            "pred_fps": pred_fps,
            "pred_remove_knn": pred_remove_knn, 
            "pred_resample": pred_resample,
            "pred_randRT": pred_randRT,
            "pred_can_rot": pred_can_rot,
            'inv_f': inv_z,
            'inv_f_p': inv_z_p,
            'recon_pc': pc_at_inv,
            'rot':rot_mat,
            't':t_vec,
        }

        return pred_rd_full

    def forward(self, input_list,mode="full"):
        pred_f_RandD=self.forward_full(input_list)
        if mode=="full":
            
            return pred_f_RandD
       
    def get_optim_params(self):

        params = itertools.chain(self.netEncoder.parameters(),self.netDecoder.parameters(),self.netRotation.parameters())
        return params
    
    def correct_bones(self, bones_rst, inverse=False):
        # bones=>bones_rst
        bones_rst = bones_rst.clone()
        rest_pose_code =  self.rest_pose_code
        rest_pose_code = rest_pose_code(torch.Tensor([0]).long().to(self.device))
        rts_head = self.RTHead
        bone_rts_rst = rts_head(rest_pose_code)[0] # 1,B*12
        if inverse:
            bone_rts_rst = rtk_invert(bone_rts_rst, self.num_parts)
        bones_rst = bone_transform(bones_rst, bone_rts_rst, is_vec=True)[0] 
        return bones_rst, bone_rts_rst
    
    def correct_rest_pose(self, bone_rts_fw, bone_rts_rst):
        # delta rts
        bone_rts_fw = bone_rts_fw.clone()
        rts_shape = bone_rts_fw.shape
        bone_rts_rst_inv = rtk_invert(bone_rts_rst, self.num_parts)
        bone_rts_rst_inv = bone_rts_rst_inv.repeat(rts_shape[0],rts_shape[1],1)
        bone_rts_fw = rtk_compose(bone_rts_rst_inv, bone_rts_fw)
        return bone_rts_fw

    def transform_apply_can_rot(self, rotated_recon,trot, rand_t,color=None):
        pred_can_rot = {}
        # if color is not None:
        #     rotated_recon = torch.cat((rotated_recon,color.permute(0,2,1)),dim=1)
        expected_rot = trot
        # import pdb; pdb.set_trace() 
        _, _, rotated_recon_eq_z, t_rot_can_vec = self.netEncoder(rotated_recon.detach())
        rotated_recon_rot_mat = self.netRotation(rotated_recon_eq_z).squeeze(-1)
        pred_can_rot['rot_aug'] = rotated_recon_rot_mat
        pred_can_rot['t_aug'] = t_rot_can_vec
        pred_can_rot['rot'] = expected_rot
        pred_can_rot['t'] = torch.zeros_like(t_rot_can_vec, device=self.opt.base_device)
        return pred_can_rot

    def online_data_augment(self, pc, color= None, use_rand_trans=True):
        pc = pc.permute(0, 2, 1).to(self.opt.base_device)
        input_list = {}
        input_list['color'] = color
        input_list['pc_ori'] = pc
        # False
        if self.opt.full_downsample:
            pc = pc_utils.sample(pc.clone().detach(), self.opt.full_resample_npoints, self.opt.base_device)
        # True
        # import pdb; pdb.set_trace()
        if use_rand_trans:
            pc, trot, rand_t = pc_utils.rotate(pc, self.opt.base_rot, self.opt.base_device, t=self.opt.base_se3_T,
                                       return_trot=True)
            input_list['pc_full'] = pc
            input_list['rand_tort'] = trot
            input_list['rand_t'] = rand_t
        # True
        # add randn bias 
        if self.opt.full_add_noise:
            noised_pc = pc.clone() + self.opt.full_noise_amp * torch.randn(pc.size(), device=self.opt.base_device)
            input_list['pc_noised'] = noised_pc
        # False
        # what
        if self.opt.full_remove_knn:
            id_to_remove = torch.randint(0, pc.size(2), (pc.size(0), 1), device=self.opt.base_device).contiguous()
            pc_part = pc_utils.remove_knn(pc.clone().detach().contiguous(), id_to_remove,
                                          k=self.opt.full_remove_knn_points, device=self.opt.base_device)
            input_list['pc_part'] = pc_part
        # False
        # FPS
        if self.opt.full_fps:
            num_fps_points = torch.randint(self.opt.full_min_num_fps_points,
                                           self.opt.full_max_num_fps_points, (1,)).item()
            pc = pc.clone().detach()
            _, new_pc = pc_utils.farthest_point_sample_xyz(pc.transpose(1, 2), num_fps_points)
            pc_fps = new_pc.transpose(1, 2).detach()
            input_list['pc_fps'] = pc_fps
        # False
        # 2500 points
        if self.opt.full_resample:
            pc_sample = pc_utils.sample(pc.clone().detach(), self.opt.full_resample_npoints, self.opt.base_device)
            input_list['pc_sample'] = pc_sample
        # True
        if self.opt.full_randRT:
            pc_randRT = pc_utils.rotate(pc, self.opt.base_rot, self.opt.base_device,
                                        t=self.opt.base_se3_T, return_trot=False)
            input_list['pc_randRT'] = pc_randRT
        # import pdb
        # pdb.set_trace()
        return input_list


def get_shape_prior_path(opt, required=False):
    """Path of the Stage-1 category shape prior for the current run mode.

    Uses --shape-prior-dir if given, otherwise <run>/viz_cano next to the
    checkpoint passed with --resume-path (the layout written by Stage 1).
    """
    prior_dir = getattr(opt, 'shape_prior_dir', None)
    if prior_dir is None and getattr(opt, 'resume_path', None):
        prior_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(opt.resume_path))), 'viz_cano')
    path = os.path.join(prior_dir, 'shape_prior_{}_finer.ply'.format(opt.run_mode)) if prior_dir else ''
    if required and not os.path.exists(path):
        raise FileNotFoundError(
            "Stage-1 shape prior not found at '{}'. Run Stage 1 in test mode with --save_vis 1 "
            "to export it, or point --shape-prior-dir to the folder containing "
            "shape_prior_{}_finer.ply.".format(path, opt.run_mode))
    return path

def build_model(opt, 
                # initial_radius_ratio = 0.2,
                sampling_ratio = 0.4,
                sampling_density = 0.5,
                kernel_density = 1,
                kernel_multiplier = 2,
                input_radius = 1.0,
                sigma_ratio= 0.5, # 0.1
                xyz_pooling = None,
                so3_pooling = "max",to_file=None):
    device = opt.device
    input_num = opt.model.input_num
    # import pdb; pdb.set_trace()
    # dropout_rate = opt.model.dropout_rate
    # temperature = opt.train_loss.temperature
    # so3_pooling =  opt.model.flag
    # na = 1 if opt.model.kpconv else opt.model.kanchor
    # feat_all_anchors = opt.model.feat_all_anchors
    # anchor_ab_loss = opt.train_loss.anchor_ab_loss
    # fc_on_concat = opt.model.fc_on_concat
    # sym_kernel = not opt.model.no_sym_kernel
    check_equiv = opt.debug_mode == 'check_equiv'
    # drop_xyz = opt.model.drop_xyz
    # permute_soft = opt.model.permute_soft

    # if input_num > 1024:
    #     sampling_ratio /= (input_num / 1024)
    #     strides[0] = int(2 * (input_num / 1024))
    #     print("Using sampling_ratio:", sampling_ratio)
    #     print("Using strides:", strides)

    params = {'name': 'Invariant VNN_MLP Model_RD',
            #   'backbone': [],
            #   'na': na,
            #   'check_equiv': check_equiv,
              }

    dim_in = 3

   
    params['cage_deform_net']={
        "cross_seg_dim_input": opt.model.cross_seg_dim_input,
        # "cross_seg_class": opt.cross_seg_class,
    }
    params['full_keypoint_net']={
        "cross_keypoint_pred_dim_input": opt.model.base_encoder_nlatent*2,
        "cross_seg_class": opt.model.cross_seg_class,
    }
    params['full_retrieval_net']={
        "cross_retrieval_dim_input": opt.model.base_encoder_nlatent,
    }
    params['full_seg_net']={
        "cross_seg_dim_input": opt.model.cross_seg_dim_input,
        "cross_seg_class": opt.model.cross_seg_class,
    }
   
    if opt.equi_settings.dataset_type == 'Real':
        opt.model.full_add_noise = False
        opt.model.full_randRT = False
        opt.model.full_apply_can_rot = 0

    # if to_file is not None:
    #     with open(to_file, 'w') as outfile:
    #         json.dump(params, outfile, indent=4)
    # # import pdb; pdb.set_trace() resume_path=opt.resume_pathf
    # model = I_RED_rd_lbs_exe(opt.model, save_path="log/model_full/{}/viz_cano/shape_prior_{}.ply".format(opt.equi_settings.shape_type,opt.run_mode),device=device).to(device)
    if to_file is not None:
        with open(to_file, 'w') as outfile:
            json.dump(params, outfile, indent=4)
    # model = I_RED_rd_lbs_exe(opt.model,resume_path=opt.resume_pathf,device=device).to(device)
    model = I_RED_rd_lbs_exe(opt.model, save_path=get_shape_prior_path(opt, required=False),device=device).to(device)
    
    return model

def build_model_from(opt, outfile_path=None):
    return build_model(opt, to_file=outfile_path)



