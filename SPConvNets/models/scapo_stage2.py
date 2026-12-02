import os
import torch
import itertools
import torch.nn as nn
import json
import SPConvNets.utils.pc_utils.pc_utils as pc_utils
import SPConvNets.models.atlas.utils as atlas_utils
from SPConvNets.models.RandD.SegNet import Seg_net,Seg_netV1
from SPConvNets.models.encoder_decoder.networks import SimpleRot, ComplexRot
from SPConvNets.models.encoder_decoder.networks import VNTSimpleEncoder
from SPConvNets.models.encoder_decoder.networks import PointTransMLPAdjDecoder, PatchDeformMLPAdjDecoder
from SPConvNets.models.RandD.RandD import DeltaShape,KeypointExactionV2, ResnetPointnet1, DeltaSkinningWeights, RTHead_joint_relative,RTHead_joint
import numpy as np
from SPConvNets.utils.lietorch import ExpSO3
from sklearn.cluster import KMeans
import open3d as o3d
from SPConvNets.models.geom_utils import *

EPS = 1e-10

class DGCNNEnc(nn.Module):
    """--s2_segnet_enc dgcnn: per-point features (3 EdgeConv layers, dynamic kNN graph) + max-pooled global feature.
    Input xyz (B,N,3) -> (B,N,256+512). Gives the segmentation head trainable local AND whole-shape context (articulation
    state)."""
    def __init__(self, k=16, din=3):
        super().__init__()
        self.k = k
        self.e1 = nn.Sequential(nn.Linear(2 * din, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2))
        self.e2 = nn.Sequential(nn.Linear(128, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2))
        self.e3 = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU(0.2))
        self.g = nn.Sequential(nn.Linear(256, 512), nn.LeakyReLU(0.2))

    def edge(self, x):
        idx = torch.cdist(x, x).topk(self.k, largest=False)[1]
        nb = x[torch.arange(x.shape[0], device=x.device)[:, None, None], idx]
        return torch.cat([nb - x.unsqueeze(2), x.unsqueeze(2).expand_as(nb)], -1)

    def forward(self, xyz):
        f1 = self.e1(self.edge(xyz)).max(2)[0]; f2 = self.e2(self.edge(f1)).max(2)[0]; f3 = self.e3(self.edge(f2)).max(2)[0]
        f = torch.cat([f1, f2, f3], -1)
        return torch.cat([f, self.g(f).max(1, keepdim=True)[0].expand(-1, f.shape[1], -1)], -1)


class ComposeNetwork(nn.Module):
    def __init__(self, block, layer):
        super().__init__()
        self.block = block        # nn.Sequential
        self.layer = layer        # nn.Module

    def forward(self, x):
        x = self.block(x)         # run block first
        x = self.layer(x)         # then the single layer
        return x

def normalize_logits(logits):
    mean = logits.mean(dim=-1, keepdim=True)
    std = logits.std(dim=-1, keepdim=True) + 1e-6
    return (logits - mean) / std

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
    
    return canon_points, pc_canon




def label_one_hot(seg, num_parts):
    """One-hot part labels. Real-world data use 0 = background/noise and 1..P = parts;
    background points get an all-zero row."""
    if seg.max() >= num_parts:
        return F.one_hot(seg, num_classes=num_parts + 1)[..., 1:].float()
    return F.one_hot(seg, num_classes=num_parts).float()

class I_RED_rd_lbs_exe2(nn.Module):
    def __init__(self, opt, save_path="",device=None):
        super(I_RED_rd_lbs_exe2, self).__init__()
        self.opt = opt
        self.num_parts = opt.cross_seg_class
        self.device = device
        self.t_embed_dim = 128
        # embed_net = nn.Embedding
        canon_prototypes, pc_cano =  get_canonical_prototypes(save_path, self.num_parts)  # (K, 3)
        self.cano_inv_prior = torch.load(save_path.replace(".ply",'_feature_embeddings.pt'))
        # self.register_buffer("canon_targets", canon_prototypes)
        self.pc_cano = pc_cano.to(device)
    
        orient =  torch.Tensor([[1,0,0,0]])#.to(device)
        orient = orient.repeat(self.num_parts,1)
        scale = torch.zeros(self.num_parts,3)#.to(device)
        bones = torch.cat([canon_prototypes, orient, scale],-1)
        self.bones = nn.Parameter(bones)
        self.joint_type = opt.joint_type
        
        self.body_rts3 = ResnetPointnet1(nmask=self.num_parts, njoint=self.num_parts-1, joint_type=self.joint_type)
        # self.body_rts3 = self.RTHead2#ComposeNetwork(self.pose_code,self.RTHead)
        self.obj_scale = 10.0
        skin_aux = torch.Tensor([0,self.obj_scale]) 
        self.skin_aux = nn.Parameter(skin_aux)
       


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

        enc = getattr(opt, 's2_segnet_enc', '') or ''
        if getattr(opt, 's2_segnet_xyz', 0) or enc:   # segmentation net also sees canonical coordinates / a point encoder
            import copy as _copy
            _o = _copy.copy(opt)
            _o.cross_seg_dim_input = opt.cross_seg_dim_input + (3 if getattr(opt, 's2_segnet_xyz', 0) else 0) + (768 if enc else 0)
            self.full_seg_net = Seg_net(_o)
        else:
            self.full_seg_net = Seg_net(opt)
        if enc:   # --s2_segnet_enc dgcnn: trainable point encoder for the segmentation head
            self.seg_enc = DGCNNEnc(16)
        self.full_keypoint_net = KeypointExactionV2(opt)

        self.output_pts = 1024
        self.y_base = nn.Parameter(self.pc_cano) #torch.nn.init.xavier_uniform_(nn.Parameter(torch.zeros(self.output_pts, 3)))

        # self.delta_shape = DeltaShape(in_channels=opt.base_encoder_nlatent,
        #                         out_channels=3*self.output_pts)
        self.delta_shape1 = DeltaSkinningWeights(in_channels=192,
                                out_channels=3)
        

    def segnet(self, inv_f, emb, xyz):
        """Per-point segmentation logits. --s2_segnet_xyz 1: canonical coordinates appended to the features; 2: coordinates
        relative to the per-instance median point. --s2_segnet_xyz_aug / _raug: random per-instance shift / rotation of the
        coordinates in training."""
        mode = int(getattr(self.opt, 's2_segnet_xyz', 0) or 0)
        enc = getattr(self.opt, 's2_segnet_enc', '') or ''
        if mode:
            if mode == 2:
                xyz = xyz - xyz.median(dim=1, keepdim=True)[0]
            aug = float(getattr(self.opt, 's2_segnet_xyz_aug', 0) or 0)
            if aug > 0 and self.training:
                xyz = xyz + aug * torch.randn(xyz.shape[0], 1, 3, device=xyz.device, dtype=xyz.dtype)
            raug = float(getattr(self.opt, 's2_segnet_xyz_raug', 0) or 0)   # degrees
            if raug > 0 and self.training:
                B_ = xyz.shape[0]
                ax = F.normalize(torch.randn(B_, 3, device=xyz.device, dtype=xyz.dtype), dim=-1)
                th = (torch.rand(B_, 1, device=xyz.device, dtype=xyz.dtype) * 2 - 1) * raug * np.pi / 180
                K_ = torch.zeros(B_, 3, 3, device=xyz.device, dtype=xyz.dtype)
                K_[:, 0, 1], K_[:, 0, 2], K_[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
                K_ = K_ - K_.transpose(1, 2)
                Ra = torch.linalg.matrix_exp(K_ * th[..., None])
                c_ = xyz.median(dim=1, keepdim=True)[0]
                xyz = torch.matmul(xyz - c_, Ra.transpose(1, 2)) + c_
            emb = torch.cat([emb, xyz], dim=-1)
        if enc:
            emb = torch.cat([emb, self.seg_enc(xyz)], dim=-1)
        return self.full_seg_net(inv_f, emb)

    def seg_weights(self, skin, feat=None, probs=None):
        """Part weights used by LBS, the losses and the evaluation. --s2_seg_source skin: skinning field softmax(100 * skin);
        segnet: segmentation network softmax(feat), or the given probs. Returns (logits, weights)."""
        src = getattr(self.opt, 's2_seg_source', 'skin')
        if src == 'segnet' and feat is not None:
            w = torch.softmax(feat, dim=-1)
        elif src == 'segnet' and probs is not None:
            w = probs
        else:
            return skin, torch.softmax(skin * 100, dim=-1)
        return torch.log(w + 1e-8), w

    def template_delta(self, patches, inv_f):
        """Per-instance residual of the template Y_X = y_base + delta (scaled by --s2_delta_shape)."""
        return self.delta_shape1(patches) * float(self.opt.s2_delta_shape)

    def angle_search_loss(self, X, Y, T_xy, c2, d2, a1, a2, logw_x, logw_y):
        """Angle-search losses (--s2_as_w, --s2_as_ang_w): segmentation labels and relative joint angles from a grid search
        of the opening angle about the predicted template-space joint."""
        from pytorch3d.ops import knn_points
        Bn, N, _ = X.shape; P = self.num_parts; J = P - 1
        margin = 0.02
        with torch.no_grad():
            r = T_xy.detach().reshape(Bn, P, 3, 4)
            base = torch.einsum('bij,bnj->bni', r[:, 0, :, :3], X.detach()) + r[:, 0, None, :, 3]
            Yd = Y.detach()
            nn_d = lambda q: knn_points(q, Yd, K=1).dists[..., 0].clamp(min=0).sqrt()
            d0 = nn_d(base)
            grid = torch.linspace(-np.pi / 2, np.pi / 2, 37, device=X.device)
            res, maps, best_t = [d0], [base], []
            for j in range(J):
                axis = F.normalize(d2[:, j].detach(), dim=-1); piv = c2[:, j].detach()[:, None]
                D, Xr = [], []
                for t in grid:
                    xr = torch.einsum('bij,bnj->bni', ExpSO3(axis * t), base - piv) + piv
                    Xr.append(xr); D.append(nn_d(xr))
                D = torch.stack(D, 1)                                     # B,T,N
                ti = torch.minimum(D, d0[:, None]).mean(-1).argmin(1)      # B
                ar = torch.arange(Bn, device=X.device)
                best_t.append(grid[ti]); res.append(D[ar, ti]); maps.append(torch.stack(Xr, 1)[ar, ti])
            allD = torch.stack(res, -1)                                    # B,N,P
            ds, idx = allD.sort(-1)
            lab = idx[..., 0]; mask = ((ds[..., 1] - ds[..., 0]) > margin).float()
            Xm = torch.gather(torch.stack(maps, 2), 2, lab[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
            Xm = Xm + (1 - mask)[..., None] * 1e3                          # ignored points cannot be matched
            kn = knn_points(Yd, Xm, K=1)
            lab_y = torch.gather(lab, 1, kn.idx[..., 0]); mask_y = (kn.dists[..., 0].clamp(min=0).sqrt() < 0.05).float()
            best_t = torch.stack(best_t, 1)                                # B,J
        ce = lambda lw, l, m: (F.nll_loss(lw.reshape(-1, P), l.reshape(-1), reduction='none').reshape(l.shape) * m).sum() / m.sum().clamp(min=1.0)
        seg = ce(logw_x, lab, mask) + ce(logw_y, lab_y, mask_y)
        phi = (a2 - a1)[..., 1] - (a2 - a1)[..., 0]                        # predicted relative angle per joint
        ang = (phi - best_t).abs().mean()
        return seg, ang

    def pseudo_joint_losses(self, input_list, pred_f_RandD, c1, d1, c2, d2, a1, a2, ref):
        """Joint losses from the joint labels (--s2_pseudo_joint or --s2_sup_joint): L_pj (axis and pivot) and
        L_pa (articulation consistency with the joint angles)."""
        zero = ref.new_zeros(())
        pj = input_list.get('pj')
        if pj is None:
            return zero, zero
        R_, t_ = pred_f_RandD['rot'].detach(), pred_f_RandD['t'].detach()
        pjc = torch.matmul(pj[..., :3] - t_, R_.transpose(1, 2))                      # B,1,3
        pja = F.normalize(torch.matmul(pj[..., 3:], R_.transpose(1, 2)), dim=-1)      # B,1,3
        pj_loss = zero
        if getattr(self.opt, 's2_pj_w', 0) > 0:
            for c, d in ((c1, d1), (c2, d2)):
                dn = F.normalize(d, dim=-1)
                v = pjc - c
                if getattr(self.opt, 's2_pj_axang', 0):   # axis angle (rad)
                    ax_t = torch.atan2(torch.cross(dn, pja.expand_as(dn), dim=-1).norm(dim=-1) + 1e-8, (dn * pja).sum(-1).abs())
                else:
                    ax_t = 1 - (dn * pja).sum(-1).abs()
                pj_loss = pj_loss + getattr(self.opt, 's2_pj_axw', 1.0) * ax_t.mean() \
                    + (v - (v * dn).sum(-1, keepdim=True) * dn).norm(dim=-1).mean()
        pa_loss = zero
        if getattr(self.opt, 's2_pa_w', 0) > 0 and input_list.get('pa') is not None:
            pa, comp = input_list['pa'], input_list['pcomp']
            if pa.dim() == 1:                                                            # one joint
                pa, comp = pa[:, None], comp[:, None]
            Jn = pa.shape[1]
            phi = ((a2 - a1)[..., 1] - (a2 - a1)[..., 0])[:, :Jn]                       # B,J
            sgn = torch.sign((F.normalize(d2, dim=-1)[:, :Jn] * pja[:, :Jn]).sum(-1)).detach()
            eye = torch.eye(pa.shape[0], dtype=torch.bool, device=pa.device); n_ = 0
            for j in range(Jn):
                q = sgn[:, j] * phi[:, j] + pa[:, j]
                same = (comp[:, None, j] == comp[None, :, j]) & ~eye
                if same.any():
                    dq = (q[:, None] - q[None, :])[same]
                    pa_loss = pa_loss + F.smooth_l1_loss(dq, torch.zeros_like(dq), beta=0.05); n_ += 1
            pa_loss = pa_loss / max(n_, 1)
        return pj_loss, pa_loss

    def pseudo_seg(self, ps, w):
        """Seeding phase: labelled points (ps >= 0) use their one-hot label, ignored points (ps == -1) keep the network output."""
        g = label_one_hot(ps.clamp(min=0).long(), self.num_parts).to(w.dtype)
        w = torch.where((ps >= 0).unsqueeze(-1), g, w)
        return torch.log(w + 1e-8), w

    def transfer_seg_template(self, xyz_t, xyz_mapped, w_posed):
        """Seeding phase: template points take the part weights of the nearest posed point mapped into template space."""
        idx = torch.cdist(xyz_t.detach(), xyz_mapped.detach()).argmin(-1)  # B,M
        g = torch.gather(w_posed.detach(), 1, idx.unsqueeze(-1).expand(-1, -1, w_posed.shape[-1]))
        return torch.log(g + 1e-8), g

    def forward_test_n(self, pc_full, color = None,seg_label=None, pose_label=None, joint_label=None, use_color=None, mode='cross'):

        if use_color:
            pc_full1= torch.cat((pc_full,color.permute(0,2,1)),dim=1)
        else:
            pc_full1 = pc_full
        # pc_full1 = torch.cat([pc_full1,self.pc_cano.unsqueeze(0).permute(0,2,1)],dim=0)
        B = pc_full1.shape[0]
        if mode == 'cross_full':
            inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full1, mode=mode)
        else:
            inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full1, mode='cross') # inv_z:(B,D_latent-768) eq_z:(B, 128, 3,1)  inv_z: (B,1,3)
            eq_z_all, x_center = None, None
        
        decoded_pc_inv, patches = self.netDecoder(inv_z) #(B, N,3)  
        
        rot_mat = self.netRotation(eq_z) # (B, 3, 3)
        Rt = getattr(self, 's1_rot_cur', None)         # --s1_rot (scripts/s1_reg.py), set per batch by val(): replaces R, t
        if Rt is not None:
            rot_mat = Rt[0].to(rot_mat); t_vec = Rt[1].to(t_vec).reshape(t_vec.shape)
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
            'patches':patches
            }
        
        pc_joint_gt = torch.zeros_like(joint_label)
        # import pdb; pdb.set_trace()
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - ret['t'].detach()[:B], ret['rot'][:B].detach().transpose(1, 2)) 
        J_1 = torch.matmul((joint_label[...,3:]), ret['rot'][:B].detach().transpose(1, 2)) #+ pc_joint_gt[...,:3]
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)
        pc_label_gt = label_one_hot(seg_label, self.num_parts)
        
        
        # ######## LBS

        ######## LBS
        xyz_embedded = ret['inv_f_p']
        xyz_frame = ret['recon_pc'].permute(0, 2, 1) # points after global rigid transform
        inv_f = ret['inv_f'] / (torch.norm(ret['inv_f'], dim=-1, keepdim=True) + EPS)    
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)
        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)
        # inv_z_cano = self.netEncoder(self.pc_cano.unsqueeze(0).repeat(2, 1, 1).permute(0,2,1), mode='cross')[0]
        # delta_shape = self.delta_shape(ret['inv_f']-rest_pose_code.repeat(B,1)).reshape(B, self.output_pts, 3)
        delta_shape = self.template_delta(ret['patches'], inv_f)  # Y_X residual
        xyz_frame_cano_dfm = self.y_base.unsqueeze(0).repeat(B,1,1) + delta_shape

        inv_f_2, xyz_embedded_2, _, _ = self.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
        inv_f_2_dfm = (inv_f_2 / (torch.norm(inv_f_2, dim=-1, keepdim=True) + EPS))
        logits_feat_2 = self.segnet(inv_f_2_dfm, xyz_embedded_2, xyz_frame_cano_dfm)
        f_keypoints_2 = self.full_keypoint_net(inv_f_2_dfm, xyz_embedded_2)

        bones_rst=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst[:B,:,:3] = f_keypoints_2

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1) ########
        bones_rst1[:B,:,:3] = f_keypoints ############

        # T, T0, Tr, Tr0, Ti, Ti0, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(torch.cat([inv_f,inv_f_2_dfm],dim=0),return_joints = True) #,pc_joint_gt=pc_joint_gt)
        T, T0, Tr, Tr0, Tc, Tc0, pn_seg_1, pn_seg_2, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(xyz_frame,xyz_frame_cano_dfm,return_joints = True)

        bone_rts_fw = T0 #torch.cat([T0,T],dim=0)
        bone_rts_fw_b = Tr0 #torch.cat([Tr0,Tr],dim=0) #rts_invert(bone_rts_fw) inverse for fokward
        bone_rts_bw = T #torch.cat([T,T0],dim=0)
        bone_rts_bw_f = Tr #torch.cat([Tr,Tr0],dim=0) #rts_invert(bone_rts_bw) inverse for backward

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False,return_R=True,delta_x=None) # in observed space
        
        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None) # in observed space
        
        
        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        skin_backward, skin_backward_weight = self.seg_weights(skin_backward, logits_feat, pn_seg_1)
        logits = skin_backward
        probs  = torch.softmax(logits, dim=-1) #+ 0.5*torch.softmax(logits_feat, dim=-1)
        # skin_backward_weight[0,...] = pc_label_gt[0,...] 

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux) #######
        skin_backward1, skin_backward_weight1 = self.seg_weights(skin_backward1, logits_feat_2, pn_seg_2)

        
        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw=bone_rts_bw,delta_bone=None, delta_x=None) # point at canonical space
        
        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fw,delta_bone=None, delta_x=None) # point at canonical space

        # #######
        # xyz_in = xyz_frame.view(-1,1024,3)
        # xyz_in = xyz_in - j_coor_1
        # rts = bone_rts_bw.view(-1,self.num_parts,3,4)
        # Rmat = rts[:,:,:3,:3] # bs, B, 3,3
        # Tmat = rts[:,:,:3,3]
        # # rts = bone_rts_bw.view(-1,self.num_parts,12)
        # # Rmat = rts[:,:,:9].view(-1,self.num_parts,3,3)
        # # Tmat = rts[:,:,9:12].view(-1,self.num_parts,3)
        
        # Rmat_w = (skin_backward_weight[...,None,None] * Rmat[:,None]).sum(2) # bs,N,B,3
        # Tmat_w = (skin_backward_weight[...,None] * Tmat[:,None]).sum(2) # bs,N,B,3
        # pts_out = Rmat_w.matmul(xyz_in[...,None]) + Tmat_w[...,None] 
        # xyz_frame_cano = pts_out[...,0]
        
        # #######

        inv_z_can, xyz_embedded_,eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
        # decoded_pc_inv_can, _ = self.netDecoder(inv_z_can) #(B, N,3)  

        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        inv_z_can_ = inv_z_can / (torch.norm(inv_z_can, dim=-1, keepdim=True) + EPS)


        logits_feat_cano = self.segnet(inv_z_can_, xyz_embedded_, xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(inv_z_can_, xyz_embedded_)
        skin_forward, skin_forward_weight = self.seg_weights(skin_forward, None, skin_backward_weight)
        logits_cano = skin_forward
        probs_cano = torch.softmax(logits_cano, dim=-1) #skin_forward #t
        # skin_forward_weight[0,...] = pc_label_gt[0,...] 
        
        # probs_ori_cano = skin_backward_weight[B-1:,...]
        # probs_ori_cano = torch.softmax(skinning(self.bones, self.y_base.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)
        probs_ori_cano = torch.softmax(skinning(bones_rst.mean(0), self.pc_cano.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)
    
        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f, 
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)
        
        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward1, skin_forward_weight1 = self.seg_weights(skin_forward1, None, skin_backward_weight1)
        xyz_frame_cyc1_,_ = lbs_new(bones_rst1, bone_rts_fw_b, 
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)


        seg_out = skin_backward_weight[:B, ...]
        # import pdb; pdb.set_trace()
        ret.update(
            {
                "xyz_frame_ori":pc_full.permute(0,2,1),
                "xyz_frame":xyz_frame[:B,...],
                "xyz_frame_cyc":xyz_frame_cyc[:B,...],
                "xyz_frame_cano": xyz_frame_cano[:B,...],
                "xyz_frame_cano_d": xyz_frame_cano_dfm[:B,...],
                "pc_seg": seg_out,
                "pc_seg_2": skin_backward_weight1[:B,...], #probs[B:B+1,...],
                # "pc_seg_feat":torch.softmax(logits_feat, dim=-1)[:B-1,...],
                # 'pc_logits_feat':logits_feat[:B-1,...],
                # "pc_seg_skin":torch.softmax(skin_backward, dim=-1)[:B-1,...],
                "pc_seg_cano": skin_forward_weight[:B,...],
                # "pc_seg_cano_d": torch.softmax(logits_feat_2, dim=-1)[:B-1,...],
                # "pc_seg_cano_feat":torch.softmax(logits_feat_cano, dim=-1)[:B-1,...],
                # "pc_seg_cano_skin":torch.softmax(skin_forward, dim=-1)[:B-1,...],
                'keypoints': f_keypoints[:B,...], #bones_dfm[:,:,:3][0,...],
                'keypoints_2': f_keypoints_2[:B,...], #bones_dfm[:,:,:3][0,...],
                'keypoints_cano': bones_dfm[...,:3][:B,...],
                'keypoints_cano_2': bones_dfm1[...,:3][:B,...],
                # 'keypoints_cano_d': f_keypoints_2[0,...],
                # 'keypoints_cano_':self.bones[...,:3],
                'pc_cano':self.y_base,
                'pc_seg_ori':probs_ori_cano,
                'part_pv_point': j_coor_1[:B], # (B, K, 3)
                'part_direction': j_drct_1[:B],# (B, K, 3)
                'part_theta': j_angl_1[:B],
                'part_pv_point_c': j_coor_2[:B], # (B, K, 3)
                'part_direction_c': j_drct_2[:B],# (B, K, 3)
                'part_theta_c': j_angl_2[:B],
                'pc_joint_gt': pc_joint_gt,
                'R_g':ret['rot'],
                't_g':ret['t'],
                'Tc': Tc,
                'Tc0':Tc0

            }
        )
        
        return ret
    

    def forward_test(self, pc_full, color = None,seg_label=None, pose_label=None, joint_label=None, use_color=None, mode='cross'):
       
        # import pdb; pdb.set_trace()
       

        if use_color:
            pc_full1= torch.cat((pc_full,color.permute(0,2,1)),dim=1)
        else:
            pc_full1 = pc_full
        # pc_full1 = torch.cat([pc_full1,self.pc_cano.unsqueeze(0).permute(0,2,1)],dim=0)
        B = pc_full1.shape[0]
        if mode == 'cross_full':
            inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full1, mode=mode)
        else:
            inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full1, mode='cross') # inv_z:(B,D_latent-768) eq_z:(B, 128, 3,1)  inv_z: (B,1,3)
            eq_z_all, x_center = None, None
        
        decoded_pc_inv, patches = self.netDecoder(inv_z) #(B, N,3)  
        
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
            'patches':patches
            }
        
        pc_joint_gt = torch.zeros_like(joint_label)
        # import pdb; pdb.set_trace()
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - ret['t'].detach()[:B], ret['rot'][:B].detach().transpose(1, 2)) 
        J_1 = torch.matmul((joint_label[...,3:]), ret['rot'][:B].detach().transpose(1, 2)) #+ pc_joint_gt[...,:3]
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)
        pc_label_gt = label_one_hot(seg_label, self.num_parts)
        
        
        # ######## LBS

         ######## LBS
        xyz_embedded = ret['inv_f_p']
        xyz_frame = ret['recon_pc'].permute(0, 2, 1) # points after global rigid transform
        inv_f = ret['inv_f'] / (torch.norm(ret['inv_f'], dim=-1, keepdim=True) + EPS)    
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)
        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)
        # inv_z_cano = self.netEncoder(self.pc_cano.unsqueeze(0).repeat(2, 1, 1).permute(0,2,1), mode='cross')[0]
        # delta_shape = self.delta_shape(ret['inv_f']-rest_pose_code.repeat(B,1)).reshape(B, self.output_pts, 3)
        delta_shape = self.delta_shape1(ret['patches']) * float(self.opt.s2_delta_shape)  # Y_X residual
        xyz_frame_cano_dfm = self.y_base.unsqueeze(0).repeat(B,1,1) + delta_shape

        inv_f_2, xyz_embedded_2, _, _ = self.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
        inv_f_2_dfm = (inv_f_2 / (torch.norm(inv_f_2, dim=-1, keepdim=True) + EPS))
        logits_feat_2 = self.segnet(inv_f_2_dfm, xyz_embedded_2, xyz_frame_cano_dfm)
        f_keypoints_2 = self.full_keypoint_net(inv_f_2_dfm, xyz_embedded_2)

        bones_rst=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst[:B,:,:3] = f_keypoints_2

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1) ########
        bones_rst1[:B,:,:3] = f_keypoints ############

        T, T0, Tr, Tr0, Ti, Ti0, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(torch.cat([inv_f,inv_f_2_dfm],dim=0),return_joints = True,pc_joint_gt=pc_joint_gt)
        
        bone_rts_fw = T0 #torch.cat([T0,T],dim=0)
        bone_rts_fw_b = Tr0 #torch.cat([Tr0,Tr],dim=0) #rts_invert(bone_rts_fw) inverse for fokward
        bone_rts_bw = T #torch.cat([T,T0],dim=0)
        bone_rts_bw_f = Tr #torch.cat([Tr,Tr0],dim=0) #rts_invert(bone_rts_bw) inverse for backward

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False,return_R=True,delta_x=None) # in observed space
        
        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None) # in observed space
        
        
        #  #######
        # xyz_in = bones_rst1[...,:3].view(-1,self.num_parts,3)
        # xyz_in = xyz_in - j_coor_1
        # rts = bone_rts_bw.view(-1,self.num_parts,3,4)
        # Rmat = rts[:,:,:3,:3] # bs, B, 3,3
        # Tmat = rts[:,:,:3,3]
        # pts_out = Rmat.matmul(xyz_in[...,None]) + Tmat[...,None] 
        # bones_dfm1_ = pts_out[...,0]
        # import pdb; pdb.set_trace()
        #######
        # bones_dfm_n= self.bones.unsqueeze(0).repeat(2*B,1,1)
        # bones_dfm_n[...,:3] = f_keypoints_all
        #########
        # xyz_frame_all = torch.cat([xyz_frame,xyz_frame_cano_dfm],dim=0)
        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        logits = 1.0 * skin_backward + logits_feat * 0.0
        probs  = torch.softmax(logits, dim=-1) #+ 0.5*torch.softmax(logits_feat, dim=-1)
        skin_backward_weight = torch.softmax(logits*100, dim=-1)  #hard_one_hot - logits.detach() + logits #
        skin_backward_weight[0,...] = pc_label_gt[0,...] 

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux) #######
        skin_backward_weight1 = torch.softmax(skin_backward1*100, dim=-1)

        
        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw=bone_rts_bw,delta_bone=None, delta_x=None) # point at canonical space
        
        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fw,delta_bone=None, delta_x=None) # point at canonical space

        # #######
        # xyz_in = xyz_frame.view(-1,1024,3)
        # xyz_in = xyz_in - j_coor_1
        # rts = bone_rts_bw.view(-1,self.num_parts,3,4)
        # Rmat = rts[:,:,:3,:3] # bs, B, 3,3
        # Tmat = rts[:,:,:3,3]
        # # rts = bone_rts_bw.view(-1,self.num_parts,12)
        # # Rmat = rts[:,:,:9].view(-1,self.num_parts,3,3)
        # # Tmat = rts[:,:,9:12].view(-1,self.num_parts,3)
        
        # Rmat_w = (skin_backward_weight[...,None,None] * Rmat[:,None]).sum(2) # bs,N,B,3
        # Tmat_w = (skin_backward_weight[...,None] * Tmat[:,None]).sum(2) # bs,N,B,3
        # pts_out = Rmat_w.matmul(xyz_in[...,None]) + Tmat_w[...,None] 
        # xyz_frame_cano = pts_out[...,0]
        
        # #######

        inv_z_can, xyz_embedded_,eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
        # decoded_pc_inv_can, _ = self.netDecoder(inv_z_can) #(B, N,3)  

        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        inv_z_can_ = inv_z_can / (torch.norm(inv_z_can, dim=-1, keepdim=True) + EPS)


        logits_feat_cano = self.segnet(inv_z_can_, xyz_embedded_, xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(inv_z_can_, xyz_embedded_)
        logits_cano = skin_forward * 1.0 + logits_feat_cano * 0.0
        probs_cano = torch.softmax(logits_cano, dim=-1) #skin_forward #t
        skin_forward_weight= torch.softmax(logits_cano*100, dim=-1) #hard_one_hot_ - logits_cano.detach() + logits_cano  # 
        skin_forward_weight[0,...] = pc_label_gt[0,...] 
        
        # probs_ori_cano = skin_backward_weight[B-1:,...]
        # probs_ori_cano = torch.softmax(skinning(self.bones, self.y_base.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)
        probs_ori_cano = torch.softmax(skinning(bones_rst.mean(0), self.pc_cano.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)
    
        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f, 
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)
        
        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward_weight1 =  torch.softmax(skin_forward1 * 100, dim=-1)
        xyz_frame_cyc1_,_ = lbs_new(bones_rst1, bone_rts_fw_b, 
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)

        # ##########
        # xyz_in2 = xyz_frame_cano.view(-1,1024,3)
        # xyz_in2 = xyz_in2 - j_coor_1
        # rts2 = bone_rts_bw_f.view(-1,self.num_parts,3,4)
        # Rmat2 = rts2[:,:,:3,:3] # bs, B, 3,3
        # Tmat2 = rts2[:,:,:3,3]
        # # rts2 = bone_rts_bw_f.view(-1,self.num_parts,12)
        # # Rmat2 = rts2[:,:,:9].view(-1,self.num_parts,3,3)
        # # Tmat2 = rts2[:,:,9:12].view(-1,self.num_parts,3)
        # Rmat_w2 = (skin_forward_weight[...,None,None] * Rmat2[:,None]).sum(2) # bs,N,B,3
        # Tmat_w2 = (skin_forward_weight[...,None] * Tmat2[:,None]).sum(2) # bs,N,B,3
        # pts_out2 = Rmat_w2.matmul(xyz_in2[...,None]) + Tmat_w2[...,None] 
        # xyz_frame_cyc = pts_out2[...,0]
        # ##########
        # import pdb; pdb.set_trace()
        # ret.update(
        #     {
        #         "xyz_frame_ori":pc_full.permute(0,2,1),
        #         "xyz_frame":xyz_frame[:B-1,...],
        #         "xyz_frame_cyc":xyz_frame_cyc[:B-1,...],
        #         "xyz_frame_cano": xyz_frame_cano[:B-1,...],
        #         "xyz_frame_cano_d": xyz_frame_cano_dfm[:B-1,...],
        #         "pc_seg": skin_backward_weight[:B-1,...],
        #         "pc_seg_d": skin_backward_weight[B:B+1,...], #probs[B:B+1,...],
        #         # "pc_seg_feat":torch.softmax(logits_feat, dim=-1)[:B-1,...],
        #         # 'pc_logits_feat':logits_feat[:B-1,...],
        #         # "pc_seg_skin":torch.softmax(skin_backward, dim=-1)[:B-1,...],
        #         "pc_seg_cano": probs_cano[:B-1,...],
        #         # "pc_seg_cano_d": torch.softmax(logits_feat_2, dim=-1)[:B-1,...],
        #         # "pc_seg_cano_feat":torch.softmax(logits_feat_cano, dim=-1)[:B-1,...],
        #         # "pc_seg_cano_skin":torch.softmax(skin_forward, dim=-1)[:B-1,...],
        #         'keypoints': f_keypoints[0,...], #bones_dfm[:,:,:3][0,...],
        #         'keypoints_cano': bones_rst[...,:3][0,...],
        #         'keypoints_cano_d': f_keypoints_2[0,...],
        #         'keypoints_cano_':self.bones[...,:3],
        #         'pc_cano':self.y_base,
        #         'pc_seg_ori':probs_ori_cano,
        #         'part_pv_point': j_coor_1[0], # (B, K, 3)
        #         'part_direction': j_drct_1[0],# (B, K, 3)
        #         'part_theta': j_angl_1[0],
        #         'part_pv_point_c': j_coor_2[0], # (B, K, 3)
        #         'part_direction_c': j_drct_2[0],# (B, K, 3)
        #         'part_theta_c': j_angl_2[0],
        #         'pc_joint_gt': pc_joint_gt,
        #     }
        # )
        ret.update(
            {
                "xyz_frame_ori":pc_full.permute(0,2,1),
                "xyz_frame":xyz_frame[:1,...],
                "xyz_frame_cyc":xyz_frame_cyc[:1,...],
                "xyz_frame_cano": xyz_frame_cano[:1,...],
                "xyz_frame_cano_d": xyz_frame_cano_dfm[:1,...],
                "pc_seg": torch.softmax(logits*100, dim=-1)[:1,...],
                "pc_seg_d": torch.softmax(skin_backward1*100, dim=-1)[:1,...], #probs[B:B+1,...],
                # "pc_seg_feat":torch.softmax(logits_feat, dim=-1)[:B-1,...],
                # 'pc_logits_feat':logits_feat[:B-1,...],
                # "pc_seg_skin":torch.softmax(skin_backward, dim=-1)[:B-1,...],
                # "pc_seg_cano": probs_cano[:B-1,...],
                # "pc_seg_cano_d": torch.softmax(logits_feat_2, dim=-1)[:B-1,...],
                # "pc_seg_cano_feat":torch.softmax(logits_feat_cano, dim=-1)[:B-1,...],
                # "pc_seg_cano_skin":torch.softmax(skin_forward, dim=-1)[:B-1,...],
                'keypoints': f_keypoints[0,...], #bones_dfm[:,:,:3][0,...],
                'keypoints_cano': bones_dfm1[...,:3][0,...],
                'keypoints_cano_d': f_keypoints_2[0,...],
                'keypoints_cano_':self.bones[...,:3],
                'pc_cano':self.y_base,
                'pc_seg_ori':probs_ori_cano,
                'part_pv_point': j_coor_1[0], # (B, K, 3)
                'part_direction': j_drct_1[0],# (B, K, 3)
                'part_theta': j_angl_1[0],
                'part_pv_point_c': j_coor_2[0], # (B, K, 3)
                'part_direction_c': j_drct_2[0],# (B, K, 3)
                'part_theta_c': j_angl_2[0],
                'pc_joint_gt': pc_joint_gt,
            }
        )
        return ret


    def forward_full_base(self, pc_full, mode='cross', pose_label=None):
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
        # pc_full = torch.cat([input_list['pc_full'],self.pc_cano.unsqueeze(0).permute(0,2,1)],dim=0)
        pc_full  = input_list['pc_full']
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
            'patches':patches
        }

        return pred_rd_full

    def forward(self, input_list, pred_f_RandD = None,full_model=None,mode="full"):
       
        # xyz_frame = input_list['pc_full'].permute(0, 2, 1).detach()
        joint_label = input_list['joint_label']
        pc_joint_gt = torch.zeros_like(joint_label)
        # import pdb; pdb.set_trace()
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - pred_f_RandD['t'].detach(), pred_f_RandD['rot'].detach().transpose(1, 2)) 
        J_1 = torch.matmul((joint_label[...,3:]), pred_f_RandD['rot'].detach().transpose(1, 2)) #+ pc_joint_gt[...,:3]
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)

        
        # ######## LBS
        xyz_embedded = pred_f_RandD['inv_f_p'].detach().clone()
        pred_f_RandD['inv_f'] =pred_f_RandD['inv_f'].detach().clone()
        B=xyz_embedded.shape[0]
        xyz_frame = pred_f_RandD['recon_pc'].permute(0, 2, 1).detach().clone()# points after global rigid transform
        
        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)
        
        # normalize scales
        inv_f = pred_f_RandD['inv_f'] / (torch.norm(pred_f_RandD['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)

        # delta_shape = self.delta_shape(pred_f_RandD['inv_f']-rest_pose_code.repeat(B,1)).reshape(B, self.output_pts, 3)
        delta_shape = self.template_delta(pred_f_RandD['patches'], inv_f)  # Y_X residual
        
        xyz_frame_cano_dfm = self.y_base.unsqueeze(0).repeat(B,1,1) + delta_shape
        with torch.no_grad():
            if full_model is not None:
                inv_f_2, xyz_embedded_2, _, _ = full_model.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
            else:
                inv_f_2, xyz_embedded_2, _, _ = self.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
        inv_f_2_dfm = (inv_f_2 / (torch.norm(inv_f_2, dim=-1, keepdim=True) + EPS))
        logits_feat_2 = self.segnet(inv_f_2_dfm, xyz_embedded_2, xyz_frame_cano_dfm)
        f_keypoints_2 = self.full_keypoint_net(inv_f_2_dfm, xyz_embedded_2)

        bones_rst=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst[:B,:,:3]=f_keypoints_2

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1) ########
        bones_rst1[:B,:,:3]=f_keypoints ############

        # T, T0, Tr, Tr0, Ti, Ti0, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(torch.cat([inv_f,inv_f_2_dfm],dim=0),return_joints = True)
        T, T0, Tr, Tr0, Tc, Tc0, pn_seg_1, pn_seg_2, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(xyz_frame,xyz_frame_cano_dfm,return_joints = True)

        bone_rts_fw = T0 #torch.cat([T0,T],dim=0)   
        bone_rts_fw_b = Tr0 #torch.cat([Tr0,Tr],dim=0) #rts_invert(bone_rts_fw) inverse for fokward
        bone_rts_bw = T #torch.cat([T,T0],dim=0)
        bone_rts_bw_f = Tr #torch.cat([Tr,Tr0],dim=0) #rts_invert(bone_rts_bw) inverse for backward

        bone_rts_bwc = Tc #torch.cat([Tc,Tc0],dim=0)
        bone_rts_fwc = Tc0

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False, return_R=True,delta_x=None) # in observed space
        
        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None) # in observed space
        
        
        # bones_dfm_n= self.bones.unsqueeze(0).repeat(2*B,1,1)
        # bones_dfm_n[...,:3] = f_keypoints_all
        #########
        # xyz_frame_all = torch.cat([xyz_frame,xyz_frame_cano_dfm],dim=0)
        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        skin_backward, skin_backward_weight = self.seg_weights(skin_backward, logits_feat, pn_seg_1)
        ps = input_list.get('pseudo_label')   # part labels of the training scans
        ps_loss = xyz_frame.new_zeros(())
        use_ps = ps is not None and getattr(self, 'ps_on', False)
        if ps is not None:
            ps_loss = F.cross_entropy(logits_feat.reshape(-1, logits_feat.shape[-1]), ps.reshape(-1).long(), ignore_index=-1)
        if use_ps:
            skin_backward, skin_backward_weight = self.pseudo_seg(ps, skin_backward_weight)
        logits = skin_backward
        probs  = torch.softmax(logits, dim=-1) #+ 0.5*torch.softmax(logits_feat, dim=-1)
        

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux) #######
        skin_backward1, skin_backward_weight1 = self.seg_weights(skin_backward1, logits_feat_2, pn_seg_2)


        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw = bone_rts_bw, delta_bone=None, delta_x=None) # point at canonical space
        if use_ps:
            skin_backward1, skin_backward_weight1 = self.transfer_seg_template(xyz_frame_cano_dfm, xyz_frame_cano, skin_backward_weight)
        # xyz_frame_cano = self.transform_lbs_points(xyz_frame, bone_rts_bw, j_coor_1, skin_backward_weight)
        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm,rts_bw = bone_rts_fw, delta_bone=None, delta_x=None) # point at canonical space
        # xyz_frame_cano1 = self.transform_lbs_points(xyz_frame_cano_dfm, bone_rts_fw, j_coor_2, skin_backward_weight1)
        #######
        
        # cross cosistency
        xyz_frame_canoc, _ = lbs_new(bones_rst, bone_rts_fwc, skin_backward_weight, xyz_frame,rts_bw = bone_rts_bwc, delta_bone=None, delta_x=None) # point at canonical space
        # X_{in}^{C2} Cross consistency
        xyz_frame_canoc1, _ = lbs_new(bones_rst, bone_rts_bwc, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fwc,delta_bone=None, delta_x=None) # point at canonical space
        # base-part consistency (--s2_base_w): the base part's posed->template rotation should be the same for all
        # instances (the canonical frame is defined by the base), so the articulation is not shared with the base
        R0 = bone_rts_bwc.reshape(xyz_frame.shape[0], self.num_parts, 3, 4)[:, 0, :, :3]
        base_var_loss = ((R0 - R0.mean(0, keepdim=True)) ** 2).sum((-1, -2)).mean()
        as_seg_loss = xyz_frame.new_zeros(()); as_ang_loss = xyz_frame.new_zeros(())
        if getattr(self.opt, 's2_as_w', 0) > 0 and getattr(self, 'as_on', True):
            as_seg_loss, as_ang_loss = self.angle_search_loss(
                xyz_frame, xyz_frame_cano_dfm, bone_rts_bwc, j_coor_2, j_drct_2, j_angl_1, j_angl_2,
                torch.log(skin_backward_weight + 1e-8), torch.log(skin_backward_weight1 + 1e-8))
        pj_loss, pa_loss = self.pseudo_joint_losses(input_list, pred_f_RandD, j_coor_1, j_drct_1, j_coor_2, j_drct_2,
                                                    j_angl_1, j_angl_2, xyz_frame)
        # X_{b}^{C1}
        #######
        
        ##### reconstruct the canonical shape
        # xyz_frame_cano_all = torch.cat([xyz_frame_cano.permute(0,2,1), xyz_frame_cano1.permute(0,2,1)],dim=0)
        with torch.no_grad():
            if full_model is not None:
                inv_z_can, xyz_embedded_, eq_z_can, t_vec_can = full_model.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
                decoded_pc_inv_can, _ = full_model.netDecoder(inv_z_can) #(B, N,3)  
                rot_mat_can = full_model.netRotation(eq_z_can) # (B, 3, 3)
            else:
                inv_z_can, xyz_embedded_, eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
                decoded_pc_inv_can, _ = self.netDecoder(inv_z_can) #(B, N,3)  
                rot_mat_can = self.netRotation(eq_z_can) # (B, 3, 3)
        # import pdb; pdb.set_trace()
        recon_pc_can = (torch.matmul(decoded_pc_inv_can, rot_mat_can) + t_vec_can).permute(0, 2, 1)
        pc_at_inv_can = torch.matmul(xyz_frame_cano - t_vec_can, rot_mat_can.transpose(1, 2)).permute(0, 2, 1)
        recon_pc_inv_can = decoded_pc_inv_can.permute(0, 2, 1)

        pred_recon_can = {
            'pc': xyz_frame_cano.permute(0, 2, 1),
            'recon_pc': recon_pc_can,
            'pc_at_inv': pc_at_inv_can,
            'recon_pc_inv': recon_pc_inv_can,
            'rot': rot_mat_can,
            't_vec': t_vec_can,
            'eq_z': eq_z_can,
        }
        
        pred_f_RandD_can = {
            "pred_recon": pred_recon_can,
            'inv_f': inv_z_can,
            'inv_f_p': xyz_embedded_,
            'recon_pc': pc_at_inv_can,
            'rot':rot_mat_can,
            't':t_vec_can,
        }

        # xyz_frame_all_2 = torch.cat([xyz_frame_cano_dfm,xyz_frame],dim=0)
        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        pred_f_RandD_can['inv_f'] = pred_f_RandD_can['inv_f'] / (torch.norm(pred_f_RandD_can['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat_cano = self.segnet(pred_f_RandD_can['inv_f'], pred_f_RandD_can['inv_f_p'], xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(pred_f_RandD_can['inv_f'], pred_f_RandD_can['inv_f_p'])
        # import pdb; pdb.set_trace()
        skin_forward, skin_forward_weight = self.seg_weights(skin_forward, None, skin_backward_weight)
        logits_cano = skin_forward

        probs_cano = torch.softmax(logits_cano, dim=-1) #skin_forward #t
        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f, 
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)
        # xyz_frame_cyc = self.transform_lbs_points(xyz_frame_cano, bone_rts_bw_f, j_coor_1, skin_forward_weight)

        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward1, skin_forward_weight1 = self.seg_weights(skin_forward1, None, skin_backward_weight1)
        xyz_frame_cyc1,_ = lbs_new(bones_rst1, bone_rts_fw_b, 
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)
        # xyz_frame_cyc1 = self.transform_lbs_points(xyz_frame_cano1, bone_rts_fw_b, j_coor_2, skin_forward_weight1)
        ##########
        ##########
        # import pdb; pdb.set_trace()
        pred_rd_lbs = {
            # 'pc': pred_f_RandD["pred_recon"]['pc'].permute(0, 2, 1),
            # 'part_recons': part_recons,
            # 'pc_seg': probs[:B,...],
            # 'pc_seg_2': probs[B:,...],
            'pc_logits': skin_backward,
            'pc_logits_2': skin_backward1,
            # 'pc_logits_feat':logits_feat,
            # 'pc_seg_feat': probs_feat,
            # 'pc_seg_skin': probs_skin,
            'pc_seg_s': skin_backward_weight,
            'pc_seg_s_2': skin_backward_weight1,
            'keypoints': f_keypoints, #f_keypoints_all,  #
            'keypoints_2': f_keypoints_2,
            'pc_seg_gt':input_list['label'],
            # "prototypes":self.part_embeddings,
            "xyz_frame": xyz_frame, #xyz_frame_all, # points after global rigid transform
            "xyz_frame_2": xyz_frame_cano_dfm, 
            # "xyz_frame_": xyz_frame_,  # to be aligned with canonical shape, finetune the R and T, and the bones
            "xyz_frame_cyc": xyz_frame_cyc,
            "xyz_frame_cyc_c":xyz_frame_canoc1,
            "xyz_frame_cyc_2": xyz_frame_cyc1,
            "xyz_frame_cyc_2c": xyz_frame_canoc,
            "bones": bones_dfm, 
            "bones_2": bones_dfm1, 
            # 'bones_n': bones_dfm_n,
            'T_joints': T_joints,
            'T_joints_2': T_joints1,
            'ps_loss': ps_loss,
            'pj_loss': pj_loss,
            'pa_loss': pa_loss,
            'base_var_loss': base_var_loss,
            'as_seg_loss': as_seg_loss,
            'as_ang_loss': as_ang_loss,
            # 'recon_pc': pred_f_RandD['recon_pc'].permute(0, 2, 1),
            # "frame_rigloss":frame_rigloss,
            # "bone_rot":bone_rot,
            # 'bone_rts_rest':bone_rts_rst.view(-1,self.num_parts,12),
            'part_pv_point': j_coor_1, # (B, K, 3)
            'part_direction': j_drct_1,# (B, K, 3)
            'part_theta': j_angl_1,# (B, K, 2)
            'trans_matrix': T,
            'trans_matrix_r': Tr,
            'R_g':pred_f_RandD['rot'],
            't_g':pred_f_RandD['t'],
        }
        pred_rd_lbs_can = {
            # "pc": xyz_frame_cano_dfm,
            # 'part_recons': cano_part_recons,
            # 'pc_seg_ori':probs_ori_cano,
            # 'pc_seg': probs_cano[:B,...],
            # 'pc_seg_2': probs_cano[B:,...],
            'pc_logits': skin_forward,
            'pc_logits_2': skin_forward1,
            # 'pc_logits_feat':logits_feat_cano,
            # 'pc_seg_feat': probs_feat_cano,
            # 'pc_seg_skin': probs_skin_cano,
            'pc_seg_s': skin_forward_weight,
            'pc_seg_s_2': skin_forward_weight1,
            'keypoints': f_keypoints_cano,
            # 'keypoints_2': f_keypoints_cano[B:,...],
            'pc_seg_gt':input_list['label'],
            "xyz_frame": xyz_frame_cano,#pred_f_RandD_can['recon_pc'].permute(0, 2, 1),
            # "recon_pc": recon_pc_can,  # points before global rigid transform
            "xyz_frame_2": xyz_frame_cano1,
            'pc_joint_gt':pc_joint_gt, #['joint_label'],
            'pc_pose_gt':input_list['pose_label'],
            'bones': bones_rst,
            'bones_2': bones_rst1,
            'pc_cano': self.y_base,
            # 'recon_pc': pred_f_RandD_can['recon_pc'].permute(0, 2, 1),
            # 'inv_f':pred_f_RandD_can['inv_f'],
            'inv_f_prior': self.cano_inv_prior,
            'shape_v': delta_shape,
            'part_pv_point': j_coor_2, # (B, K, 3)
            'part_direction': j_drct_2,# (B, K, 3)
            'part_theta': j_angl_2,# (B, K, 2)
            'inv_f_2_dfm':inv_f_2,
            'inv_f_can':rest_pose_code.repeat(B,1),
            'inv_z_can_inter':inv_z_can[:B,...],
            'trans_matrix': T0,
            'trans_matrix_r': Tr0,
        }
        
        return pred_f_RandD, pred_f_RandD_can, pred_rd_lbs, pred_rd_lbs_can



    def transform_lbs_points(self, points, bone_rts_bw_f, j_coor_1, skin_forward_weight):
        ##########
        xyz_in2 = points.view(-1,1024,3)
        xyz_in2 = xyz_in2 - j_coor_1
        rts2 = bone_rts_bw_f.view(-1,self.num_parts,3,4)
        Rmat2 = rts2[:,:,:3,:3] # bs, B, 3,3
        Tmat2 = rts2[:,:,:3,3]
        # rts2 = bone_rts_bw_f.view(-1,self.num_parts,12)
        # Rmat2 = rts2[:,:,:9].view(-1,self.num_parts,3,3)
        # Tmat2 = rts2[:,:,9:12].view(-1,self.num_parts,3)
        Rmat_w2 = (skin_forward_weight[...,None,None] * Rmat2[:,None]).sum(2) # bs,N,B,3
        Tmat_w2 = (skin_forward_weight[...,None] * Tmat2[:,None]).sum(2) # bs,N,B,3
        pts_out2 = Rmat_w2.matmul(xyz_in2[...,None]) + Tmat_w2[...,None] 
        xyz_frame_cyc = pts_out2[...,0]
        ##########

        return xyz_frame_cyc

    
    def set_bones(self):
        ret = self.forward_test(self.pc_cano.unsqueeze(0).permute(0,2,1))
        labels = ret['pc_seg_ori'].squeeze(0) # (1,N,K)
        labels = labels / (labels.sum(dim=0, keepdim=True) + 1e-8)
        points = self.pc_cano # (N,3)
        means = torch.matmul(labels.T,points)
        # import pdb; pdb.set_trace()
        self.bones[:,:3].values = means
    
    def get_optim_params(self):

        params = itertools.chain([self.skin_aux, self.bones], self.full_seg_net.parameters(),self.full_keypoint_net.parameters())#,self.netEncoder.parameters(),self.netDecoder.parameters(),self.netRotation.parameters())
        params_full = itertools.chain(self.netRotation.parameters(), self.netEncoder.parameters(),self.netDecoder.parameters())
        params_aux = itertools.chain( self.body_rts3.parameters(), self.delta_shape1.parameters())#, self.y_base
        return params,params_full,params_aux
   
    def correct_bones(self, bones_rst, rest_pose_code, inverse=False):
        # bones=>bones_rst
        # bones_rst = bones_rst.clone()
        bone_rts_rst = self.body_rts3(rest_pose_code.repeat(2,1))[0] # 1,B*12
        if inverse:
            bone_rts_rst = rtk_invert(bone_rts_rst, self.num_parts)
        bones_rst = bone_transform(bones_rst, bone_rts_rst, is_vec=True)[0] 
        # import pdb; pdb.set_trace()
        return bones_rst, bone_rts_rst
    
    def correct_rest_pose(self, bone_rts_fw, bone_rts_rst):
        # delta rts
        # bone_rts_fw = bone_rts_fw.clone()
        rts_shape = bone_rts_fw.shape
        bone_rts_rst_inv = bone_rts_rst #rtk_invert(bone_rts_rst, self.num_parts)
        bone_rts_rst_inv = bone_rts_rst_inv.repeat(rts_shape[0],rts_shape[1],1)
        bone_rts_fw = rtk_compose(bone_rts_fw,bone_rts_rst_inv)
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

    def online_data_augment(self, pc, label=None,color= None, joint_label = None, pose_label=None,use_rand_trans=False):
        pc = pc.permute(0, 2, 1).to(self.opt.base_device)
        input_list = {}
        
        input_list['color'] = color
        input_list['label'] = label
        input_list['joint_label'] = joint_label
        input_list['pose_label'] = pose_label
        # False
        # if self.opt.full_downsample:
        #     pc = pc_utils.sample(pc.clone().detach(), self.opt.full_resample_npoints, self.opt.base_device)
        # # True
        # # import pdb; pdb.set_trace()
        # if use_rand_trans:
        #     pc, trot, rand_t = pc_utils.rotate(pc, self.opt.base_rot, self.opt.base_device, t=self.opt.base_se3_T,
        #                                return_trot=True)
        #     input_list['pc_full'] = pc
        #     input_list['rand_tort'] = trot
        #     input_list['rand_t'] = rand_t
        # # True
        # # add randn bias 
        # if self.opt.full_add_noise:
        #     noised_pc = pc.clone() + self.opt.full_noise_amp * torch.randn(pc.size(), device=self.opt.base_device)
        #     input_list['pc_noised'] = noised_pc
        # # False
        # # what
        # if self.opt.full_remove_knn:
        #     id_to_remove = torch.randint(0, pc.size(2), (pc.size(0), 1), device=self.opt.base_device).contiguous()
        #     pc_part = pc_utils.remove_knn(pc.clone().detach().contiguous(), id_to_remove,
        #                                   k=self.opt.full_remove_knn_points, device=self.opt.base_device)
        #     input_list['pc_part'] = pc_part
        # # False
        # # FPS
        # if self.opt.full_fps:
        #     num_fps_points = torch.randint(self.opt.full_min_num_fps_points,
        #                                    self.opt.full_max_num_fps_points, (1,)).item()
        #     pc = pc.clone().detach()
        #     _, new_pc = pc_utils.farthest_point_sample_xyz(pc.transpose(1, 2), num_fps_points)
        #     pc_fps = new_pc.transpose(1, 2).detach()
        #     input_list['pc_fps'] = pc_fps
        # # False
        # # 2500 points
        # if self.opt.full_resample:
        #     pc_sample = pc_utils.sample(pc.clone().detach(), self.opt.full_resample_npoints, self.opt.base_device)
        #     input_list['pc_sample'] = pc_sample
        # # True
        # if self.opt.full_randRT:
        #     pc_randRT = pc_utils.rotate(pc, self.opt.base_rot, self.opt.base_device,
        #                                 t=self.opt.base_se3_T, return_trot=False)
        #     input_list['pc_randRT'] = pc_randRT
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
   

    params = {'name': 'Invariant VNN_MLP Model_RD',
              }


   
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
   

    opt.model.full_add_noise = False
    opt.model.full_randRT = False
    opt.model.full_apply_can_rot = 0
    # opt.model.full_remove_knn = True

    if to_file is not None:
        with open(to_file, 'w') as outfile:
            json.dump(params, outfile, indent=4)
    # model = I_RED_rd_lbs_exe(opt.model,resume_path=opt.resume_pathf,device=device).to(device)
    model = I_RED_rd_lbs_exe2(opt.model, save_path=get_shape_prior_path(opt, required=True),device=device).to(device)
    
    return model

def build_model_from(opt, outfile_path=None):
    return build_model(opt, to_file=outfile_path)



