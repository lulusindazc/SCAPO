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
        self.block = block
        self.layer = layer

    def forward(self, x):
        x = self.block(x)
        x = self.layer(x)
        return x

def normalize_logits(logits):
    mean = logits.mean(dim=-1, keepdim=True)
    std = logits.std(dim=-1, keepdim=True) + 1e-6
    return (logits - mean) / std

def get_canonical_prototypes(ply_path, num_parts):
    pcd = o3d.io.read_point_cloud(ply_path)
    pc_canon = np.asarray(pcd.points)
    if pc_canon.shape[0] < num_parts:
        raise ValueError(f"Canonical shape has only {pc_canon.shape[0]} points, "
                         f"but you requested {num_parts} prototypes.")

    kmeans = KMeans(n_clusters=num_parts, random_state=0, n_init=10).fit(pc_canon)
    canon_points = kmeans.cluster_centers_

    pc_canon = torch.from_numpy(pc_canon).float()
    canon_points = torch.from_numpy(canon_points).float()

    return canon_points, pc_canon


def label_one_hot(seg, num_parts):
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
        canon_prototypes, pc_cano =  get_canonical_prototypes(save_path, self.num_parts)
        self.cano_inv_prior = torch.load(save_path.replace(".ply",'_feature_embeddings.pt'))
        self.pc_cano = pc_cano.to(device)

        orient =  torch.Tensor([[1,0,0,0]])
        orient = orient.repeat(self.num_parts,1)
        scale = torch.zeros(self.num_parts,3)
        bones = torch.cat([canon_prototypes, orient, scale],-1)
        self.bones = nn.Parameter(bones)
        self.joint_type = opt.joint_type

        self.body_rts3 = ResnetPointnet1(nmask=self.num_parts, njoint=self.num_parts-1, joint_type=self.joint_type)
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
        if getattr(opt, 's2_segnet_xyz', 0) or enc:
            import copy as _copy
            _o = _copy.copy(opt)
            _o.cross_seg_dim_input = opt.cross_seg_dim_input + (3 if getattr(opt, 's2_segnet_xyz', 0) else 0) + (768 if enc else 0)
            self.full_seg_net = Seg_net(_o)
        else:
            self.full_seg_net = Seg_net(opt)
        if enc:
            self.seg_enc = DGCNNEnc(16)
        self.full_keypoint_net = KeypointExactionV2(opt)

        self.output_pts = 1024
        self.y_base = nn.Parameter(self.pc_cano)

        self.delta_shape1 = DeltaSkinningWeights(in_channels=192,
                                out_channels=3)

    def segnet(self, inv_f, emb, xyz):
        mode = int(getattr(self.opt, 's2_segnet_xyz', 0) or 0)
        enc = getattr(self.opt, 's2_segnet_enc', '') or ''
        if mode:
            if mode == 2:
                xyz = xyz - xyz.median(dim=1, keepdim=True)[0]
            aug = float(getattr(self.opt, 's2_segnet_xyz_aug', 0) or 0)
            if aug > 0 and self.training:
                xyz = xyz + aug * torch.randn(xyz.shape[0], 1, 3, device=xyz.device, dtype=xyz.dtype)
            raug = float(getattr(self.opt, 's2_segnet_xyz_raug', 0) or 0)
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
        if not int(getattr(self.opt, 's2_segnet_feat', 1)):
            inv_f, emb = torch.zeros_like(inv_f), torch.zeros_like(emb)
        if enc:
            emb = torch.cat([emb, self.seg_enc(xyz)], dim=-1)
        return self.full_seg_net(inv_f, emb)

    def seg_weights(self, skin, feat=None, probs=None):
        src = getattr(self.opt, 's2_seg_source', 'skin')
        if src == 'segnet' and feat is not None:
            w = torch.softmax(feat, dim=-1)
        elif src == 'segnet' and probs is not None:
            w = probs
        else:
            return skin, torch.softmax(skin * 100, dim=-1)
        return torch.log(w + 1e-8), w

    def template_delta(self, patches, inv_f):
        return self.delta_shape1(patches) * float(self.opt.s2_delta_shape)

    def angle_search_loss(self, X, Y, T_xy, c2, d2, a1, a2, logw_x, logw_y):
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
                D = torch.stack(D, 1)
                ti = torch.minimum(D, d0[:, None]).mean(-1).argmin(1)
                ar = torch.arange(Bn, device=X.device)
                best_t.append(grid[ti]); res.append(D[ar, ti]); maps.append(torch.stack(Xr, 1)[ar, ti])
            allD = torch.stack(res, -1)
            ds, idx = allD.sort(-1)
            lab = idx[..., 0]; mask = ((ds[..., 1] - ds[..., 0]) > margin).float()
            Xm = torch.gather(torch.stack(maps, 2), 2, lab[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
            Xm = Xm + (1 - mask)[..., None] * 1e3
            kn = knn_points(Yd, Xm, K=1)
            lab_y = torch.gather(lab, 1, kn.idx[..., 0]); mask_y = (kn.dists[..., 0].clamp(min=0).sqrt() < 0.05).float()
            best_t = torch.stack(best_t, 1)
        ce = lambda lw, l, m: (F.nll_loss(lw.reshape(-1, P), l.reshape(-1), reduction='none').reshape(l.shape) * m).sum() / m.sum().clamp(min=1.0)
        seg = ce(logw_x, lab, mask) + ce(logw_y, lab_y, mask_y)
        phi = (a2 - a1)[..., 1] - (a2 - a1)[..., 0]
        ang = (phi - best_t).abs().mean()
        return seg, ang

    def pseudo_joint_losses(self, input_list, pred_f_RandD, c1, d1, c2, d2, a1, a2, ref):
        zero = ref.new_zeros(())
        pj = input_list.get('pj')
        if pj is None:
            return zero, zero
        R_, t_ = pred_f_RandD['rot'].detach(), pred_f_RandD['t'].detach()
        pjc = torch.matmul(pj[..., :3] - t_, R_.transpose(1, 2))
        pja = F.normalize(torch.matmul(pj[..., 3:], R_.transpose(1, 2)), dim=-1)
        pj_loss = zero
        if getattr(self.opt, 's2_pj_w', 0) > 0:
            for c, d in ((c1, d1), (c2, d2)):
                dn = F.normalize(d, dim=-1)
                v = pjc - c
                if getattr(self.opt, 's2_pj_axang', 0):
                    ax_t = torch.atan2(torch.cross(dn, pja.expand_as(dn), dim=-1).norm(dim=-1) + 1e-8, (dn * pja).sum(-1).abs())
                else:
                    ax_t = 1 - (dn * pja).sum(-1).abs()
                pj_loss = pj_loss + getattr(self.opt, 's2_pj_axw', 1.0) * ax_t.mean() \
                    + (v - (v * dn).sum(-1, keepdim=True) * dn).norm(dim=-1).mean()
        pa_loss = zero
        if getattr(self.opt, 's2_pa_w', 0) > 0 and input_list.get('pa') is not None:
            pa, comp = input_list['pa'], input_list['pcomp']
            if pa.dim() == 1:
                pa, comp = pa[:, None], comp[:, None]
            Jn = pa.shape[1]
            phi = ((a2 - a1)[..., 1] - (a2 - a1)[..., 0])[:, :Jn]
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
        g = label_one_hot(ps.clamp(min=0).long(), self.num_parts).to(w.dtype)
        w = torch.where((ps >= 0).unsqueeze(-1), g, w)
        return torch.log(w + 1e-8), w

    def transfer_seg_template(self, xyz_t, xyz_mapped, w_posed):
        idx = torch.cdist(xyz_t.detach(), xyz_mapped.detach()).argmin(-1)
        g = torch.gather(w_posed.detach(), 1, idx.unsqueeze(-1).expand(-1, -1, w_posed.shape[-1]))
        return torch.log(g + 1e-8), g

    def forward_test_n(self, pc_full, color = None,seg_label=None, pose_label=None, joint_label=None, use_color=None, mode='cross'):

        if use_color:
            pc_full1= torch.cat((pc_full,color.permute(0,2,1)),dim=1)
        else:
            pc_full1 = pc_full
        B = pc_full1.shape[0]
        if mode == 'cross_full':
            inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full1, mode=mode)
        else:
            inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full1, mode='cross')
            eq_z_all, x_center = None, None

        decoded_pc_inv, patches = self.netDecoder(inv_z)

        rot_mat = self.netRotation(eq_z)
        Rt = getattr(self, 's1_rot_cur', None)
        if Rt is not None:
            rot_mat = Rt[0].to(rot_mat); t_vec = Rt[1].to(t_vec).reshape(t_vec.shape)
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
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - ret['t'].detach()[:B], ret['rot'][:B].detach().transpose(1, 2))
        J_1 = torch.matmul((joint_label[...,3:]), ret['rot'][:B].detach().transpose(1, 2))
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)
        pc_label_gt = label_one_hot(seg_label, self.num_parts)

        xyz_embedded = ret['inv_f_p']
        xyz_frame = ret['recon_pc'].permute(0, 2, 1)
        inv_f = ret['inv_f'] / (torch.norm(ret['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)
        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)
        delta_shape = self.template_delta(ret['patches'], inv_f)
        xyz_frame_cano_dfm = self.y_base.unsqueeze(0).repeat(B,1,1) + delta_shape

        inv_f_2, xyz_embedded_2, _, _ = self.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
        inv_f_2_dfm = (inv_f_2 / (torch.norm(inv_f_2, dim=-1, keepdim=True) + EPS))
        logits_feat_2 = self.segnet(inv_f_2_dfm, xyz_embedded_2, xyz_frame_cano_dfm)
        f_keypoints_2 = self.full_keypoint_net(inv_f_2_dfm, xyz_embedded_2)

        bones_rst=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst[:B,:,:3] = f_keypoints_2

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst1[:B,:,:3] = f_keypoints

        T, T0, Tr, Tr0, Tc, Tc0, pn_seg_1, pn_seg_2, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(xyz_frame,xyz_frame_cano_dfm,return_joints = True)

        bone_rts_fw = T0
        bone_rts_fw_b = Tr0
        bone_rts_bw = T
        bone_rts_bw_f = Tr

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False,return_R=True,delta_x=None)

        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None)

        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        skin_backward, skin_backward_weight = self.seg_weights(skin_backward, logits_feat, pn_seg_1)
        logits = skin_backward
        probs  = torch.softmax(logits, dim=-1)

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux)
        skin_backward1, skin_backward_weight1 = self.seg_weights(skin_backward1, logits_feat_2, pn_seg_2)

        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw=bone_rts_bw,delta_bone=None, delta_x=None)

        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fw,delta_bone=None, delta_x=None)

        inv_z_can, xyz_embedded_,eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')

        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        inv_z_can_ = inv_z_can / (torch.norm(inv_z_can, dim=-1, keepdim=True) + EPS)

        logits_feat_cano = self.segnet(inv_z_can_, xyz_embedded_, xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(inv_z_can_, xyz_embedded_)
        skin_forward, skin_forward_weight = self.seg_weights(skin_forward, None, skin_backward_weight)
        logits_cano = skin_forward
        probs_cano = torch.softmax(logits_cano, dim=-1)

        probs_ori_cano = torch.softmax(skinning(bones_rst.mean(0), self.pc_cano.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)

        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f,
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)

        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward1, skin_forward_weight1 = self.seg_weights(skin_forward1, None, skin_backward_weight1)
        xyz_frame_cyc1_,_ = lbs_new(bones_rst1, bone_rts_fw_b,
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)

        seg_out = skin_backward_weight[:B, ...]
        ret.update(
            {
                "xyz_frame_ori":pc_full.permute(0,2,1),
                "xyz_frame":xyz_frame[:B,...],
                "xyz_frame_cyc":xyz_frame_cyc[:B,...],
                "xyz_frame_cano": xyz_frame_cano[:B,...],
                "xyz_frame_cano_d": xyz_frame_cano_dfm[:B,...],
                "pc_seg": seg_out,
                "pc_seg_2": skin_backward_weight1[:B,...],
                "pc_seg_cano": skin_forward_weight[:B,...],
                'keypoints': f_keypoints[:B,...],
                'keypoints_2': f_keypoints_2[:B,...],
                'keypoints_cano': bones_dfm[...,:3][:B,...],
                'keypoints_cano_2': bones_dfm1[...,:3][:B,...],
                'pc_cano':self.y_base,
                'pc_seg_ori':probs_ori_cano,
                'part_pv_point': j_coor_1[:B],
                'part_direction': j_drct_1[:B],
                'part_theta': j_angl_1[:B],
                'part_pv_point_c': j_coor_2[:B],
                'part_direction_c': j_drct_2[:B],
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

        if use_color:
            pc_full1= torch.cat((pc_full,color.permute(0,2,1)),dim=1)
        else:
            pc_full1 = pc_full
        B = pc_full1.shape[0]
        if mode == 'cross_full':
            inv_z, inv_z_p, eq_z, t_vec, eq_z_all, x_center = self.netEncoder(pc_full1, mode=mode)
        else:
            inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full1, mode='cross')
            eq_z_all, x_center = None, None

        decoded_pc_inv, patches = self.netDecoder(inv_z)

        rot_mat = self.netRotation(eq_z)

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
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - ret['t'].detach()[:B], ret['rot'][:B].detach().transpose(1, 2))
        J_1 = torch.matmul((joint_label[...,3:]), ret['rot'][:B].detach().transpose(1, 2))
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)
        pc_label_gt = label_one_hot(seg_label, self.num_parts)

        xyz_embedded = ret['inv_f_p']
        xyz_frame = ret['recon_pc'].permute(0, 2, 1)
        inv_f = ret['inv_f'] / (torch.norm(ret['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)
        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)
        delta_shape = self.delta_shape1(ret['patches']) * float(self.opt.s2_delta_shape)
        xyz_frame_cano_dfm = self.y_base.unsqueeze(0).repeat(B,1,1) + delta_shape

        inv_f_2, xyz_embedded_2, _, _ = self.netEncoder(xyz_frame_cano_dfm.permute(0,2,1), mode='cross')
        inv_f_2_dfm = (inv_f_2 / (torch.norm(inv_f_2, dim=-1, keepdim=True) + EPS))
        logits_feat_2 = self.segnet(inv_f_2_dfm, xyz_embedded_2, xyz_frame_cano_dfm)
        f_keypoints_2 = self.full_keypoint_net(inv_f_2_dfm, xyz_embedded_2)

        bones_rst=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst[:B,:,:3] = f_keypoints_2

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst1[:B,:,:3] = f_keypoints

        T, T0, Tr, Tr0, Ti, Ti0, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(torch.cat([inv_f,inv_f_2_dfm],dim=0),return_joints = True,pc_joint_gt=pc_joint_gt)

        bone_rts_fw = T0
        bone_rts_fw_b = Tr0
        bone_rts_bw = T
        bone_rts_bw_f = Tr

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False,return_R=True,delta_x=None)

        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None)

        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        logits = 1.0 * skin_backward + logits_feat * 0.0
        probs  = torch.softmax(logits, dim=-1)
        skin_backward_weight = torch.softmax(logits*100, dim=-1)
        skin_backward_weight[0,...] = pc_label_gt[0,...]

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux)
        skin_backward_weight1 = torch.softmax(skin_backward1*100, dim=-1)

        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw=bone_rts_bw,delta_bone=None, delta_x=None)

        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fw,delta_bone=None, delta_x=None)

        inv_z_can, xyz_embedded_,eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')

        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        inv_z_can_ = inv_z_can / (torch.norm(inv_z_can, dim=-1, keepdim=True) + EPS)

        logits_feat_cano = self.segnet(inv_z_can_, xyz_embedded_, xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(inv_z_can_, xyz_embedded_)
        logits_cano = skin_forward * 1.0 + logits_feat_cano * 0.0
        probs_cano = torch.softmax(logits_cano, dim=-1)
        skin_forward_weight= torch.softmax(logits_cano*100, dim=-1)
        skin_forward_weight[0,...] = pc_label_gt[0,...]

        probs_ori_cano = torch.softmax(skinning(bones_rst.mean(0), self.pc_cano.unsqueeze(0), dskin=None, skin_aux=self.skin_aux)*100, dim=-1)

        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f,
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)

        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward_weight1 =  torch.softmax(skin_forward1 * 100, dim=-1)
        xyz_frame_cyc1_,_ = lbs_new(bones_rst1, bone_rts_fw_b,
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)

        ret.update(
            {
                "xyz_frame_ori":pc_full.permute(0,2,1),
                "xyz_frame":xyz_frame[:1,...],
                "xyz_frame_cyc":xyz_frame_cyc[:1,...],
                "xyz_frame_cano": xyz_frame_cano[:1,...],
                "xyz_frame_cano_d": xyz_frame_cano_dfm[:1,...],
                "pc_seg": torch.softmax(logits*100, dim=-1)[:1,...],
                "pc_seg_d": torch.softmax(skin_backward1*100, dim=-1)[:1,...],
                'keypoints': f_keypoints[0,...],
                'keypoints_cano': bones_dfm1[...,:3][0,...],
                'keypoints_cano_d': f_keypoints_2[0,...],
                'keypoints_cano_':self.bones[...,:3],
                'pc_cano':self.y_base,
                'pc_seg_ori':probs_ori_cano,
                'part_pv_point': j_coor_1[0],
                'part_direction': j_drct_1[0],
                'part_theta': j_angl_1[0],
                'part_pv_point_c': j_coor_2[0],
                'part_direction_c': j_drct_2[0],
                'part_theta_c': j_angl_2[0],
                'pc_joint_gt': pc_joint_gt,
            }
        )
        return ret

    def forward_full_base(self, pc_full, mode='cross', pose_label=None):
        inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full, mode='cross')

        decoded_pc_inv, patches = self.netDecoder(inv_z)

        rot_mat = self.netRotation(eq_z)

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
        pc_full  = input_list['pc_full']
        inv_z, inv_z_p, eq_z, t_vec = self.netEncoder(pc_full, mode='cross')

        decoded_pc_inv, patches = self.netDecoder(inv_z)

        rot_mat = self.netRotation(eq_z)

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
            noise_inv_z, _, noise_eq_z, t_noised_vec = self.netEncoder(noised_pc)
            noised_rot_mat = self.netRotation(noise_eq_z)
            pred_add_noise['rot_aug'] = noised_rot_mat
            pred_add_noise['t_aug'] = t_noised_vec
            pred_add_noise['rot'] = rot_mat
            pred_add_noise['t'] = t_vec

        if self.opt.full_randRT:
            randRT_pc = input_list['pc_randRT']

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

        joint_label = input_list['joint_label']
        pc_joint_gt = torch.zeros_like(joint_label)
        pc_joint_gt[...,:3] = torch.matmul(joint_label[...,:3] - pred_f_RandD['t'].detach(), pred_f_RandD['rot'].detach().transpose(1, 2))
        J_1 = torch.matmul((joint_label[...,3:]), pred_f_RandD['rot'].detach().transpose(1, 2))
        pc_joint_gt[...,3:]  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)

        xyz_embedded = pred_f_RandD['inv_f_p'].detach().clone()
        pred_f_RandD['inv_f'] =pred_f_RandD['inv_f'].detach().clone()
        B=xyz_embedded.shape[0]
        xyz_frame = pred_f_RandD['recon_pc'].permute(0, 2, 1).detach().clone()

        rest_pose_code= self.cano_inv_prior
        inv_f_can = (rest_pose_code / (torch.norm(rest_pose_code, dim=-1, keepdim=True) + EPS)).repeat(B,1)

        inv_f = pred_f_RandD['inv_f'] / (torch.norm(pred_f_RandD['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat = self.segnet(inv_f, xyz_embedded, xyz_frame)
        f_keypoints = self.full_keypoint_net(inv_f, xyz_embedded)

        delta_shape = self.template_delta(pred_f_RandD['patches'], inv_f)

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

        bones_rst1=self.bones.unsqueeze(0).repeat(B,1,1)
        bones_rst1[:B,:,:3]=f_keypoints

        T, T0, Tr, Tr0, Tc, Tc0, pn_seg_1, pn_seg_2, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2 = self.body_rts3(xyz_frame,xyz_frame_cano_dfm,return_joints = True)

        bone_rts_fw = T0
        bone_rts_fw_b = Tr0
        bone_rts_bw = T
        bone_rts_bw_f = Tr

        bone_rts_bwc = Tc
        bone_rts_fwc = Tc0

        bones_dfm, T_joints = bone_transform(bones_rst, bone_rts_fw, is_vec=False, return_R=True,delta_x=None)

        bones_dfm1, T_joints1 = bone_transform(bones_rst1, bone_rts_bw, is_vec=False,return_R=True,delta_x=None)

        skin_backward = skinning(bones_dfm, xyz_frame, dskin=None, skin_aux=self.skin_aux)
        skin_backward, skin_backward_weight = self.seg_weights(skin_backward, logits_feat, pn_seg_1)
        ps = input_list.get('pseudo_label')
        ps_loss = xyz_frame.new_zeros(())
        use_ps = ps is not None and getattr(self, 'ps_on', False)
        if ps is not None:
            ps_loss = F.cross_entropy(logits_feat.reshape(-1, logits_feat.shape[-1]), ps.reshape(-1).long(), ignore_index=-1)
        if use_ps:
            skin_backward, skin_backward_weight = self.pseudo_seg(ps, skin_backward_weight)
        logits = skin_backward
        probs  = torch.softmax(logits, dim=-1)

        skin_backward1 = skinning(bones_dfm1, xyz_frame_cano_dfm, dskin=None, skin_aux=self.skin_aux)
        skin_backward1, skin_backward_weight1 = self.seg_weights(skin_backward1, logits_feat_2, pn_seg_2)

        xyz_frame_cano, bones_dfm = lbs_new(bones_rst, bone_rts_fw, skin_backward_weight, xyz_frame,rts_bw = bone_rts_bw, delta_bone=None, delta_x=None)
        if use_ps:
            skin_backward1, skin_backward_weight1 = self.transfer_seg_template(xyz_frame_cano_dfm, xyz_frame_cano, skin_backward_weight)
        xyz_frame_cano1, bones_dfm1 = lbs_new(bones_rst1, bone_rts_bw, skin_backward_weight1, xyz_frame_cano_dfm,rts_bw = bone_rts_fw, delta_bone=None, delta_x=None)

        xyz_frame_canoc, _ = lbs_new(bones_rst, bone_rts_fwc, skin_backward_weight, xyz_frame,rts_bw = bone_rts_bwc, delta_bone=None, delta_x=None)
        xyz_frame_canoc1, _ = lbs_new(bones_rst, bone_rts_bwc, skin_backward_weight1, xyz_frame_cano_dfm, rts_bw = bone_rts_fwc,delta_bone=None, delta_x=None)
        R0 = bone_rts_bwc.reshape(xyz_frame.shape[0], self.num_parts, 3, 4)[:, 0, :, :3]
        base_var_loss = ((R0 - R0.mean(0, keepdim=True)) ** 2).sum((-1, -2)).mean()
        as_seg_loss = xyz_frame.new_zeros(()); as_ang_loss = xyz_frame.new_zeros(())
        if getattr(self.opt, 's2_as_w', 0) > 0 and getattr(self, 'as_on', True):
            as_seg_loss, as_ang_loss = self.angle_search_loss(
                xyz_frame, xyz_frame_cano_dfm, bone_rts_bwc, j_coor_2, j_drct_2, j_angl_1, j_angl_2,
                torch.log(skin_backward_weight + 1e-8), torch.log(skin_backward_weight1 + 1e-8))
        pj_loss, pa_loss = self.pseudo_joint_losses(input_list, pred_f_RandD, j_coor_1, j_drct_1, j_coor_2, j_drct_2,
                                                    j_angl_1, j_angl_2, xyz_frame)

        with torch.no_grad():
            if full_model is not None:
                inv_z_can, xyz_embedded_, eq_z_can, t_vec_can = full_model.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
                decoded_pc_inv_can, _ = full_model.netDecoder(inv_z_can)
                rot_mat_can = full_model.netRotation(eq_z_can)
            else:
                inv_z_can, xyz_embedded_, eq_z_can, t_vec_can = self.netEncoder(xyz_frame_cano.permute(0,2,1), mode='cross')
                decoded_pc_inv_can, _ = self.netDecoder(inv_z_can)
                rot_mat_can = self.netRotation(eq_z_can)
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

        skin_forward = skinning(bones_rst, xyz_frame_cano, dskin=None, skin_aux=self.skin_aux)
        pred_f_RandD_can['inv_f'] = pred_f_RandD_can['inv_f'] / (torch.norm(pred_f_RandD_can['inv_f'], dim=-1, keepdim=True) + EPS)
        logits_feat_cano = self.segnet(pred_f_RandD_can['inv_f'], pred_f_RandD_can['inv_f_p'], xyz_frame_cano)
        f_keypoints_cano = self.full_keypoint_net(pred_f_RandD_can['inv_f'], pred_f_RandD_can['inv_f_p'])
        skin_forward, skin_forward_weight = self.seg_weights(skin_forward, None, skin_backward_weight)
        logits_cano = skin_forward

        probs_cano = torch.softmax(logits_cano, dim=-1)
        xyz_frame_cyc,_ = lbs_new(bones_rst, bone_rts_bw_f,
                            skin_forward_weight, xyz_frame_cano, backward=False,delta_bone=None, delta_x=None)

        skin_forward1 = skinning(bones_rst1, xyz_frame_cano1, dskin=None, skin_aux=self.skin_aux)
        skin_forward1, skin_forward_weight1 = self.seg_weights(skin_forward1, None, skin_backward_weight1)
        xyz_frame_cyc1,_ = lbs_new(bones_rst1, bone_rts_fw_b,
                            skin_forward_weight1, xyz_frame_cano1, backward=False,delta_bone=None, delta_x=None)
        pred_rd_lbs = {
            'pc_logits': skin_backward,
            'pc_logits_2': skin_backward1,
            'pc_seg_s': skin_backward_weight,
            'pc_seg_s_2': skin_backward_weight1,
            'keypoints': f_keypoints,
            'keypoints_2': f_keypoints_2,
            'pc_seg_gt':input_list['label'],
            "xyz_frame": xyz_frame,
            "xyz_frame_2": xyz_frame_cano_dfm,
            "xyz_frame_cyc": xyz_frame_cyc,
            "xyz_frame_cyc_c":xyz_frame_canoc1,
            "xyz_frame_cyc_2": xyz_frame_cyc1,
            "xyz_frame_cyc_2c": xyz_frame_canoc,
            "bones": bones_dfm,
            "bones_2": bones_dfm1,
            'T_joints': T_joints,
            'T_joints_2': T_joints1,
            'ps_loss': ps_loss,
            'pj_loss': pj_loss,
            'pa_loss': pa_loss,
            'base_var_loss': base_var_loss,
            'as_seg_loss': as_seg_loss,
            'as_ang_loss': as_ang_loss,
            'part_pv_point': j_coor_1,
            'part_direction': j_drct_1,
            'part_theta': j_angl_1,
            'trans_matrix': T,
            'trans_matrix_r': Tr,
            'R_g':pred_f_RandD['rot'],
            't_g':pred_f_RandD['t'],
        }
        pred_rd_lbs_can = {
            'pc_logits': skin_forward,
            'pc_logits_2': skin_forward1,
            'pc_seg_s': skin_forward_weight,
            'pc_seg_s_2': skin_forward_weight1,
            'keypoints': f_keypoints_cano,
            'pc_seg_gt':input_list['label'],
            "xyz_frame": xyz_frame_cano,
            "xyz_frame_2": xyz_frame_cano1,
            'pc_joint_gt':pc_joint_gt,
            'pc_pose_gt':input_list['pose_label'],
            'bones': bones_rst,
            'bones_2': bones_rst1,
            'pc_cano': self.y_base,
            'inv_f_prior': self.cano_inv_prior,
            'shape_v': delta_shape,
            'part_pv_point': j_coor_2,
            'part_direction': j_drct_2,
            'part_theta': j_angl_2,
            'inv_f_2_dfm':inv_f_2,
            'inv_f_can':rest_pose_code.repeat(B,1),
            'inv_z_can_inter':inv_z_can[:B,...],
            'trans_matrix': T0,
            'trans_matrix_r': Tr0,
        }

        return pred_f_RandD, pred_f_RandD_can, pred_rd_lbs, pred_rd_lbs_can

    def transform_lbs_points(self, points, bone_rts_bw_f, j_coor_1, skin_forward_weight):
        xyz_in2 = points.view(-1,1024,3)
        xyz_in2 = xyz_in2 - j_coor_1
        rts2 = bone_rts_bw_f.view(-1,self.num_parts,3,4)
        Rmat2 = rts2[:,:,:3,:3]
        Tmat2 = rts2[:,:,:3,3]
        Rmat_w2 = (skin_forward_weight[...,None,None] * Rmat2[:,None]).sum(2)
        Tmat_w2 = (skin_forward_weight[...,None] * Tmat2[:,None]).sum(2)
        pts_out2 = Rmat_w2.matmul(xyz_in2[...,None]) + Tmat_w2[...,None]
        xyz_frame_cyc = pts_out2[...,0]

        return xyz_frame_cyc

    def set_bones(self):
        ret = self.forward_test(self.pc_cano.unsqueeze(0).permute(0,2,1))
        labels = ret['pc_seg_ori'].squeeze(0)
        labels = labels / (labels.sum(dim=0, keepdim=True) + 1e-8)
        points = self.pc_cano
        means = torch.matmul(labels.T,points)
        self.bones[:,:3].values = means

    def get_optim_params(self):

        params = itertools.chain([self.skin_aux, self.bones], self.full_seg_net.parameters(),self.full_keypoint_net.parameters())
        params_full = itertools.chain(self.netRotation.parameters(), self.netEncoder.parameters(),self.netDecoder.parameters())
        params_aux = itertools.chain( self.body_rts3.parameters(), self.delta_shape1.parameters())
        return params,params_full,params_aux

    def correct_bones(self, bones_rst, rest_pose_code, inverse=False):
        bone_rts_rst = self.body_rts3(rest_pose_code.repeat(2,1))[0]
        if inverse:
            bone_rts_rst = rtk_invert(bone_rts_rst, self.num_parts)
        bones_rst = bone_transform(bones_rst, bone_rts_rst, is_vec=True)[0]
        return bones_rst, bone_rts_rst

    def correct_rest_pose(self, bone_rts_fw, bone_rts_rst):
        rts_shape = bone_rts_fw.shape
        bone_rts_rst_inv = bone_rts_rst
        bone_rts_rst_inv = bone_rts_rst_inv.repeat(rts_shape[0],rts_shape[1],1)
        bone_rts_fw = rtk_compose(bone_rts_fw,bone_rts_rst_inv)
        return bone_rts_fw

    def transform_apply_can_rot(self, rotated_recon,trot, rand_t,color=None):
        pred_can_rot = {}
        expected_rot = trot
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
        return input_list


def get_shape_prior_path(opt, required=False):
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
                sampling_ratio = 0.4,
                sampling_density = 0.5,
                kernel_density = 1,
                kernel_multiplier = 2,
                input_radius = 1.0,
                sigma_ratio= 0.5,
                xyz_pooling = None,
                so3_pooling = "max",to_file=None):
    device = opt.device

    params = {'name': 'Invariant VNN_MLP Model_RD',
              }

    params['cage_deform_net']={
        "cross_seg_dim_input": opt.model.cross_seg_dim_input,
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

    if to_file is not None:
        with open(to_file, 'w') as outfile:
            json.dump(params, outfile, indent=4)
    model = I_RED_rd_lbs_exe2(opt.model, save_path=get_shape_prior_path(opt, required=True),device=device).to(device)

    return model

def build_model_from(opt, outfile_path=None):
    return build_model(opt, to_file=outfile_path)
