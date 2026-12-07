import torch
import torch.nn as nn
from pytorch3d import loss
import torch.nn.functional as F
from SPConvNets.models.supp_loss_funcs import RotationLoss, OrthogonalLoss, u_chamfer_distance
from pytorch3d.ops import knn_points, knn_gather

class Full_loss(nn.Module):
    def __init__(self, opt):
        super(Full_loss, self).__init__()
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionROT = RotationLoss(device=opt.base_device, which_metric=opt.full_which_rot_metric)
        self.criterionOrtho = OrthogonalLoss(device=opt.base_device, which_metric=opt.full_which_ortho_metric)

    def cal_rot_dist(self, R1, R2, detach_R2=False):
        if detach_R2:
            dist = self.criterionROT(R1, R2.detach())
        else:
            dist = self.criterionROT(R1, R2)
        return dist

    def cal_trans_dist(self, T1, T2, detach_T2=False):
        if detach_T2:
            dist = self.criterionMSE(T1, T2.detach())
        else:
            dist = self.criterionMSE(T1, T2)
        return dist

    def cal_recon_loss(self, pred_recon):
        recon_pc = pred_recon['recon_pc']
        pc = pred_recon['pc']
        loss_recon_1 = self.criterionPCRecon(recon_pc.permute(0, 2, 1), pc.permute(0, 2, 1))[0] * \
                       self.opt.full_weight_recon1
        return loss_recon_1

    def cal_recon_inv_loss(self, pred_recon,root_pose=None):
        recon_pc_inv = pred_recon['recon_pc_inv']
        pc_at_inv = pred_recon['pc_at_inv']
        pc_ori= pred_recon['pc_ori'].permute(0, 2, 1)
        if self.opt.full_detached_recon_2:

            loss_recon_2 = self.criterionPCRecon(pc_ori,
                                                recon_pc_inv.permute(0, 2, 1))[0] * self.opt.full_weight_recon2*10
        else:
            loss_recon_2 = self.criterionPCRecon(pc_ori,
                                                recon_pc_inv.permute(0, 2, 1))[0] * self.opt.full_weight_recon2*10
            loss_recon_2 += self.criterionPCRecon(pc_at_inv.permute(0, 2, 1),
                                                pc_ori)[0] * self.opt.full_weight_recon2*10
        return loss_recon_2

    def cal_ortho_loss(self, pred_recon):
        rot_for_ortho = pred_recon.get('rot_raw', pred_recon['rot'])
        loss_ortho = self.criterionOrtho(rot_for_ortho) * self.opt.full_weight_ortho
        t_vec = pred_recon['t_vec']
        t_rand = pred_recon['t_rand']
        loss_t = self.cal_trans_dist(t_vec,t_rand,True)
        return loss_ortho + loss_t

    def cal_add_noise_loss(self, pred_add_noise=None):
        if pred_add_noise is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_add_noise:
            noised_rot_mat = pred_add_noise['rot_aug']
            t_noised_vec = pred_add_noise['t_aug']
            rot_mat = pred_add_noise['rot']
            t_vec = pred_add_noise['t']
            loss_noised_rot = self.cal_rot_dist(noised_rot_mat, rot_mat,
                                                self.opt.full_detach_aug_loss) * self.opt.full_weight_noise_R
            loss_noised_T = self.cal_trans_dist(t_noised_vec, t_vec,
                                                self.opt.full_detach_aug_loss) * self.opt.full_weight_noise_T
            if self.opt.full_add_ortho_aug:
                loss_noised_ortho = self.criterionOrtho(noised_rot_mat) * self.opt.full_weight_ortho
                return loss_noised_rot, loss_noised_T, loss_noised_ortho
            else:
                return loss_noised_rot, loss_noised_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_fps_loss(self, pred_fps=None):
        if pred_fps is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_fps:
            fps_rot_mat = pred_fps['rot_aug']
            t_fps_vec = pred_fps['t_aug']
            rot_mat = pred_fps['rot']
            t_vec = pred_fps['t']
            loss_fps_rot = self.cal_rot_dist(fps_rot_mat, rot_mat,
                                             self.opt.full_detach_aug_loss) * self.opt.full_weight_fps_R
            loss_fps_T = self.cal_trans_dist(t_fps_vec, t_vec,
                                             self.opt.full_detach_aug_loss) * self.opt.full_weight_fps_T
            if self.opt.full_add_ortho_aug:
                loss_fps_ortho = self.criterionOrtho(fps_rot_mat) * self.opt.full_weight_ortho
                return loss_fps_rot, loss_fps_T, loss_fps_ortho
            else:
                return loss_fps_rot, loss_fps_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_knn_loss(self, pred_remove_knn=None):
        if pred_remove_knn is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_remove_knn:
            remove_knn_rot_mat = pred_remove_knn['rot_aug']
            t_remove_knn_vec = pred_remove_knn['t_aug']
            rot_mat = pred_remove_knn['rot']
            t_vec = pred_remove_knn['t']
            loss_remove_knn_rot = self.cal_rot_dist(remove_knn_rot_mat, rot_mat,
                                                    self.opt.full_detach_aug_loss) * self.opt.full_weight_part_R
            loss_remove_knn_T = self.cal_trans_dist(t_remove_knn_vec, t_vec,
                                                    self.opt.full_detach_aug_loss) * self.opt.full_weight_part_T
            if self.opt.full_add_ortho_aug:
                loss_remove_knn_ortho = self.criterionOrtho(remove_knn_rot_mat) * self.opt.full_weight_ortho
                return loss_remove_knn_rot, loss_remove_knn_T, loss_remove_knn_ortho
            else:
                return loss_remove_knn_rot, loss_remove_knn_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_resample_loss(self, pred_resample=None):
        if pred_resample is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_fps:
            resample_rot_mat = pred_resample['rot_aug']
            t_resample_vec = pred_resample['t_aug']
            rot_mat = pred_resample['rot']
            t_vec = pred_resample['t']
            loss_resample_rot = self.cal_rot_dist(resample_rot_mat, rot_mat,
                                                  self.opt.full_detach_aug_loss) * self.opt.full_weight_sample_R
            loss_resample_T = self.cal_trans_dist(t_resample_vec, t_vec,
                                                  self.opt.full_detach_aug_loss) * self.opt.full_weight_sample_T
            if self.opt.full_add_ortho_aug:
                loss_resample_ortho = self.criterionOrtho(resample_rot_mat) * self.opt.full_weight_ortho
                return loss_resample_rot, loss_resample_T, loss_resample_ortho
            else:
                return loss_resample_rot, loss_resample_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_can_rot_loss(self, pred_can_rot=None):
        if pred_can_rot is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_apply_can_rot:
            can_rot_rot_mat = pred_can_rot['rot_aug']
            t_can_rot_vec = pred_can_rot['t_aug']
            rot_mat = pred_can_rot['rot']
            t_vec = pred_can_rot['t']
            loss_can_rot_rot = self.cal_rot_dist(can_rot_rot_mat, rot_mat,
                                                 False) * self.opt.full_weight_can_R
            loss_can_rot_T = self.cal_trans_dist(t_can_rot_vec, t_vec,
                                                 False) * self.opt.full_weight_can_T
            if self.opt.full_add_ortho_aug:
                loss_can_rot_ortho = self.criterionOrtho(can_rot_rot_mat) * self.opt.full_weight_ortho
                return loss_can_rot_rot, loss_can_rot_T, loss_can_rot_ortho
            else:
                return loss_can_rot_rot, loss_can_rot_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_randrt_loss(self, pred_randRT):
        if pred_randRT is None:
            return 0.0
        if self.opt.full_randRT:
            pc = pred_randRT['pc']
            recon_pc_randRT = pred_randRT['pc_randRT']
            loss_randrt = self.criterionPCRecon(recon_pc_randRT, pc.permute(0, 2, 1))[0] * \
                          self.opt.full_weight_rand_RT
            return loss_randrt
        else:
            return 0.0

    def forward(self, pred, root_pose=None):
        pred_recon = pred["pred_recon"]
        pred_add_noise = pred["pred_add_noise"]
        pred_fps = pred["pred_fps"]
        pred_remove_knn = pred["pred_remove_knn"]
        pred_resample = pred["pred_resample"]
        pred_randRT = pred["pred_randRT"]
        pred_can_rot = pred["pred_can_rot"]

        loss_name_list = {}
        loss_sum = 0.0
        loss_recon_1 = self.cal_recon_loss(pred_recon)
        loss_name_list['recon_1'] = loss_recon_1
        loss_sum += loss_recon_1

        loss_recon_2 = self.cal_recon_inv_loss(pred_recon,root_pose=root_pose)
        loss_name_list['recon_2'] = loss_recon_2
        loss_sum += loss_recon_2

        loss_ortho = self.cal_ortho_loss(pred_recon)
        loss_name_list['ortho'] = loss_ortho
        loss_sum += loss_ortho

        if self.opt.full_add_noise:
            loss_noised_rot, loss_noised_T, loss_noised_ortho = self.cal_add_noise_loss(pred_add_noise)
            loss_name_list['noised_rot'] = loss_noised_rot
            loss_name_list['noised_T'] = loss_noised_T
            loss_sum += (loss_noised_ortho + loss_noised_rot + loss_noised_T)

        if self.opt.full_fps:
            loss_fps_rot, loss_fps_T, loss_fps_ortho = self.cal_fps_loss(pred_fps)
            loss_name_list['fps_rot'] = loss_fps_rot
            loss_name_list['fps_T'] = loss_fps_T
            loss_sum += (loss_fps_ortho + loss_fps_rot + loss_fps_T)

        if self.opt.full_remove_knn:
            loss_knn_rot, loss_knn_T, loss_knn_ortho = self.cal_knn_loss(pred_remove_knn)
            loss_name_list['knn_rot'] = loss_knn_rot
            loss_name_list['knn_T'] = loss_knn_T
            loss_sum += (loss_knn_ortho + loss_knn_rot + loss_knn_T)

        if self.opt.full_resample:
            loss_resample_rot, loss_resample_T, loss_resample_ortho = self.cal_resample_loss(pred_resample)
            loss_name_list['resample_rot'] = loss_resample_rot
            loss_name_list['resample_T'] = loss_resample_T
            loss_sum += (loss_resample_ortho + loss_resample_rot + loss_resample_T)

        if self.opt.full_apply_can_rot:
            loss_can_rot, loss_can_T, loss_can_ortho = self.cal_can_rot_loss(pred_can_rot)
            loss_name_list['can_rot'] = loss_can_rot
            loss_name_list['can_T'] = loss_can_T
            loss_sum += (loss_can_ortho + loss_can_rot + loss_can_T)

        if self.opt.full_randRT:
            loss_randrt = self.cal_randrt_loss(pred_randRT)
            loss_name_list['randrt'] = loss_randrt
            loss_sum += loss_randrt
        return loss_name_list, loss_sum


class Full_loss_simple(nn.Module):
    def __init__(self, opt):
        super(Full_loss_simple, self).__init__()
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionROT = RotationLoss(device=opt.base_device, which_metric=opt.full_which_rot_metric)
        self.criterionOrtho = OrthogonalLoss(device=opt.base_device, which_metric=opt.full_which_ortho_metric)

    def cal_rot_dist(self, R1, R2, detach_R2=False):
        if detach_R2:
            dist = self.criterionROT(R1, R2.detach())
        else:
            dist = self.criterionROT(R1, R2)
        return dist

    def cal_trans_dist(self, T1, T2, detach_T2=False):
        if detach_T2:
            dist = self.criterionMSE(T1, T2.detach())
        else:
            dist = self.criterionMSE(T1, T2)
        return dist

    def cal_recon_loss(self, pred_recon):
        recon_pc = pred_recon['recon_pc']
        pc = pred_recon['pc']
        loss_recon_1 = self.criterionPCRecon(recon_pc.permute(0, 2, 1), pc.permute(0, 2, 1))[0] * \
                       self.opt.full_weight_recon1
        return loss_recon_1

    def cal_recon_inv_loss(self, pred_recon):
        recon_pc_inv = pred_recon['recon_pc_inv']
        pc_at_inv = pred_recon['pc_at_inv']
        if self.opt.full_detached_recon_2:
            loss_recon_2 = self.criterionPCRecon(pc_at_inv.permute(0, 2, 1).detach(),
                                                 recon_pc_inv.permute(0, 2, 1))[0] * self.opt.full_weight_recon2
        else:
            loss_recon_2 = self.criterionPCRecon(pc_at_inv.permute(0, 2, 1),
                                                 recon_pc_inv.permute(0, 2, 1))[0] * self.opt.full_weight_recon2
        return loss_recon_2

    def cal_ortho_loss(self, pred_recon):
        rot_for_ortho = pred_recon.get('rot_raw', pred_recon['rot'])
        loss_ortho = self.criterionOrtho(rot_for_ortho) * self.opt.full_weight_ortho
        t_vec = pred_recon['t_vec']
        t_rand = pred_recon['t_rand']
        loss_t = self.cal_trans_dist(t_vec,t_rand,True)
        return loss_ortho + loss_t

    def cal_add_noise_loss(self, pred_add_noise=None):
        if pred_add_noise is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_add_noise:
            noised_rot_mat = pred_add_noise['rot_aug']
            t_noised_vec = pred_add_noise['t_aug']
            rot_mat = pred_add_noise['rot']
            t_vec = pred_add_noise['t']
            loss_noised_rot = self.cal_rot_dist(noised_rot_mat, rot_mat,
                                                self.opt.full_detach_aug_loss) * self.opt.full_weight_noise_R
            loss_noised_T = self.cal_trans_dist(t_noised_vec, t_vec,
                                                self.opt.full_detach_aug_loss) * self.opt.full_weight_noise_T
            if self.opt.full_add_ortho_aug:
                loss_noised_ortho = self.criterionOrtho(noised_rot_mat) * self.opt.full_weight_ortho
                return loss_noised_rot, loss_noised_T, loss_noised_ortho
            else:
                return loss_noised_rot, loss_noised_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_fps_loss(self, pred_fps=None):
        if pred_fps is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_fps:
            fps_rot_mat = pred_fps['rot_aug']
            t_fps_vec = pred_fps['t_aug']
            rot_mat = pred_fps['rot']
            t_vec = pred_fps['t']
            loss_fps_rot = self.cal_rot_dist(fps_rot_mat, rot_mat,
                                             self.opt.full_detach_aug_loss) * self.opt.full_weight_fps_R
            loss_fps_T = self.cal_trans_dist(t_fps_vec, t_vec,
                                             self.opt.full_detach_aug_loss) * self.opt.full_weight_fps_T
            if self.opt.full_add_ortho_aug:
                loss_fps_ortho = self.criterionOrtho(fps_rot_mat) * self.opt.full_weight_ortho
                return loss_fps_rot, loss_fps_T, loss_fps_ortho
            else:
                return loss_fps_rot, loss_fps_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_knn_loss(self, pred_remove_knn=None):
        if pred_remove_knn is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_remove_knn:
            remove_knn_rot_mat = pred_remove_knn['rot_aug']
            t_remove_knn_vec = pred_remove_knn['t_aug']
            rot_mat = pred_remove_knn['rot']
            t_vec = pred_remove_knn['t']
            loss_remove_knn_rot = self.cal_rot_dist(remove_knn_rot_mat, rot_mat,
                                                    self.opt.full_detach_aug_loss) * self.opt.full_weight_part_R
            loss_remove_knn_T = self.cal_trans_dist(t_remove_knn_vec, t_vec,
                                                    self.opt.full_detach_aug_loss) * self.opt.full_weight_part_T
            if self.opt.full_add_ortho_aug:
                loss_remove_knn_ortho = self.criterionOrtho(remove_knn_rot_mat) * self.opt.full_weight_ortho
                return loss_remove_knn_rot, loss_remove_knn_T, loss_remove_knn_ortho
            else:
                return loss_remove_knn_rot, loss_remove_knn_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_resample_loss(self, pred_resample=None):
        if pred_resample is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_fps:
            resample_rot_mat = pred_resample['rot_aug']
            t_resample_vec = pred_resample['t_aug']
            rot_mat = pred_resample['rot']
            t_vec = pred_resample['t']
            loss_resample_rot = self.cal_rot_dist(resample_rot_mat, rot_mat,
                                                  self.opt.full_detach_aug_loss) * self.opt.full_weight_sample_R
            loss_resample_T = self.cal_trans_dist(t_resample_vec, t_vec,
                                                  self.opt.full_detach_aug_loss) * self.opt.full_weight_sample_T
            if self.opt.full_add_ortho_aug:
                loss_resample_ortho = self.criterionOrtho(resample_rot_mat) * self.opt.full_weight_ortho
                return loss_resample_rot, loss_resample_T, loss_resample_ortho
            else:
                return loss_resample_rot, loss_resample_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_can_rot_loss(self, pred_can_rot=None):
        if pred_can_rot is None:
            return 0.0, 0.0, 0.0
        if self.opt.full_apply_can_rot:
            can_rot_rot_mat = pred_can_rot['rot_aug']
            t_can_rot_vec = pred_can_rot['t_aug']
            rot_mat = pred_can_rot['rot']
            t_vec = pred_can_rot['t']
            loss_can_rot_rot = self.cal_rot_dist(can_rot_rot_mat, rot_mat,
                                                 False) * self.opt.full_weight_can_R
            loss_can_rot_T = self.cal_trans_dist(t_can_rot_vec, t_vec,
                                                 False) * self.opt.full_weight_can_T
            if self.opt.full_add_ortho_aug:
                loss_can_rot_ortho = self.criterionOrtho(can_rot_rot_mat) * self.opt.full_weight_ortho
                return loss_can_rot_rot, loss_can_rot_T, loss_can_rot_ortho
            else:
                return loss_can_rot_rot, loss_can_rot_T, 0.0
        else:
            return 0.0, 0.0, 0.0

    def cal_randrt_loss(self, pred_randRT):
        if pred_randRT is None:
            return 0.0
        if self.opt.full_randRT:
            pc = pred_randRT['pc']
            recon_pc_randRT = pred_randRT['pc_randRT']
            loss_randrt = self.criterionPCRecon(recon_pc_randRT, pc.permute(0, 2, 1))[0] * \
                          self.opt.full_weight_rand_RT
            return loss_randrt
        else:
            return 0.0

    def forward(self, pred):
        pred_recon = pred["pred_recon"]

        loss_name_list = {}
        loss_sum = 0.0
        loss_recon_1 = self.cal_recon_loss(pred_recon)
        loss_name_list['recon_1'] = loss_recon_1
        loss_sum += loss_recon_1

        loss_recon_2 = self.cal_recon_inv_loss(pred_recon)
        loss_name_list['recon_2'] = loss_recon_2
        loss_sum += loss_recon_2

        return loss_name_list, loss_sum


class KP_SEG_loss(nn.Module):
    def __init__(self, opt):
        super(KP_SEG_loss, self).__init__()
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionCosine = F.cosine_similarity
        self.criterionROT = RotationLoss(device=opt.base_device, which_metric=opt.partial_which_rot_metric)
        self.criterionOrtho = OrthogonalLoss(device=opt.base_device, which_metric=opt.partial_which_ortho_metric)

    def cal_kp_seg_loss(self, pred_rd_full, min_support_pixels=20):
        kp_full = pred_rd_full['keypoints']
        pc_seg_full = pred_rd_full['pc_seg']
        recon_pc_full = pred_rd_full['recon_pc']
        bs, nofP, nofKP = pc_seg_full.shape
        kp_support_pixel_num_full = torch.sum(pc_seg_full.detach(), dim=1)
        kp_seg_full_loss = []
        pc_seg_center_full = (pc_seg_full.permute(0, 2, 1) @ recon_pc_full)

        for i in range(bs):
            for j in range(nofKP):
                pc_seg_center_now = pc_seg_center_full[i, j, :]
                pc_seg_center_support = kp_support_pixel_num_full[i, j]
                if pc_seg_center_support < min_support_pixels:
                    continue
                pc_seg_center_now = pc_seg_center_now / pc_seg_center_support
                kp_full_now = kp_full[i, j, :]
                kp_seg_full_loss_now = torch.sum((kp_full_now - pc_seg_center_now) * (kp_full_now - pc_seg_center_now))
                kp_seg_full_loss.append(kp_seg_full_loss_now)

        nofL_full = len(kp_seg_full_loss)
        if nofL_full == 0:
            return 0.0
        kp_seg_full_loss = torch.stack(kp_seg_full_loss)

        return (torch.sum(kp_seg_full_loss)) / (nofL_full)

    def cal_kp_recon_loss(self, pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        recon_pc_full = pred_rd_full['recon_pc']
        loss_kp_recon_full, _ = self.criterionPCRecon(kp_full, recon_pc_full)

        return loss_kp_recon_full

    def cal_seg_loss(self,pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        pc_seg_full = pred_rd_full['pc_seg']
        recon_pc_full = pred_rd_full['recon_pc']

        distance = torch.cdist(recon_pc_full,kp_full)
        dis,dis_idx = torch.topk(distance,k=1,dim = -1,largest= False)
        gt_pc_seg = F.one_hot(dis_idx.squeeze(-1)).detach()
        loss_seg = torch.mean((pc_seg_full - gt_pc_seg)*(pc_seg_full - gt_pc_seg))

        return loss_seg

    def forward(self, pred_rd_full=None, pred_rd_partial=None):
        loss_name_list = {}
        loss_sum = 0.0
        loss_kp_seg = self.cal_kp_seg_loss(pred_rd_full)
        loss_name_list['kp_seg'] = loss_kp_seg
        loss_sum += loss_kp_seg

        loss_kp_recon = self.cal_kp_recon_loss(pred_rd_full) * 4
        loss_name_list['kp_recon'] = loss_kp_recon
        loss_sum += loss_kp_recon

        loss_seg = self.cal_seg_loss(pred_rd_full)
        loss_name_list['seg'] = loss_seg
        loss_sum += loss_seg

        if 'cyc_loss' in pred_rd_full:
            loss_cyc = pred_rd_full['cyc_loss']
            loss_name_list['cyc_loss'] = loss_cyc
            loss_sum += loss_cyc

        if "bones_dfm" in pred_rd_full:
            loss_bones = self.criterionMSE(pred_rd_full["bones_dfm"][:,:,:3], pred_rd_full['keypoints'])
            loss_name_list['bones'] = loss_bones
            loss_sum += loss_bones
        return loss_name_list, loss_sum


class Retrieval_loss(nn.Module):
    def __init__(self, opt):
        super(Retrieval_loss, self).__init__()
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionCosine = F.cosine_similarity
        self.criterionROT = RotationLoss(device=opt.base_device, which_metric=opt.partial_which_rot_metric)
        self.criterionOrtho = OrthogonalLoss(device=opt.base_device, which_metric=opt.partial_which_ortho_metric)

    def cal_R_and_D_loss(self, pred_rd_full, pred_rd_partial,cage_out, min_support_pixels=20, max_bear_error=20.):
        r_tokens_full = pred_rd_full['retrieval_tokens']
        r_tokens_partial = pred_rd_partial['retrieval_tokens']
        bs, nofKP, _ = r_tokens_full.shape

        pc_seg_partial = pred_rd_partial['pc_seg']
        kp_support_pixel_num_partial = torch.sum(pc_seg_partial, dim=1)
        pc_seg_full = pred_rd_full['pc_seg']
        kp_support_pixel_num_full = torch.sum(pc_seg_full, dim=1)

        pc_partial = pred_rd_partial['recon_pc']
        pc_full_deform = cage_out['deformed'].transpose(1,2)

        x_nn = knn_points(pc_partial, pc_full_deform, K=1)
        cham_x = x_nn.dists[..., 0]
        cham_x = cham_x.unsqueeze(-1)
        seg_2_deform_loss = (pc_seg_partial.transpose(2, 1) @ cham_x).squeeze(-1)

        loss_R_and_D = []
        for i in range(bs):
            for j in range(nofKP):
                seg_def_loss_now = seg_2_deform_loss[i, j]
                kp_support_pixel_now = kp_support_pixel_num_partial[i, j]
                if kp_support_pixel_now < min_support_pixels:
                    continue
                kp_support_pixel_full_now = kp_support_pixel_num_full[i, j]
                if kp_support_pixel_full_now < min_support_pixels:
                    continue
                seg_def_loss_now = seg_def_loss_now / kp_support_pixel_now
                seg_def_loss_relative_now = seg_def_loss_now / self.opt.cross_R_and_D_average_error
                seg_def_loss_relative_now = torch.sigmoid(seg_def_loss_relative_now)

                r_tokens_full_now = r_tokens_full[i, j, :] / kp_support_pixel_full_now
                r_tokens_partial_now = r_tokens_partial[i, j, :] / kp_support_pixel_now
                r_dis = torch.sum(torch.pow((r_tokens_full_now - r_tokens_partial_now), 2.))
                loss_rd_now = torch.pow(r_dis - seg_def_loss_relative_now, 2.)
                if loss_rd_now > max_bear_error:
                    continue
                loss_R_and_D.append(loss_rd_now)

        nofL = len(loss_R_and_D)
        if nofL == 0:
            return 0.0
        loss_R_and_D = torch.stack(loss_R_and_D)
        loss_R_and_D = torch.sum(loss_R_and_D) / (nofL + 1) * self.opt.cross_weight_R_and_D
        return loss_R_and_D

    def forward(self, pred_rd_full=None, pred_rd_partial=None, cage_out=None):
        loss_name_list = {}
        loss_sum = 0.0

        loss_rd = self.cal_R_and_D_loss(pred_rd_full, pred_rd_partial,cage_out)
        loss_name_list['rd'] = loss_rd
        loss_sum += loss_rd

        return loss_name_list, loss_sum
