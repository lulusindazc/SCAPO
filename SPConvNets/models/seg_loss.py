import torch
import torch.nn as nn
from pytorch3d import loss
import torch.nn.functional as F
from SPConvNets.models.supp_loss_funcs import RotationLoss, OrthogonalLoss, u_chamfer_distance
from pytorch3d.ops import knn_points, knn_gather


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

    def entropy_loss(self, pred_rd_full):
        probs =pred_rd_full['pc_seg']
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        avg_probs = probs.mean(dim=(0,1))
        diversity_loss = torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        return entropy.mean() + diversity_loss*0.1

    def compactness_loss(self,pred_rd_full):
        part_probs = pred_rd_full['part_probs']
        centroids = pred_rd_full['keypoints']
        recon_pc_full = pred_rd_full['recon_pc']

        expanded_centroids = torch.einsum('bkd,bnk->bndk', centroids, part_probs)
        loss = ((recon_pc_full.unsqueeze(-1) - expanded_centroids) ** 2).sum(dim=2)
        loss = (loss * part_probs).sum(dim=-1).mean()
        return loss

    def knn_smoothness_loss(self,pred_rd_full, k=10):
        pc = pred_rd_full['recon_pc']
        probs = pred_rd_full['part_probs']
        B, N, K = probs.shape

        dist = torch.cdist(pc, pc)

        knn_idx = dist.topk(k=k+1, dim=-1, largest=False).indices[:, :, 1:]

        idx_expanded = knn_idx.unsqueeze(-1).expand(-1, -1, -1, K)
        neighbor_probs = torch.gather(probs.unsqueeze(1).expand(B, N, N, K), 2, idx_expanded)

        center_probs = probs.unsqueeze(2).expand_as(neighbor_probs)

        smoothness = ((center_probs - neighbor_probs)**2).mean()
        return smoothness

    def cyc_loss(self, pred_rd_full):
        xyz_frame = pred_rd_full["xyz_frame_"]
        xyz_frame_cyc = pred_rd_full["xyz_frame_cyc"]
        loss_cycle_recon_full, _ = self.criterionPCRecon(xyz_frame_cyc, xyz_frame)
        return loss_cycle_recon_full

    def soft_contrastive_loss(self, pred_rd_full, eps=1e-8):
        part_probs = torch.softmax(pred_rd_full['pc_seg'], dim=-1)
        features = pred_rd_full['retrieval_feature']
        B,N, D = features.shape
        K = part_probs.shape[-1]
        centroids = pred_rd_full['retrieval_tokens']

        diffs = features.unsqueeze(1) - centroids.unsqueeze(0)
        dists_sq = (diffs ** 2).sum(dim=2)
        intra_loss = (part_probs * dists_sq).sum() / N

        cdist = torch.cdist(centroids, centroids, p=2)
        mask = ~torch.eye(K, dtype=torch.bool, device=features.device)
        inter_loss = (cdist[mask] ** 2).mean()

        loss = intra_loss - inter_loss
        return loss

    def soft_contrastive_loss_batched(self, pred_rd_full, eps=1e-8):
        part_probs = pred_rd_full['pc_seg']
        features = pred_rd_full['retrieval_feature']

        B, N, D = features.shape
        K = part_probs.shape[2]

        part_probs_ = part_probs.unsqueeze(3)
        features_ = features.unsqueeze(2)
        weighted_feats = part_probs_ * features_

        sum_weights = part_probs.sum(dim=1, keepdim=True).clamp(min=eps)
        centroids = weighted_feats.sum(dim=1) / sum_weights.transpose(1, 2)

        diffs = features_.expand(-1, -1, K, -1) - centroids.unsqueeze(1)
        dists_sq = (diffs ** 2).sum(dim=3)
        intra_loss = (part_probs * dists_sq).sum(dim=(1, 2)) / N

        centroids_a = centroids.unsqueeze(2)
        centroids_b = centroids.unsqueeze(1)
        inter_dists_sq = ((centroids_a - centroids_b) ** 2).sum(dim=3)

        eye = torch.eye(K, dtype=torch.bool, device=features.device).unsqueeze(0)
        mask = ~eye
        inter_loss = inter_dists_sq[mask.expand(B, -1, -1)].view(B, K, K - 1).mean(dim=(1, 2))

        total_loss = intra_loss - inter_loss
        return total_loss.mean()

    def forward(self, pred_rd_full=None, pred_rd_partial=None):
        loss_name_list = {}
        loss_sum = 0.0
        loss_kp_seg = self.cal_kp_seg_loss(pred_rd_full)
        loss_name_list['kp_seg'] = loss_kp_seg
        loss_sum += loss_kp_seg

        loss_kp_recon = self.cal_kp_recon_loss(pred_rd_full)
        loss_name_list['kp_recon'] = loss_kp_recon
        loss_sum += loss_kp_recon

        loss_seg = self.cal_seg_loss(pred_rd_full)
        loss_name_list['seg'] = loss_seg
        loss_sum += loss_seg

        loss_knn_smoothness = self.knn_smoothness_loss(pred_rd_full, k=10)*0.05
        loss_name_list['knn_smooth'] = loss_knn_smoothness
        loss_sum += loss_knn_smoothness

        return loss_name_list, loss_sum
