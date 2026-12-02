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

    # keypoints extracted should be better in the center of its support region
    def cal_kp_seg_loss(self, pred_rd_full, min_support_pixels=20):
        kp_full = pred_rd_full['keypoints']
        pc_seg_full = pred_rd_full['pc_seg']  # bs x nofP x nofkp
        recon_pc_full = pred_rd_full['recon_pc']  # bs x nofP x 3
        bs, nofP, nofKP = pc_seg_full.shape
        kp_support_pixel_num_full = torch.sum(pc_seg_full.detach(), dim=1)  # soft arrangement, bs x nofkp
        # bs x nfkp x 3
        kp_seg_full_loss = []
        pc_seg_center_full = (pc_seg_full.permute(0, 2, 1) @ recon_pc_full)  # bs  nofKP x 3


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

    #   keypoints should be evenly distributed in the point cloud
    def cal_kp_recon_loss(self, pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        recon_pc_full = pred_rd_full['recon_pc']
        loss_kp_recon_full, _ = self.criterionPCRecon(kp_full, recon_pc_full)
        
        return loss_kp_recon_full
    
    def cal_seg_loss(self,pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        pc_seg_full = pred_rd_full['pc_seg']  # bs x nofP x nofkp
        recon_pc_full = pred_rd_full['recon_pc']  # bs x nofP x 3
        
        distance = torch.cdist(recon_pc_full,kp_full)
        dis,dis_idx = torch.topk(distance,k=1,dim = -1,largest= False)
        gt_pc_seg = F.one_hot(dis_idx.squeeze(-1)).detach()
        # import pdb; pdb.set_trace()
        loss_seg = torch.mean((pc_seg_full - gt_pc_seg)*(pc_seg_full - gt_pc_seg))
        
        return loss_seg
    
    def entropy_loss(self, pred_rd_full):
        """
        seg_logits: Tensor of shape (B, N, K) - raw logits for K parts over N points.
        """
        probs =pred_rd_full['pc_seg']# torch.softmax(pred_rd_full['pc_seg'], dim=-1)  # (B, N, K)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)  # (B, N)
        avg_probs = probs.mean(dim=(0,1))  # (K,)
        diversity_loss = torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        # import pdb;pdb.set_trace()
        return entropy.mean() + diversity_loss*0.1

    def compactness_loss(self,pred_rd_full):
        """
        points: (B, N, 3)
        part_probs: (B, N, K) - soft assignment to each part
        """
        # B, N, K = part_probs.shape
        # part_probs = part_probs / (part_probs.sum(dim=1, keepdim=True) + 1e-6)  # normalize
        part_probs = pred_rd_full['part_probs']
        centroids = pred_rd_full['keypoints']
        recon_pc_full = pred_rd_full['recon_pc']

        # Expand to compare each point with its part centroid
        expanded_centroids = torch.einsum('bkd,bnk->bndk', centroids, part_probs)
        loss = ((recon_pc_full.unsqueeze(-1) - expanded_centroids) ** 2).sum(dim=2)  # (B, N, K)
        loss = (loss * part_probs).sum(dim=-1).mean()  # (B, N) → scalar
        return loss

    def knn_smoothness_loss(self,pred_rd_full, k=10):
        """
        pc: (B, N, 3)  - point cloud coordinates
        probs: (B, N, K) - predicted probabilities
        """
        pc = pred_rd_full['recon_pc']
        probs = pred_rd_full['part_probs']
        B, N, K = probs.shape

        # Pairwise distances (B, N, N)
        dist = torch.cdist(pc, pc)  

        # Get k nearest neighbors (excluding self)
        knn_idx = dist.topk(k=k+1, dim=-1, largest=False).indices[:, :, 1:]  # (B, N, k)

        # Gather neighbor probs
        idx_expanded = knn_idx.unsqueeze(-1).expand(-1, -1, -1, K)  # (B, N, k, K)
        neighbor_probs = torch.gather(probs.unsqueeze(1).expand(B, N, N, K), 2, idx_expanded)

        # Compare center vs neighbors
        center_probs = probs.unsqueeze(2).expand_as(neighbor_probs)  # (B, N, k, K)

        # Smoothness: L2 difference
        smoothness = ((center_probs - neighbor_probs)**2).mean()
        return smoothness
        
    def cyc_loss(self, pred_rd_full):
        xyz_frame = pred_rd_full["xyz_frame_"] 
        xyz_frame_cyc = pred_rd_full["xyz_frame_cyc"]
        loss_cycle_recon_full, _ = self.criterionPCRecon(xyz_frame_cyc, xyz_frame)
        return loss_cycle_recon_full
    
    def soft_contrastive_loss(self, pred_rd_full, eps=1e-8):
        """
        features: (N, D) tensor of point features
        part_probs: (N, K) softmax probabilities for K parts
        """
        part_probs = torch.softmax(pred_rd_full['pc_seg'], dim=-1) #pred_rd_full['pc_seg']
        features = pred_rd_full['retrieval_feature'] #/ (torch.norm(pred_rd_full['retrieval_feature'], dim=-1, keepdim=True) + eps)
        # import pdb; pdb.set_trace()
        B,N, D = features.shape
        K = part_probs.shape[-1]
        centroids = pred_rd_full['retrieval_tokens'] #/ (torch.norm(pred_rd_full['retrieval_feature'], dim=-1, keepdim=True) + eps)
        # import pdb; pdb.set_trace()

        # # Step 1: Soft centroids
       
        # pc_seg = part_probs.permute(0, 2, 1)
        # weighted_feats = (pc_seg *features) 
        # sum_weights = part_probs.sum(dim=1).unsqueeze(1) + eps  # (K, 1)
        # centroids = weighted_feats.sum(dim=0) / sum_weights  # (K, D)

        # Step 2: Intra-cluster loss
        # ||x_i - mu_j||^2 * p_ij
        diffs = features.unsqueeze(1) - centroids.unsqueeze(0)  # (N, K, D)
        dists_sq = (diffs ** 2).sum(dim=2)  # (N, K)
        intra_loss = (part_probs * dists_sq).sum() / N

        # Step 3: Inter-cluster loss
        cdist = torch.cdist(centroids, centroids, p=2)  # (K, K)
        mask = ~torch.eye(K, dtype=torch.bool, device=features.device)
        inter_loss = (cdist[mask] ** 2).mean()

        loss = intra_loss - inter_loss
        return loss

    def soft_contrastive_loss_batched(self, pred_rd_full, eps=1e-8):
        """
        Batched soft contrastive loss for part clustering.

        Args:
            features: Tensor of shape (B, N, D) - point features
            part_probs: Tensor of shape (B, N, K) - softmax probabilities for K parts
        Returns:
            loss: scalar tensor
        """
        part_probs = pred_rd_full['pc_seg'] #pred_rd_full['pc_seg']
        features = pred_rd_full['retrieval_feature'] #/ (torch.norm(pred_rd_full['retrieval_feature'], dim=-1, keepdim=True) + eps) #pred_rd_full['retrieval_feature']
        # centroids = pred_rd_full['retrieval_tokens']

        B, N, D = features.shape
        K = part_probs.shape[2]

        # # Step 1: Compute soft centroids for each batch
        part_probs_ = part_probs.unsqueeze(3)  # (B, N, K, 1)
        features_ = features.unsqueeze(2)      # (B, N, 1, D)
        weighted_feats = part_probs_ * features_  # (B, N, K, D)

        # # Sum over points to get centroids
        sum_weights = part_probs.sum(dim=1, keepdim=True).clamp(min=eps)  # (B, 1, K)
        centroids = weighted_feats.sum(dim=1) / sum_weights.transpose(1, 2)  # (B, K, D)

        # Step 2: Intra-cluster loss
        # Compute ||x_i - mu_j||^2 * p_ij
        diffs = features_.expand(-1, -1, K, -1) - centroids.unsqueeze(1)  # (B, N, K, D)
        dists_sq = (diffs ** 2).sum(dim=3)  # (B, N, K)
        intra_loss = (part_probs * dists_sq).sum(dim=(1, 2)) / N  # (B,)

        # Step 3: Inter-cluster loss
        # Pairwise squared distances between centroids
        centroids_a = centroids.unsqueeze(2)  # (B, K, 1, D)
        centroids_b = centroids.unsqueeze(1)  # (B, 1, K, D)
        inter_dists_sq = ((centroids_a - centroids_b) ** 2).sum(dim=3)  # (B, K, K)

        # Mask to exclude diagonal
        eye = torch.eye(K, dtype=torch.bool, device=features.device).unsqueeze(0)  # (1, K, K)
        mask = ~eye  # (1, K, K)
        inter_loss = inter_dists_sq[mask.expand(B, -1, -1)].view(B, K, K - 1).mean(dim=(1, 2))  # (B,)

        # Total loss
        total_loss = intra_loss - inter_loss  # (B,)
        # import pdb; pdb.set_trace()
        return total_loss.mean()
        
    def forward(self, pred_rd_full=None, pred_rd_partial=None):
        loss_name_list = {}
        loss_sum = 0.0
        # import pdb; pdb.set_trace()
        loss_kp_seg = self.cal_kp_seg_loss(pred_rd_full)
        loss_name_list['kp_seg'] = loss_kp_seg
        loss_sum += loss_kp_seg
        
        # loss_entropy = self.entropy_loss(pred_rd_full)
        # loss_name_list['entropy'] = loss_entropy
        # loss_sum += loss_entropy

        loss_kp_recon = self.cal_kp_recon_loss(pred_rd_full) 
        loss_name_list['kp_recon'] = loss_kp_recon
        loss_sum += loss_kp_recon
        
        
        loss_seg = self.cal_seg_loss(pred_rd_full)
        loss_name_list['seg'] = loss_seg
        loss_sum += loss_seg

        # loss_contrastive = self.soft_contrastive_loss_batched(pred_rd_full)*1000
        # loss_name_list['contrastive'] = loss_contrastive
        # loss_sum += loss_contrastive

        loss_knn_smoothness = self.knn_smoothness_loss(pred_rd_full, k=10)*0.05
        loss_name_list['knn_smooth'] = loss_knn_smoothness
        loss_sum += loss_knn_smoothness

        # loss_compact = self.compactness_loss(pred_rd_full)#*500
        # loss_name_list['compact'] = loss_compact
        # loss_sum += loss_compact
        # loss_cyc = self.cyc_loss(pred_rd_full)
        # loss_name_list['cyc_loss'] = loss_cyc
        # loss_sum += loss_cyc
        # import pdb; pdb.set_trace()
        # if 'rigloss' in pred_rd_full:
        #     loss_rig = pred_rd_full['rigloss']
        #     loss_name_list['rigloss'] = loss_rig
        #     loss_sum += loss_rig
        # import pdb; pdb.set_trace()
        # if "bones_dfm" in pred_rd_full:
        #     loss_bones = self.criterionMSE(pred_rd_full["bones_dfm"][:,:,:3], pred_rd_full['keypoints'])
        #     loss_name_list['bones'] = loss_bones
        #     loss_sum += loss_bones
        return loss_name_list, loss_sum