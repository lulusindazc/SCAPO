import torch
import torch.nn as nn
from pytorch3d import transforms

# this file contains two classes
# The goal is to get the keypoint features
# and decide how to deform the source shape according to keypoint displacement

# given the point-wise feature and segmentation, get the
# feature of the corresponding keypoint

class RetrievalNet(nn.Module):
    def __init__(self, opt):
        super(RetrievalNet, self).__init__()
        self.opt = opt

    def forward(self, p_f, pc_seg):
        # p_f: bs x nof_p x c_dim
        # pc_seg: bs x nofP x 12
        # return retrieval tokens: bs x 12 x (c_dim)
        # here pc_seg is also differentiable
        pc_seg = pc_seg.permute(0, 2, 1)
        key_point_f = (pc_seg @ p_f)  # bs x 12 x (c_dim)
        return key_point_f



class RetrievalNetV2(nn.Module):
    def __init__(self, opt):
        super(RetrievalNetV2, self).__init__()
        self.opt = opt
        in_dim= opt.base_encoder_nlatent
        self.conv1d_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, in_dim),
        )

        
    def forward(self,p_f, pc_seg):
        p_f = self.conv1d_block(p_f)
        pc_seg = pc_seg.permute(0, 2, 1)
        key_point_f = (pc_seg @ p_f)  # bs x nofP x (c_dim)
    
        return key_point_f,p_f


class RetrievalNetV3(nn.Module):
    def __init__(self, opt):
        super(RetrievalNetV3, self).__init__()
        self.opt = opt
        in_dim= opt.base_encoder_nlatent
        self.conv1d_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, in_dim),
        )

        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            # nn.Linear(512, 512),
            # nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3 ),
        )
        
    def forward(self,p_f, pc_seg):
        p_f = self.conv1d_block(p_f)
        pc_seg = pc_seg.permute(0, 2, 1)
        key_point_f = (pc_seg @ p_f)  # bs x nofP x (c_dim)
        ####
        keypoints = self.keypoint_extraction_block(key_point_f)

        ###
        return key_point_f,p_f,keypoints


class DeltaSkinningWeights(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(DeltaSkinningWeights, self).__init__()
        # self.opt = opt
        # in_dim= opt.base_encoder_nlatent +  128 #opt.cross_seg_class
        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_channels, 512),
            nn.ReLU(inplace=True),
            # nn.Linear(512, 512),
            # nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_channels),
        )
        

    def forward(self, inv_feature,pc_f_p=None):
        #  bs x c_dim  ===>  bs x 3 x keypoints
        if pc_f_p is not None:
            bs, nofp = pc_f_p.shape[0], pc_f_p.shape[1]
            # import pdb; pdb.set_trace()
            inv_feature_expand = inv_feature.unsqueeze(1).repeat(1, nofp, 1)
            combined_f = torch.cat([inv_feature_expand, pc_f_p], dim=-1)
            # combined_f=torch.max(combined_f, 1, keepdim=False)[0]
        else:
            combined_f = inv_feature
        # import pdb; pdb.set_trace()
        keypoints = self.keypoint_extraction_block(combined_f)
        
        return keypoints    



class DeltaSkinningWeights_new(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(DeltaSkinningWeights_new, self).__init__()
        # self.opt = opt
        # in_dim= opt.base_encoder_nlatent +  128 #opt.cross_seg_class
        # self.keypoint_extraction_block = nn.Sequential(
        #     nn.Linear(in_channels, 256),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(256, 128),
        #     nn.Linear(128, out_channels),
        # )

        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_channels, 512),
            nn.ReLU(inplace=True),
            # nn.Linear(512, 512),
            # nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_channels),
        )

    def forward(self, inv_feature):
        #  bs x c_dim  ===>  bs x 3 x keypoints
        # import pdb; pdb.set_trace()
        keypoints = self.keypoint_extraction_block(inv_feature)
        return keypoints


class DeltaShape(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(DeltaShape, self).__init__()
        # self.opt = opt
        # in_dim= opt.base_encoder_nlatent +  128 #opt.cross_seg_class
        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.BatchNorm1d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Linear(in_channels, out_channels),
        )

    def forward(self, inv_feature):
        keypoints = self.keypoint_extraction_block(inv_feature)
        return keypoints




from SPConvNets.models.net_bank.vanilla_pn import *



class ResnetPointnet(nn.Module):
    """PointNet-based encoder network with ResNet blocks.

    Args:
        c_dim (int): dimension of latent code c
        dim (int): input points dimension
        hidden_dim (int): hidden dimension of the network
    """

    def __init__(self, nmask, njoint, dim=3, hidden_dim=256, rotation_range=180, joint_type='r'):
        super().__init__()
        self.nmask = nmask
        self.njoint = njoint
        self.joint_type = joint_type
        self.rotation_range = rotation_range / 180 * torch.pi
        self.fc_pos = nn.Linear(dim, 2*hidden_dim)
        self.block_0 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_1 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_2 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_3 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_4 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.bn_0 = nn.BatchNorm1d(hidden_dim)
        self.bn_1 = nn.BatchNorm1d(hidden_dim)
        self.bn_2 = nn.BatchNorm1d(hidden_dim)
        self.bn_3 = nn.BatchNorm1d(hidden_dim)
        self.bn_4 = nn.BatchNorm1d(hidden_dim)

        self.fc_s = nn.Sequential(
            nn.Conv1d(hidden_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 32, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, nmask, 1),
            )
        self.fc_j = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.Linear(128, self.njoint*8),
            )
        self.fc_c = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
            )
        self.fc_k = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.Linear(128, nmask*3),
            )
        
        self.actvn = nn.ReLU()
        self.pool = maxpool
        self.joint_base = nn.Parameter(torch.zeros(self.njoint, 3))
        self.drct_base = nn.Parameter(torch.ones((self.njoint,3)) / (3**0.5))
        '''
        self.sample_fc = nn.ModuleList()
        self.sample_bn = nn.ModuleList()
        for i in range(len(sample_dim)):
            self.sample_fc.append(nn.Linear(sample_dim[i]*12, hidden_dim))
            self.sample_bn.append(nn.BatchNorm1d(hidden_dim))
        
        trace_idx_ori, trace_idx_rot = sptk.get_relativeV_index()
        self.register_buffer("trace_idx_ori", torch.tensor(trace_idx_ori.swapaxes(0,1), dtype=torch.long))  # 12*60
        self.register_buffer("trace_idx_rot", torch.tensor(trace_idx_rot.swapaxes(0,1), dtype=torch.long))
        '''
    def forward(self, p1, p2, augmentation=False,return_joints=False):
        B, N, D = p1.size()
        p = torch.stack([p1,p2],dim=1)#B,2,3,N
        net = p.reshape(2*B, N, 3)
        # net = p.permute(0,2,1)

        net = self.fc_pos(net)
        net = self.block_0(net)
        net = self.bn_0(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_1(net)
        net = self.bn_1(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_2(net)
        net = self.bn_2(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_3(net)
        net = self.bn_3(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_4(net)
        net = self.bn_4(net.permute(0,2,1)).permute(0,2,1)
        net = net.permute(0,2,1)#2B,D,N
        pool = self.pool(net, dim=-1)#2B,D

        keypoints = self.fc_k(pool).reshape(-1, self.nmask, 3)
        keypoints_1 = keypoints.reshape(B,2,self.nmask,-1)[:,0]
        keypoints_2 = keypoints.reshape(B,2,self.nmask,-1)[:,1]


        s = self.fc_s(net)
        s = F.softmax(s, dim=1) #2B,P,N
        s_1 = s.reshape(B,2,self.nmask,-1)[:,0]
        s_2 = s.reshape(B,2,self.nmask,-1)[:,1]

        j = self.fc_j(pool).reshape(-1, 8, self.njoint) #2B,8,P-1
      
        j_coor = j[:,:3].permute(0,2,1)#2B,P-1,3
      
        j_drct = (j[:,3:6] / torch.norm(j[:,3:6], dim=1, keepdim=True)).permute(0,2,1)#2B,J,3
        j_angl = self.rotation_range * (torch.sigmoid(j[:,6:,:]) - 0.5).permute(0,2,1)#2B,J,2

        j_coor = j_coor.reshape(B,2,self.njoint,3)
        j_drct = j_drct.reshape(B,2,self.njoint,3)
        j_angl = j_angl.reshape(B,2,self.njoint,2)
        j_coor_1 = j_coor[:,0]
        j_coor_2 = j_coor[:,1]
        j_drct_1 = j_drct[:,0] # B,J,3
        j_drct_2 = j_drct[:,1]
        j_angl_1 = j_angl[:,0]
        j_angl_2 = j_angl[:,1]

        if augmentation:
            noise_1 = 1e-2 * (torch.rand_like(j_drct_1) - 0.5)
            noise_2 = 1e-2 * (torch.rand_like(j_drct_2) - 0.5)
            j_drct_1 = j_drct_1 + noise_1
            j_drct_2 = j_drct_2 + noise_2
            j_drct_1 = j_drct_1 / torch.norm(j_drct_1, dim=-1, keepdim=True)
            j_drct_2 = j_drct_2 / torch.norm(j_drct_2, dim=-1, keepdim=True)

        res_drct_1 = drct_rotation(j_drct_1, j_drct_2)#B,J,3,3
        res_angl_1 = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only
        res_trans_1 = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only
        res_drct_2 = drct_rotation(j_drct_2, j_drct_1)#B,J,3,3
        res_angl_2 = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2 = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only


        res_drct_1s = drct_rotation(j_drct_1, j_drct_1)#B,J,3,3.  R1
        res_angl_1s = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1s = j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only
        res_angl_1si = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1))
        res_trans_1si = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)
        




        if self.joint_type == 'r':
            R = res_angl_1 @ res_drct_1.unsqueeze(2) #B,J,2,3,3 For r joint only
            # I = torch.eye(3).to(R)
            t = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)# - R @ j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            R0 = res_angl_2 @ res_drct_2.unsqueeze(2) #B,J,2,3,3 For r joint only
            # I = torch.eye(3).to(R0)
            t0 = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)# - R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            Ri = res_angl_1 #B,J,2,3,3 For r joint only
            ti = torch.zeros_like(t).to(Ri)  # [B, J, 2, 3, 1]

            Ri0 = res_angl_2 #B,J,2,3,3 For r joint only
            ti0 = torch.zeros_like(t).to(Ri0)  # [B, J, 2, 3, 1]


        elif self.joint_type == 'p':
            I = torch.eye(3).to(res_drct_1)
            R = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # 
            t =  res_trans_1.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)# [B, J, 2, 3, 1]
            
            R0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # identity rotation
            t0 =  res_trans_2.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
            
            Ri = I.expand(B//2, P, 2, 3, 3)
            ti = res_trans_1.unsqueeze(-1) 

            Ri0 = I.unsqueeze(0).repeat(B*P,1,1).reshape(-1,P,2,3,3)
            ti0 = res_trans_2.unsqueeze(-1) 


        Rr = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1) # rest pose code in observed space
        tr = j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

        Rr0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # rest pose code in canonical space
        tr0 = j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

        T = torch.cat([R, t], dim=-1)                           # [B, J, 2, 3, 4]
        T0 = torch.cat([R0, t0], dim=-1) 

        Tr = torch.cat([Rr, tr], dim=-1)                           # [B, J, 2, 3, 4]
        Tr0 = torch.cat([Rr0, tr0], dim=-1)

        Ti = torch.cat([Ri, ti], dim=-1)                           # [B, J, 2, 3, 4]
        Ti0 = torch.cat([Ri0, ti0], dim=-1) 

        if return_joints:
            return T.view(B,1,-1),T0.view(B,1,-1), s_1.permute(0,2,1), s_2.permute(0,2,1), keypoints_1, keypoints_2, j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2
        else:
            return T.view(B,1,-1),T0.view(B,1,-1), s_1.permute(0,2,1), s_2.permute(0,2,1), keypoints_1, keypoints_2

        # return p1_align, s_1, j_coor_1, j_drct_1, j_angl_1, p2_align, s_2, j_coor_2, j_drct_2, j_angl_2


class AttentionPool(nn.Module):
    def __init__(self, feature_dim, heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(heads, feature_dim))  # [H, D]
        self.softmax = nn.Softmax(dim=2)

    def forward(self, features):
        # features: [B, D, N]
        B, D, N = features.shape
        q = self.query.unsqueeze(0).repeat(B, 1, 1)  # [B, H, D]
        attn = torch.einsum('bhd,bdn->bhn', q, features)  # [B, H, N]
        attn = self.softmax(attn)
        pooled = torch.einsum('bhn,bdn->bhd', attn, features)  # [B, H, D]
        return pooled.reshape(B, -1)  # [B, H*D]
    
def absolute_rts(rts, pivot):
    """rts: B,J,2,3,4 applied as R (x - pivot) + t  ->  absolute [R | t - R pivot]."""
    R = rts[..., :3, :3]
    t = rts[..., :3, 3:4] - R @ pivot
    return torch.cat([R, t], dim=-1)


def mean_rotation(R):
    """Differentiable mean of rotations R: B,K,3,3 via sign-aligned quaternion averaging."""
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
    q = matrix_to_quaternion(R)  # B,K,4
    sign = torch.sign((q * q[:, :1]).sum(-1, keepdim=True))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    q = F.normalize((q * sign).mean(1), dim=-1)
    return quaternion_to_matrix(q)


def joints_to_parts(rts):
    """B,J,2,3,4 per-joint (base, moving) transforms -> B,P,3,4 per-part transforms.

    J == 1: parts [base, moving].  J == 2: joint j connects base part 0 with part j+1;
    the two base-part estimates are merged (quaternion mean of rotations, mean of translations).
    """
    B, J = rts.shape[:2]
    if J == 1:
        return rts[:, 0]
    base_R = mean_rotation(rts[:, :, 0, :3, :3])
    base_t = rts[:, :, 0, :3, 3:4].mean(1)
    base = torch.cat([base_R, base_t], dim=-1).unsqueeze(1)
    return torch.cat([base, rts[:, :, 1]], dim=1)



class ResnetPointnet1(nn.Module):
    """PointNet-based encoder network with ResNet blocks.

    Args:
        c_dim (int): dimension of latent code c
        dim (int): input points dimension
        hidden_dim (int): hidden dimension of the network
    """

    def __init__(self, nmask, njoint, dim=3, hidden_dim=256, shape_prior= None, rotation_range=180, joint_type='r'):
        super().__init__()
        self.nmask = nmask
        self.njoint = njoint
        self.joint_type = joint_type
        self.rotation_range = rotation_range / 180 * torch.pi

        self.num_output = 8

        self.fc_pos = nn.Linear(dim, 2*hidden_dim)
        self.block_0 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_1 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_2 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_3 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_4 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.bn_0 = nn.BatchNorm1d(hidden_dim)
        self.bn_1 = nn.BatchNorm1d(hidden_dim)
        self.bn_2 = nn.BatchNorm1d(hidden_dim)
        self.bn_3 = nn.BatchNorm1d(hidden_dim)
        self.bn_4 = nn.BatchNorm1d(hidden_dim)

        self.fc_s = nn.Sequential(
            nn.Conv1d(hidden_dim, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 32, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, nmask, 1),
            )
        self.fc_j = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),  # because AttentionPool output is [B, H*D]
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim*4, 256),
            # nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.njoint*8),
            )
        
        
        self.pool = maxpool
        self.pool_f = AttentionPool(hidden_dim, heads=4)
        self.actvn = nn.ReLU()
        self.bn_5 = nn.BatchNorm1d(hidden_dim)


      

        for m in self.fc_j.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.constant_(m.weight, 1.0)  # scale
                torch.nn.init.constant_(m.bias, 0.0)    # shift

        self.joint_base = nn.Parameter(torch.zeros(self.njoint, 3))
        self.drct_base = nn.Parameter(torch.ones((self.njoint,3)) / (3**0.5))

        if shape_prior is not None:
            from pytorch3d.ops import sample_farthest_points
            # pc: [B, N, 3]
            fps_joints, _ = sample_farthest_points(shape_prior.unsqueeze(0), K=self.njoint)  # [B, K, 3]
            self.joint_base = nn.Parameter(fps_joints.squeeze(0))
        '''
        self.sample_fc = nn.ModuleList()
        self.sample_bn = nn.ModuleList()
        for i in range(len(sample_dim)):
            self.sample_fc.append(nn.Linear(sample_dim[i]*12, hidden_dim))
            self.sample_bn.append(nn.BatchNorm1d(hidden_dim))
        
        trace_idx_ori, trace_idx_rot = sptk.get_relativeV_index()
        self.register_buffer("trace_idx_ori", torch.tensor(trace_idx_ori.swapaxes(0,1), dtype=torch.long))  # 12*60
        self.register_buffer("trace_idx_rot", torch.tensor(trace_idx_rot.swapaxes(0,1), dtype=torch.long))
        '''
    def forward(self, p1, p2, return_joints=False, pc_joint_gt=None):
        B, N, D = p1.size()
        p = torch.stack([p1,p2],dim=1)#B,2,N,3
        net = p.reshape(2*B, N, 3)
        # net = p.permute(0,2,1)

        net = self.fc_pos(net)
        net = self.block_0(net)
        net = self.bn_0(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_1(net)
        net = self.bn_1(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_2(net)
        net = self.bn_2(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_3(net)
        net = self.bn_3(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_4(net)
        net = self.bn_4(net.permute(0,2,1)).permute(0,2,1)
        net = net.permute(0,2,1)#2B,D,N
        # pool = self.pool(net, dim=-1)#2B,D

        # keypoints = self.fc_k(pool).reshape(-1, self.nmask, 3)
        # keypoints_1 = keypoints.reshape(B,2,self.nmask,-1)[:,0]
        # keypoints_2 = keypoints.reshape(B,2,self.nmask,-1)[:,1]

        
        s = self.fc_s(net)
        s = F.softmax(s, dim=1) #2B,P,N
        s_1 = s.reshape(B,2,self.nmask,-1)[:,0]
        s_2 = s.reshape(B,2,self.nmask,-1)[:,1]


        # pool = F.relu(pool)                # add nonlinearity
        # pool = self.bn_5(pool)        
        pool = self.pool_f(net)#2B,D
        x = self.fc_j(pool)#.reshape(-1, 8, self.njoint) #2B,8,P-1



        B = x.shape[0]
        B_h = B//2
        rts = x.view(-1,self.num_output)  # bs B,x
        P = rts.shape[0]//B
        x = x.view(B, P, 8)  # [B, P, 8]

        j_coor = self.joint_base.unsqueeze(0) + x[:, :, :3]             # [B, P, 3] — joint pivot c
        j_drct = F.normalize(x[:, :, 3:6] + self.drct_base.unsqueeze(0), dim=-1)  # [B, P, 3] — joint axis d
        j_angl = self.rotation_range * (torch.sigmoid(x[:, :, 6:8]) - 0.5)#2B,J,2

        # j_angl = self.rotation_range * (torch.tanh(x[:, :, 6:8])* 0.5) #2B,J,2


        j_coor = j_coor.reshape(-1,2,P,3)
        j_drct = j_drct.reshape(-1,2,P,3)
        j_angl = j_angl.reshape(-1,2,P,2)
        j_coor_1 = j_coor[:,0] # B,J,3
        j_coor_2 = j_coor[:,1]
        j_drct_1 = j_drct[:,0] # B,J,3
        j_drct_2 = j_drct[:,1]
        j_angl_1 = j_angl[:,0]  # B,J,2
        j_angl_2 = j_angl[:,1] 

        # import pdb;pdb.set_trace()
        if pc_joint_gt is not None:
            j_coor_1[0,...] = pc_joint_gt[0,...,:3]
            j_drct_1[0,...] = pc_joint_gt[0,...,3:]


        res_drct_1s = drct_rotation(j_drct_1, j_drct_1)#B,J,3,3.  R1
        res_angl_1s = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1s = j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only
        # res_angl_1si = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1))
        # res_trans_1si = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)
        


        res_drct_1 = drct_rotation(j_drct_1, j_drct_2)#B,J,3,3.  R1
        res_angl_1 = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1 = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only

        res_drct_2 = drct_rotation(j_drct_2, j_drct_1)#B,J,3,3
        res_angl_2 = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2 = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only


        res_drct_2s = drct_rotation(j_drct_2, j_drct_2)#B,J,3,3
        res_angl_2s = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2s = j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only
      
        # res_angl_2si = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        # res_trans_2si = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only



        if self.joint_type == 'r':
            R = res_angl_1 @ res_drct_1.unsqueeze(2) #B,J,2,3,3 For r joint only
            t = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  #- R @ j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)# [B, J, 2, 3, 1]
            
            Rs = res_angl_1s @ res_drct_1s.unsqueeze(2)
            ts = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) #- Rs @ j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            Rsi = Rs.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            tsi = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            R0 = res_angl_2 @ res_drct_2.unsqueeze(2) #B,J,2,3,3 For r joint only
            t0 = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) # R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]
            
            R0s = res_angl_2s @ res_drct_2s.unsqueeze(2)
            t0s = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)

            R0si = R0s.permute(0,1,2,4,3).contiguous() #res_angl_2si @ res_drct_2s.unsqueeze(2)
            t0si = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)


        elif self.joint_type == 'p':
            I = torch.eye(3).to(res_drct_1)
            R = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # 
            t =  res_trans_1.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)# [B, J, 2, 3, 1]
            
            Rs = res_drct_1s.unsqueeze(2).repeat(1, 1, 2, 1, 1) 
            ts = res_trans_1s.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]

            Rsi = Rs.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            tsi =  j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) -  Rsi.matmul(res_trans_1s.unsqueeze(-1))# [B, J, 2, 3, 1]

            R0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # identity rotation
            t0 =  res_trans_2.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
            R0s = res_drct_2s.unsqueeze(2).repeat(1, 1, 2, 1, 1) 
            t0s = res_trans_2s.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]

            R0si = R0s.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            t0si =  j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) - R0si.matmul(res_trans_2s.unsqueeze(-1))# [B, J, 2, 3, 1]


    
        T = torch.cat([R, t], dim=-1)               #torch.cat([R.view(B//2,1,-1), t.view(B//2,1,-1)], dim=-1) #torch.cat([R, t], dim=-1)                           # [B, J, 2, 3, 4]
        T0 = torch.cat([R0, t0], dim=-1)  #torch.cat([R0.view(B//2,1,-1), t0.view(B//2,1,-1)], dim=-1) #torch.cat([R0, t0], dim=-1) 

        Ts = torch.cat([Rs, ts], dim=-1)        #torch.cat([Rs.view(B//2,1,-1), ts.view(B//2,1,-1)], dim=-1)#                   # [B, J, 2, 3, 4]
        T0s = torch.cat([R0s, t0s], dim=-1)  #torch.cat([R0s.view(B//2,1,-1), t0s.view(B//2,1,-1)], dim=-1) #torch.cat([R0s, t0s], dim=-1) 

        # import pdb;pdb.set_trace()
        Tsi = torch.cat([Rsi, tsi], dim=-1)  #torch.cat([Rsi.view(B//2,1,-1), tsi.view(B//2,1,-1)], dim=-1) #                          # [B, J, 2, 3, 4]
        T0si = torch.cat([R0si, t0si], dim=-1)  #torch.cat([R0si.view(B//2,1,-1), t0si.view(B//2,1,-1)], dim=-1) # 

        # Each joint transform above is applied as x' = R (x - c_in) + t, where c_in is the pivot of
        # the source frame. Fold the pivot in ([R | t - R c_in]) so that every part has an absolute
        # rigid transform, and map the per-joint transforms to per-part bones (part order [0,1,0,2]
        # for two joints, as in OP-Align): each moving part has its own pivot and the two estimates
        # of the base part are merged.
        c1 = j_coor_1.unsqueeze(2).unsqueeze(-1)  # B,J,1,3,1
        c2 = j_coor_2.unsqueeze(2).unsqueeze(-1)
        Ts = absolute_rts(Ts, c1)
        T0s = absolute_rts(T0s, c2)
        Tsi = absolute_rts(Tsi, c1)
        T0si = absolute_rts(T0si, c2)
        T = absolute_rts(T, c1)
        T0 = absolute_rts(T0, c2)
        Ts, T0s, Tsi, T0si, T, T0 = [joints_to_parts(x_) for x_ in (Ts, T0s, Tsi, T0si, T, T0)]
        if return_joints:
            return Ts.view(B,1,-1),T0s.view(B,1,-1), Tsi.view(B,1,-1),T0si.view(B,1,-1), T.view(B,1,-1), T0.view(B,1,-1), s_1.permute(0,2,1), s_2.permute(0,2,1), j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2
        else:
            return Ts.view(B,1,-1),T0s.view(B,1,-1), Tsi.view(B,1,-1),T0si.view(B,1,-1), T.view(B,1,-1), T0.view(B,1,-1), s_1.permute(0,2,1), s_2.permute(0,2,1)
        

    
    # def reinitialize_fc_j(self):
    #     for m in self.fc_j.modules():
    #         if isinstance(m, torch.nn.Linear):
    #             torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
    #             if m.bias is not None:
    #                 torch.nn.init.constant_(m.bias, 0.0)
    #         elif isinstance(m, torch.nn.BatchNorm1d):
    #             torch.nn.init.constant_(m.weight, 1.0)  # scale
    #             torch.nn.init.constant_(m.bias, 0.0)    # shift






class ResnetPointnet2(nn.Module):
    """PointNet-based encoder network with ResNet blocks.

    Args:
        c_dim (int): dimension of latent code c
        dim (int): input points dimension
        hidden_dim (int): hidden dimension of the network
    """

    def __init__(self, dim=3, hidden_dim=256,nmask=2):
        super().__init__()
       
      
        self.fc_pos = nn.Linear(dim, 2*hidden_dim)
        self.block_0 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_1 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_2 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_3 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.block_4 = ResnetBlockFC(2 * hidden_dim, hidden_dim)
        self.bn_0 = nn.BatchNorm1d(hidden_dim)
        self.bn_1 = nn.BatchNorm1d(hidden_dim)
        self.bn_2 = nn.BatchNorm1d(hidden_dim)
        self.bn_3 = nn.BatchNorm1d(hidden_dim)
        self.bn_4 = nn.BatchNorm1d(hidden_dim)
        self.pool = maxpool

        
        self.fc_delta = nn.Sequential(
            nn.Conv1d(hidden_dim, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 128, 1),
            )
        self.fc_delta_s= nn.Sequential(
            nn.Conv1d(128+3, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 3, 1),
            )
       
        self.fc_s = nn.Sequential(
            nn.Conv1d(hidden_dim*2, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 32, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, nmask, 1),
            )
        njoint = nmask-1
        self.fc_j = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.Linear(64, njoint*8),
            )
        '''
        self.sample_fc = nn.ModuleList()
        self.sample_bn = nn.ModuleList()
        for i in range(len(sample_dim)):
            self.sample_fc.append(nn.Linear(sample_dim[i]*12, hidden_dim))
            self.sample_bn.append(nn.BatchNorm1d(hidden_dim))
        
        trace_idx_ori, trace_idx_rot = sptk.get_relativeV_index()
        self.register_buffer("trace_idx_ori", torch.tensor(trace_idx_ori.swapaxes(0,1), dtype=torch.long))  # 12*60
        self.register_buffer("trace_idx_rot", torch.tensor(trace_idx_rot.swapaxes(0,1), dtype=torch.long))
        '''
    def forward(self, p1, p2, return_feat=False):
        B, N,D = p1.size()
        # if p2 is not None:
        net = torch.cat([p1,p2],dim=0)#torch.stack([p1,p2],dim=1)#B,2,3,N
        net = self.fc_pos(net)
        net = self.block_0(net)
        net = self.bn_0(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_1(net)
        net = self.bn_1(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_2(net)
        net = self.bn_2(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_3(net)
        net = self.bn_3(net.permute(0,2,1)).permute(0,2,1)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)
        net = self.block_4(net)
        net_out = self.bn_4(net.permute(0,2,1)).permute(0,2,1)
        # net = net_out.permute(0,2,1)#2B,D,N
        pool = self.pool(net_out.permute(0,2,1), dim=-1)#2B,D
        
        delta_w = self.fc_s(torch.cat([net_out.permute(0,2,1)[:B],pool[:B].unsqueeze(-1).repeat(1,1,N)],dim=1))
       
        # if p2 is not None:
        # delta_feat = net_out.permute(0,2,1)[:B] - pool[B:].unsqueeze(-1).repeat(B,1,1) #B,D,N
        delta_feat = self.fc_delta(net_out.permute(0,2,1))[:B] #B,D,N
        # import pdb;pdb.set_trace()
        delta_s = self.fc_delta_s(torch.cat([delta_feat[:B],p2.permute(0,2,1).repeat(B,1,1)],dim=1))
        delta_feat_pool=self.pool(delta_feat,dim=-1)
        joint_all=self.fc_j(delta_feat_pool)
        joint = joint_all[:B]
        joint_cano= joint_all[B:] #self.fc_j(self.pool(self.fc_delta(pool[B:].unsqueeze(-1).repeat(2,1,N)),dim=-1))[:1]
        if return_feat:
            return net_out[:B], pool[:B], pool[B:], delta_s.permute(0,2,1),delta_w.permute(0,2,1),joint,joint_cano
        else:
            return pool[:B]
        

def convert_to_joint(x, num_output=8, joint_type='r', return_joints=False):
    B = x.shape[0]
    rts = x.view(-1,num_output)  # bs B,x
    P = rts.shape[0]//B
    x = x.view(B, P, 8)  # [B, P, 8]

    pivot = x[:, :, :3]             # [B, P, 3] — joint pivot c
    direction = F.normalize(x[:, :, 3:6], dim=-1)  # [B, P, 3] — joint axis d
    # state_2d = F.normalize(x[:, :, 6:8], dim=-1)   # [B, P, 2] — (cosθ, sinθ)

    # Convert state to θ using atan2
    # theta = torch.atan2(state_2d[:, :, 1], state_2d[:, :, 0])  # [B, P]
    # theta = theta.unsqueeze(-1)  # [B, P, 1]
    theta = x[:, :, 6:8] # [B, P, 2]
    theta1 = x[:, :, 6:7]  # [B, P, 1]
    theta2 = x[:, :, 7:8]  # [B, P, 1]


    if joint_type == 'r':
        # Compute axis-angle: θ * d
        axis_angle1 = direction * theta1  # [B, P, 3]
        axis_angle_flat1 = axis_angle1.view(-1, 3)  # [B*P, 3]
        R1 = transforms.so3_exponential_map(axis_angle_flat1).view(B, P, 3, 3)  # [B, P, 3, 3]

        axis_angle2 = direction * theta2  # [B, P, 3]
        axis_angle_flat2 = axis_angle2.view(-1, 3)  # [B*P, 3]
        R2 = transforms.so3_exponential_map(axis_angle_flat2).view(B, P, 3, 3)  # [B, P, 3, 3]

        # Compose SE(3): T = R @ (X - pivot) + pivot
        pivot_expand = pivot.unsqueeze(-1)  # [B, P, 3, 1]
        I = torch.eye(3).to(x.device).view(1, 1, 3, 3)  # [1, 1, 3, 3]
        T = torch.zeros(B, P, 3, 4).to(x.device)        # [B, J, 3, 4]
        T[:, :, :, :3] = R1                              # rotation
        T[:, :, :, 3] = ((I - R1) @ pivot_expand).squeeze(-1)  # translation

        T2 = torch.zeros(B, P, 3, 4).to(x.device)        # [B, J, 3, 4]
        T2[:, :, :, :3] = R2                              # rotation
        T2[:, :, :, 3] = ((I - R2) @ pivot_expand).squeeze(-1)  # translation

        # T = torch.cat([T, T2], dim=1)  # [B, 2P, 3, 4]
        

    elif joint_type == 'p':
        translation1 = direction * theta1  # [B, P, 3]
        R = torch.eye(3).to(x.device).view(1, 1, 3, 3).repeat(B, P, 1, 1)  # identity rotation
        T = torch.zeros(B, P, 3, 4).to(x.device)
        T[:, :, :, :3] = R
        T[:, :, :, 3] = translation1  # [B, J, 3]

        translation2 = direction * theta2  # [B, P, 3]
        T2 = torch.zeros(B, P, 3, 4).to(x.device)
        T2[:, :, :, :3] = R
        T2[:, :, :, 3] = translation2  # [B, J, 3]
    T = T.reshape(T.shape[0], T.shape[1], -1)
    T2 = T2.reshape(T.shape[0], T.shape[1], -1)
    T = torch.cat([T, T2], dim=1)
    if return_joints:
        return T.view(B,1,-1), pivot, direction, theta
    else:
        return T.view(B,1,-1)
    
def convert_to_joint_v2(x, num_output=6, joint_type='r', return_joints=False):
    bs = x.shape[0]
    rts = x.view(-1,num_output)  # bs B,x
    B = rts.shape[0]//bs # (number of parts)
    # import pdb;pdb.set_trace()
    tmat= rts[:,0:3] *0.1

    # if self.use_quat:
    #     rquat=rts[:,3:7]
    #     rquat=F.normalize(rquat,2,-1)
    #     rmat=transforms.quaternion_to_matrix(rquat) 
    # else:
    rot=rts[:,3:6]
    rmat = transforms.so3_exponential_map(rot)
        
    rmat = rmat.view(-1,9) 
    # import pdb;pdb.set_trace()
    rts = torch.cat([rmat,tmat],-1)
    rts = rts.view(bs,1,-1)
    if return_joints:
        return rts, rmat, tmat, torch.zeros_like(tmat)
    else:
        return rts
    
class DeformKeypoint(nn.Module):
    def __init__(self, opt):
        super(DeformKeypoint, self).__init__()
        self.opt = opt

    def forward(self, deform_w, keypoint_source, keypoint_target):
        # deform_w    bs x nofP x 12
        # keypoint_source: bs x 12 x 3
        # keypoint_target: bs x 12 x 3
        # return bs x nofP x 3    displacement of every point
        # source_point + displacement = target_point
        displacement = keypoint_target - keypoint_source  # displacement  bs x nofP x 3
        dis_per_point = (deform_w @ displacement)  # bs x nofP x 3
        return dis_per_point


class KeypointExaction(nn.Module):
    def __init__(self, opt):
        super(KeypointExaction, self).__init__()
        self.opt = opt
        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(opt.cross_keypoint_pred_dim_input, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3 * opt.cross_seg_class),
        )

    def forward(self, invariant_embedding):
        #  bs x c_dim  ===>  bs x 3 x keypoints
        bs = invariant_embedding.shape[0]
        keypoints = self.keypoint_extraction_block(invariant_embedding)
        keypoints = keypoints.contiguous().view(bs, 3, -1).permute(0, 2, 1)
        return keypoints

class KeypointExactionV2(nn.Module):
    def __init__(self, opt):
        super(KeypointExactionV2, self).__init__()
        self.opt = opt
        in_dim= opt.base_encoder_nlatent * 2
        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3 * opt.cross_seg_class),
        )
        

    def forward(self, inv_feature, pc_f_p):
        #  bs x c_dim  ===>  bs x 3 x keypoints
        bs, nofp = pc_f_p.shape[0], pc_f_p.shape[1]
        inv_feature_expand = inv_feature.unsqueeze(1).repeat(1, nofp, 1)
        combined_f = torch.cat([inv_feature_expand, pc_f_p], dim=-1)
        keypoints = self.keypoint_extraction_block(combined_f)
        keypoints = keypoints.contiguous().view(bs,nofp,3,-1).permute(0,1,3,2)
        keypoints = torch.mean(keypoints,dim = 1)
        #keypoints = keypoints.contiguous().view(bs, 3, -1).permute(0, 2, 1)
        return keypoints    




class JointNet(nn.Module):
    """PointNet-based encoder network with ResNet blocks.

    Args:
        c_dim (int): dimension of latent code c
        dim (int): input points dimension
        hidden_dim (int): hidden dimension of the network
    """

    def __init__(self, nmask, njoint, dim=3, hidden_dim=256, shape_prior= None, rotation_range=180, joint_type='r'):
        super().__init__()
        # self.opt = opt
        # in_dim= opt.base_encoder_nlatent * 2

        self.nmask = nmask
        self.njoint = njoint
        self.joint_type = joint_type
        self.rotation_range = rotation_range / 180 * torch.pi

        self.num_output = 8

        
        self.fc_j = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.njoint*8),
        )
        
        # self.pool_f = AttentionPool(hidden_dim, heads=4)

        for m in self.fc_j.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.constant_(m.weight, 1.0)  # scale
                torch.nn.init.constant_(m.bias, 0.0)    # shift

        self.joint_base = nn.Parameter(torch.zeros(self.njoint, 3))
        self.drct_base = nn.Parameter(torch.ones((self.njoint,3)) / (3**0.5))

        if shape_prior is not None:
            from pytorch3d.ops import sample_farthest_points
            # pc: [B, N, 3]
            fps_joints, _ = sample_farthest_points(shape_prior.unsqueeze(0), K=self.njoint)  # [B, K, 3]
            self.joint_base = nn.Parameter(fps_joints.squeeze(0))
            # import pdb;pdb.set_trace()
        '''
        self.sample_fc = nn.ModuleList()
        self.sample_bn = nn.ModuleList()
        for i in range(len(sample_dim)):
            self.sample_fc.append(nn.Linear(sample_dim[i]*12, hidden_dim))
            self.sample_bn.append(nn.BatchNorm1d(hidden_dim))
        
        trace_idx_ori, trace_idx_rot = sptk.get_relativeV_index()
        self.register_buffer("trace_idx_ori", torch.tensor(trace_idx_ori.swapaxes(0,1), dtype=torch.long))  # 12*60
        self.register_buffer("trace_idx_rot", torch.tensor(trace_idx_rot.swapaxes(0,1), dtype=torch.long))
        '''
    def forward(self, p1_f,p1_f_p, p2_f, p2_f_p, return_joints=False, pc_joint_gt=None):
        B, N, D = p1_f_p.size()
        P = self.njoint
    
        inv_feature_expand1= p1_f.unsqueeze(1).repeat(1, N, 1)
        inv_feature_expand2= p2_f.unsqueeze(1).repeat(1, N, 1)
        p1 = torch.cat([inv_feature_expand1, p1_f_p], dim=-1)
        p2 = torch.cat([inv_feature_expand2, p2_f_p], dim=-1)
        p = torch.cat([p1,p2],dim=0)#B*2,N,D
        # import pdb; pdb.set_trace()
        joints = self.fc_j(p)
        
        keypoints = joints.contiguous().view(B*2,N,self.num_output,-1).permute(0,1,3,2)
        x = torch.mean(keypoints,dim = 1) # #2B,P,8


        j_coor = self.joint_base.unsqueeze(0) + x[:, :, :3]             # [B, P, 3] — joint pivot c
        j_drct = F.normalize(x[:, :, 3:6]+ self.drct_base.unsqueeze(0), dim=-1)  # [B, P, 3] — joint axis d
        j_angl = self.rotation_range * (torch.sigmoid(x[:, :, 6:8]) - 0.5)#2B,J,2

        j_coor = j_coor.reshape(-1,2,P,3)
        j_drct = j_drct.reshape(-1,2,P,3)
        j_angl = j_angl.reshape(-1,2,P,2)
        j_coor_1 = j_coor[:,0] # B,J,3
        j_coor_2 = j_coor[:,1]
        j_drct_1 = j_drct[:,0] # B,J,3
        j_drct_2 = j_drct[:,1]
        j_angl_1 = j_angl[:,0]  # B,J,2
        j_angl_2 = j_angl[:,1] 

        # import pdb;pdb.set_trace()
        if pc_joint_gt is not None:
            j_coor_1[0,...] = pc_joint_gt[0,...,:3]
            j_drct_1[0,...] = pc_joint_gt[0,...,3:]


        res_drct_1s = drct_rotation(j_drct_1, j_drct_1)#B,J,3,3.  R1
        res_angl_1s = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1s = j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only

        res_drct_1 = drct_rotation(j_drct_1, j_drct_2)#B,J,3,3.  R1
        res_angl_1 = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1 = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only

        res_drct_2 = drct_rotation(j_drct_2, j_drct_1)#B,J,3,3
        res_angl_2 = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2 = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only


        res_drct_2s = drct_rotation(j_drct_2, j_drct_2)#B,J,3,3
        res_angl_2s = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2s = j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only


        if self.joint_type == 'r':
            R = res_angl_1 @ res_drct_1.unsqueeze(2) #B,J,2,3,3 For r joint only
            t = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]
            
            Rs = res_angl_1s @ res_drct_1s.unsqueeze(2)
            ts = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            Rsi = Rs.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            tsi = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            R0 = res_angl_2 @ res_drct_2.unsqueeze(2) #B,J,2,3,3 For r joint only
            t0 = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) - R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]
            
            R0s = res_angl_2s @ res_drct_2s.unsqueeze(2)
            t0s = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)

            R0si = R0s.permute(0,1,2,4,3).contiguous() #res_angl_2si @ res_drct_2s.unsqueeze(2)
            t0si = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)

            # Ri = res_angl_1 #B,J,2,3,3 For r joint only
            # ti = torch.zeros_like(t).to(Ri)  # [B, J, 2, 3, 1]

            # Ri0 = res_angl_2 #B,J,2,3,3 For r joint only
            # ti0 = torch.zeros_like(t).to(Ri0)  # [B, J, 2, 3, 1]


        elif self.joint_type == 'p':
            I = torch.eye(3).to(res_drct_1)
            R = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # 
            t =  res_trans_1.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)# [B, J, 2, 3, 1]
            
            R0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # identity rotation
            t0 =  res_trans_2.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
            # Ri = I.expand(B//2, P, 2, 3, 3)
            # ti = res_trans_1.unsqueeze(-1) 

            # Ri0 = I.unsqueeze(0).repeat(B*P,1,1).reshape(-1,P,2,3,3)
            # ti0 = res_trans_2.unsqueeze(-1) 


        T = torch.cat([R, t], dim=-1)               #torch.cat([R.view(B//2,1,-1), t.view(B//2,1,-1)], dim=-1) #torch.cat([R, t], dim=-1)                           # [B, J, 2, 3, 4]
        T0 = torch.cat([R0, t0], dim=-1)  #torch.cat([R0.view(B//2,1,-1), t0.view(B//2,1,-1)], dim=-1) #torch.cat([R0, t0], dim=-1) 

        Ts = torch.cat([Rs, ts], dim=-1)        #torch.cat([Rs.view(B//2,1,-1), ts.view(B//2,1,-1)], dim=-1)#                   # [B, J, 2, 3, 4]
        T0s = torch.cat([R0s, t0s], dim=-1)  #torch.cat([R0s.view(B//2,1,-1), t0s.view(B//2,1,-1)], dim=-1) #torch.cat([R0s, t0s], dim=-1) 

        # import pdb;pdb.set_trace()
        Tsi = torch.cat([Rsi, tsi], dim=-1)  #torch.cat([Rsi.view(B//2,1,-1), tsi.view(B//2,1,-1)], dim=-1) #                          # [B, J, 2, 3, 4]
        T0si = torch.cat([R0si, t0si], dim=-1)  #torch.cat([R0si.view(B//2,1,-1), t0si.view(B//2,1,-1)], dim=-1) # 

        if return_joints:
            return Ts.view(B,1,-1),T0s.view(B,1,-1), Tsi.view(B,1,-1),T0si.view(B,1,-1), T.view(B,1,-1), T0.view(B,1,-1), j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2
        else:
            return Ts.view(B,1,-1),T0s.view(B,1,-1), Tsi.view(B,1,-1),T0si.view(B,1,-1), T.view(B,1,-1), T0.view(B,1,-1)#, s_1.permute(0,2,1), s_2.permute(0,2,1)
        


class KeypointExactionV3(nn.Module):
    def __init__(self, opt):
        super(KeypointExactionV3, self).__init__()
        self.opt = opt
        in_dim= opt.base_encoder_nlatent * 2
        self.keypoint_extraction_block = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 10 * opt.cross_seg_class),
        )
        # self.scale = nn.Parameter(torch.zeros(opt.cross_seg_class, 3))
        # self.orient = nn.Parameter(torch.Tensor([[1,0,0,0]]).repeat(opt.cross_seg_class,1))

    def forward(self, inv_feature, pc_f_p):
        #  bs x c_dim  ===>  bs x 3 x keypoints
        bs, nofp = pc_f_p.shape[0], pc_f_p.shape[1]
        inv_feature_expand = inv_feature.unsqueeze(1).repeat(1, nofp, 1)
        combined_f = torch.cat([inv_feature_expand, pc_f_p], dim=-1)
        keypoints = self.keypoint_extraction_block(combined_f)
        # import pdb;pdb.set_trace()
        keypoints = keypoints.contiguous().view(bs,nofp,10,-1).permute(0,1,3,2)
        keypoints = torch.mean(keypoints,dim = 1)
        # import pdb;pdb.set_trace()
        keypoints = keypoints*torch.norm(inv_feature, dim=-1, keepdim=True).unsqueeze(-1)
        # bones = torch.cat([keypoints_center, self.orient, self.scale],-1)
        keypoints_center = keypoints.contiguous().view(bs, 10, -1).permute(0, 2, 1)
        return keypoints_center


class RTHead(DeltaSkinningWeights):
    """
    modify the output to be rigid transforms
    """
    def __init__(self, use_quat, **kwargs):
        super(RTHead, self).__init__(**kwargs)
        # use quaternion when estimating full rotation
        # use exponential map when estimating delta rotation
        self.use_quat=use_quat
        if self.use_quat: self.num_output=7
        else: self.num_output=6

        # for m in self.modules():
        #     if isinstance(m, nn.Linear):
        #         if hasattr(m.bias,'data'):
        #             m.bias.data.zero_()
        # in_dim= 128 #opt.cross_seg_class
        # self.linear_block = nn.Sequential(
        #     nn.Linear(in_dim, 512),
        #     nn.ReLU(inplace=True),
        #     # nn.Linear(512, 512),
        #     # nn.ReLU(inplace=True),
        #     nn.Linear(512, 256),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(256, out_channels),
        # )

    def forward(self, input1,input2=None):
        # output: NxBx(9 rotation + 3 translation)
        # x = self.linear_block(x)
        x = super(RTHead, self).forward(input1,input2)
        # import pdb;pdb.set_trace()
        bs = x.shape[0]
        rts = x.view(-1,self.num_output)  # bs B,x
        B = rts.shape[0]//bs # (number of parts)
        # import pdb;pdb.set_trace()
        tmat= rts[:,0:3] *0.1

        if self.use_quat:
            rquat=rts[:,3:7]
            rquat=F.normalize(rquat,2,-1)
            rmat=transforms.quaternion_to_matrix(rquat) 
        else:
            rot=rts[:,3:6]
            rmat = transforms.so3_exponential_map(rot)
            
        rmat = rmat.view(-1,9) 
        # import pdb;pdb.set_trace()
        rts = torch.cat([rmat,tmat],-1)
        rts = rts.view(bs,1,-1)

        return rts




class RTHead_joint(DeltaSkinningWeights_new):
    """
    modify the output to be rigid transforms
    """
    def __init__(self, use_quat, joint_type, **kwargs):
        super(RTHead_joint, self).__init__(**kwargs)
        # use quaternion when estimating full rotation
        # use exponential map when estimating delta rotation
        self.use_quat=use_quat
        if self.use_quat: self.num_output=8
        else: self.num_output=8
        self.joint_type =joint_type

    def forward(self, input1, return_joints=False):
        # output: NxBx(9 rotation + 3 translation)
        x = super(RTHead_joint, self).forward(input1)
        B = x.shape[0]
        rts = x.view(-1,self.num_output)  # bs B,x
        P = rts.shape[0]//B
        x = x.view(B, P, 8)  # [B, P, 8]

        pivot = x[:, :, :3]             # [B, P, 3] — joint pivot c
        direction = F.normalize(x[:, :, 3:6], dim=-1)  # [B, P, 3] — joint axis d
        # state_2d = F.normalize(x[:, :, 6:8], dim=-1)   # [B, P, 2] — (cosθ, sinθ)

        # Convert state to θ using atan2
        # theta = torch.atan2(state_2d[:, :, 1], state_2d[:, :, 0])  # [B, P]
        # theta = theta.unsqueeze(-1)  # [B, P, 1]
        theta = x[:, :, 6:8] # [B, P, 2]
        theta1 = x[:, :, 6:7]  # [B, P, 1]
        theta2 = x[:, :, 7:8]  # [B, P, 1]


        if self.joint_type == 'r':
            # Compute axis-angle: θ * d
            axis_angle1 = direction * theta1  # [B, P, 3]
            axis_angle_flat1 = axis_angle1.view(-1, 3)  # [B*P, 3]
            R1 = transforms.so3_exponential_map(axis_angle_flat1).view(B, P, 3, 3)  # [B, P, 3, 3]

            axis_angle2 = direction * theta2  # [B, P, 3]
            axis_angle_flat2 = axis_angle2.view(-1, 3)  # [B*P, 3]
            R2 = transforms.so3_exponential_map(axis_angle_flat2).view(B, P, 3, 3)  # [B, P, 3, 3]

            # Compose SE(3): T = R @ (X - pivot) + pivot
            pivot_expand = pivot.unsqueeze(-1)  # [B, P, 3, 1]
            I = torch.eye(3).to(x.device).view(1, 1, 3, 3)  # [1, 1, 3, 3]
            T = torch.zeros(B, P, 3, 4).to(x.device)        # [B, J, 3, 4]
            T[:, :, :, :3] = R1                              # rotation
            T[:, :, :, 3] = ((I - R1) @ pivot_expand).squeeze(-1)  # translation

            T2 = torch.zeros(B, P, 3, 4).to(x.device)        # [B, J, 3, 4]
            T2[:, :, :, :3] = R2                              # rotation
            T2[:, :, :, 3] = ((I - R2) @ pivot_expand).squeeze(-1)  # translation

            # T = torch.cat([T, T2], dim=1)  # [B, 2P, 3, 4]
           

        elif self.joint_type == 'p':
            translation1 = direction * theta1  # [B, P, 3]
            R = torch.eye(3).to(x.device).view(1, 1, 3, 3).repeat(B, P, 1, 1)  # identity rotation
            T = torch.zeros(B, P, 3, 4).to(x.device)
            T[:, :, :, :3] = R
            T[:, :, :, 3] = translation1  # [B, J, 3]

            translation2 = direction * theta2  # [B, P, 3]
            T2 = torch.zeros(B, P, 3, 4).to(x.device)
            T2[:, :, :, :3] = R
            T2[:, :, :, 3] = translation2  # [B, J, 3]
        T = T.reshape(T.shape[0], T.shape[1], -1)
        T2 = T2.reshape(T.shape[0], T.shape[1], -1)
        T = torch.cat([T, T2], dim=1)
      
        if return_joints:
            return T.view(B,1,-1), pivot, direction, theta
        else:
            return T.view(B,1,-1)


from SPConvNets.utils.lietorch import ExpSO3, drct_rotation, slerp



class RTHead_joint_relative(DeltaSkinningWeights_new):
    """
    modify the output to be rigid transforms
    """
    def __init__(self,  joint_type='r', **kwargs):
        super(RTHead_joint_relative, self).__init__(**kwargs)
        # use quaternion when estimating full rotation
        # use exponential map when estimating delta rotation
        self.num_output=8
        self.joint_type =joint_type
        self.rotation_range =120

    def forward(self, input1, return_joints=False,pc_joint_gt=None):
        # output: NxBx(9 rotation + 3 translation)
        x = super(RTHead_joint_relative, self).forward(input1)
        B = x.shape[0]
        B_h = B//2
        rts = x.view(-1,self.num_output)  # bs B,x
        P = rts.shape[0]//B
        x = x.view(B, P, 8)  # [B, P, 8]

        j_coor = x[:, :, :3]             # [B, P, 3] — joint pivot c
        j_drct = F.normalize(x[:, :, 3:6], dim=-1)  # [B, P, 3] — joint axis d
        j_angl = self.rotation_range * (torch.sigmoid(x[:, :, 6:8]) - 0.5)#2B,J,2


        j_coor = j_coor.reshape(-1,2,P,3)
        j_drct = j_drct.reshape(-1,2,P,3)
        j_angl = j_angl.reshape(-1,2,P,2)
        j_coor_1 = j_coor[:,0] # B,J,3
        j_coor_2 = j_coor[:,1]
        j_drct_1 = j_drct[:,0] # B,J,3
        j_drct_2 = j_drct[:,1]
        j_angl_1 = j_angl[:,0]  # B,J,2
        j_angl_2 = j_angl[:,1] 

        # import pdb;pdb.set_trace()
        if pc_joint_gt is not None:
            j_coor_1[0,...] = pc_joint_gt[0,...,:3]
            j_drct_1[0,...] = pc_joint_gt[0,...,3:]


        res_drct_1s = drct_rotation(j_drct_1, j_drct_1)#B,J,3,3.  R1
        res_angl_1s = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1s = j_drct_1.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only
        # res_angl_1si = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1))
        # res_trans_1si = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)
        


        res_drct_1 = drct_rotation(j_drct_1, j_drct_2)#B,J,3,3.  R1
        res_angl_1 = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
        res_trans_1 = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only

        res_drct_2 = drct_rotation(j_drct_2, j_drct_1)#B,J,3,3
        res_angl_2 = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2 = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only


        res_drct_2s = drct_rotation(j_drct_2, j_drct_2)#B,J,3,3
        res_angl_2s = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        res_trans_2s = j_drct_2.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only
      
        # res_angl_2si = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
        # res_trans_2si = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only



        if self.joint_type == 'r':
            R = res_angl_1 @ res_drct_1.unsqueeze(2) #B,J,2,3,3 For r joint only
            t = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) #- R @ j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]
            
            Rs = res_angl_1s @ res_drct_1s.unsqueeze(2)
            ts = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            Rsi = Rs.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            tsi = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

            R0 = res_angl_2 @ res_drct_2.unsqueeze(2) #B,J,2,3,3 For r joint only
            t0 = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) #- R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]
            
            R0s = res_angl_2s @ res_drct_2s.unsqueeze(2)
            t0s = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)

            R0si = R0s.permute(0,1,2,4,3).contiguous() #res_angl_2si @ res_drct_2s.unsqueeze(2)
            t0si = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1)

            # Ri = res_angl_1 #B,J,2,3,3 For r joint only
            # ti = torch.zeros_like(t).to(Ri)  # [B, J, 2, 3, 1]

            # Ri0 = res_angl_2 #B,J,2,3,3 For r joint only
            # ti0 = torch.zeros_like(t).to(Ri0)  # [B, J, 2, 3, 1]

        elif self.joint_type == 'p':
            I = torch.eye(3).to(res_drct_1)
            R = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # 
            t =  res_trans_1.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)# [B, J, 2, 3, 1]
            
            Rs = res_drct_1s.unsqueeze(2).repeat(1, 1, 2, 1, 1) 
            ts = res_trans_1s.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]

            Rsi = Rs.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            tsi =  j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) - Rsi.matmul(res_trans_1s.unsqueeze(-1))# [B, J, 2, 3, 1]

            R0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # identity rotation
            t0 =  res_trans_2.unsqueeze(-1) + j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
            R0s = res_drct_2s.unsqueeze(2).repeat(1, 1, 2, 1, 1) 
            t0s = res_trans_2s.unsqueeze(-1) + j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]

            R0si = R0s.permute(0,1,2,4,3).contiguous() #res_angl_1si @ res_drct_1s.unsqueeze(2)
            t0si =  j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) - R0si.matmul(res_trans_2s.unsqueeze(-1))# [B, J, 2, 3, 1]

            # Ri = I.expand(B//2, P, 2, 3, 3)
            # ti = res_trans_1.unsqueeze(-1) 

            # Ri0 = I.unsqueeze(0).repeat(B*P,1,1).reshape(-1,P,2,3,3)
            # ti0 = res_trans_2.unsqueeze(-1) 


        # Rr = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1) # rest pose code in observed space
        # tr = j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

        # Rr0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # rest pose code in canonical space
        # tr0 = j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

        T = torch.cat([R, t], dim=-1)               #torch.cat([R.view(B//2,1,-1), t.view(B//2,1,-1)], dim=-1) #torch.cat([R, t], dim=-1)                           # [B, J, 2, 3, 4]
        T0 = torch.cat([R0, t0], dim=-1)  #torch.cat([R0.view(B//2,1,-1), t0.view(B//2,1,-1)], dim=-1) #torch.cat([R0, t0], dim=-1) 

        Ts = torch.cat([Rs, ts], dim=-1)        #torch.cat([Rs.view(B//2,1,-1), ts.view(B//2,1,-1)], dim=-1)#                   # [B, J, 2, 3, 4]
        T0s = torch.cat([R0s, t0s], dim=-1)  #torch.cat([R0s.view(B//2,1,-1), t0s.view(B//2,1,-1)], dim=-1) #torch.cat([R0s, t0s], dim=-1) 

        # import pdb;pdb.set_trace()
        Tsi = torch.cat([Rsi, tsi], dim=-1)  #torch.cat([Rsi.view(B//2,1,-1), tsi.view(B//2,1,-1)], dim=-1) #                          # [B, J, 2, 3, 4]
        T0si = torch.cat([R0si, t0si], dim=-1)  #torch.cat([R0si.view(B//2,1,-1), t0si.view(B//2,1,-1)], dim=-1) # 


        # Tr = torch.cat([Rr, tr], dim=-1)    #torch.cat([Rr.view(B//2,1,-1), tr.view(B//2,1,-1)], dim=-1) #torch.cat([Rr, tr], dim=-1)                           # [B, J, 2, 3, 4]
        # Tr0 = torch.cat([Rr0, tr0], dim=-1) #torch.cat([Rr0.view(B//2,1,-1), tr0.view(B//2,1,-1)], dim=-1) # torch.cat([Rr0, tr0], dim=-1)

        # Ti = torch.cat([Ri, ti], dim=-1)    #torch.cat([Ri.view(B//2,1,-1), ti.view(B//2,1,-1)], dim=-1) # #torch.cat([Ri, ti], dim=-1)                           # [B, J, 2, 3, 4]
        # Ti0 = torch.cat([Ri0, ti0], dim=-1)  #torch.cat([Ri0.view(B//2,1,-1), ti0.view(B//2,1,-1)], dim=-1) #  #torch.cat([Ri0, ti0], dim=-1) 

        if return_joints:
            return Ts.view(B//2,1,-1),T0s.view(B//2,1,-1), Tsi.view(B//2,1,-1),T0si.view(B//2,1,-1), T.view(B//2,1,-1), T0.view(B//2,1,-1), j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2
        else:
            return Ts.view(B//2,1,-1),T0s.view(B//2,1,-1), Tsi.view(B//2,1,-1),T0si.view(B//2,1,-1), T.view(B//2,1,-1), T0.view(B//2,1,-1)


# class RTHead_joint_relative(DeltaSkinningWeights_new):
#     """
#     modify the output to be rigid transforms
#     """
#     def __init__(self,  joint_type='r', **kwargs):
#         super(RTHead_joint_relative, self).__init__(**kwargs)
#         # use quaternion when estimating full rotation
#         # use exponential map when estimating delta rotation
#         self.num_output=8
#         self.joint_type =joint_type
#         self.rotation_range =120

#     def forward(self, input1, return_joints=False):
#         # output: NxBx(9 rotation + 3 translation)
#         x = super(RTHead_joint_relative, self).forward(input1)
#         B = x.shape[0]
#         rts = x.view(-1,self.num_output)  # bs B,x
#         P = rts.shape[0]//B
#         x = x.view(B, P, 8)  # [B, P, 8]

#         j_coor = x[:, :, :3]             # [B, P, 3] — joint pivot c
#         j_drct = F.normalize(x[:, :, 3:6], dim=-1)  # [B, P, 3] — joint axis d
#         j_angl = self.rotation_range * (torch.sigmoid(x[:, :, 6:8]) - 0.5)#2B,J,2


#         j_coor = j_coor.reshape(-1,2,P,3)
#         j_drct = j_drct.reshape(-1,2,P,3)
#         j_angl = j_angl.reshape(-1,2,P,2)
#         j_coor_1 = j_coor[:,0] # B,J,3
#         j_coor_2 = j_coor[:,1]
#         j_drct_1 = j_drct[:,0] # B,J,3
#         j_drct_2 = j_drct[:,1]
#         j_angl_1 = j_angl[:,0] # B,J,2
#         j_angl_2 = j_angl[:,1]

#         res_drct_1 = drct_rotation(j_drct_1, j_drct_2)#B,J,3,3.  R1
#         res_angl_1 = ExpSO3(j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only. R2
#         res_trans_1 = j_drct_2.unsqueeze(2) * (j_angl_2 - j_angl_1).unsqueeze(-1)#B,J,2,3 For p joint only
#         res_drct_2 = drct_rotation(j_drct_2, j_drct_1)#B,J,3,3
#         res_angl_2 = ExpSO3(j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3
#         res_trans_2 = j_drct_1.unsqueeze(2) * (j_angl_1 - j_angl_2).unsqueeze(-1)#B,J,2,3 For p joint only

#         if self.joint_type == 'r':
#             R = res_angl_1 @ res_drct_1.unsqueeze(2) #B,J,2,3,3 For r joint only
#             # I = torch.eye(3).to(R)
#             t = (j_coor_2.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) - R @ j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

#             R0 = res_angl_2 @ res_drct_2.unsqueeze(2) #B,J,2,3,3 For r joint only
#             # I = torch.eye(3).to(R0)
#             t0 = (j_coor_1.unsqueeze(2).unsqueeze(-1)).repeat(1, 1, 2, 1, 1) - R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

#             Ri = res_angl_1 #B,J,2,3,3 For r joint only
#             ti = j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]

#             Ri0 = res_angl_2 #B,J,2,3,3 For r joint only
#             ti0 = j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)  # [B, J, 2, 3, 1]


#         elif self.joint_type == 'p':

#             R = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # 
#             t = - R @ j_coor_1.unsqueeze(2).unsqueeze(-1) + res_trans_1.unsqueeze(-1) +  j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
#             R0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # identity rotation
#             t0 = - R0 @ j_coor_2.unsqueeze(2).unsqueeze(-1) + res_trans_2.unsqueeze(-1) +  j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) # [B, J, 2, 3, 1]
            
#             I = torch.eye(3).to(R)
#             Ri = I.unsqueeze(0).repeat(B*P,1,1).reshape(-1,P,2,3,3)
#             ti = res_trans_1.unsqueeze(-1) +  j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) 

#             Ri0 = I.unsqueeze(0).repeat(B*P,1,1).reshape(-1,P,2,3,3)
#             ti0 = res_trans_2.unsqueeze(-1) +  j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1) 


#         Rr = res_drct_1.unsqueeze(2).repeat(1, 1, 2, 1, 1) # rest pose code in observed space
#         tr = -j_coor_1.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

#         Rr0 = res_drct_2.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # rest pose code in canonical space
#         tr0 = -j_coor_2.unsqueeze(2).unsqueeze(-1).repeat(1, 1, 2, 1, 1)

#         # if self.joint_type == 'r':
#         #     R = ExpSO3(j_drct.unsqueeze(2) * j_angl.unsqueeze(-1)) #B,J,2,3 --> B,J,2,3,3 For r joint only
#         #     I = torch.eye(3).to(R)
#         #     t = (I - R) @ (j_coor.unsqueeze(2).unsqueeze(-1))            # [B, J, 2, 3, 1]

#         # elif self.joint_type == 'p':
#         #     R = torch.eye(3).to(x.device).view(1, 1, 1, 3, 3).repeat(B, P, 2, 1, 1)  # identity rotation
#         #     t =  (j_angl.unsqueeze(-1) * j_drct.unsqueeze(2)).unsqueeze(-1)         # [B, J, 2, 3, 1]
        
#         T = torch.cat([R, t], dim=-1)                           # [B, J, 2, 3, 4]
#         T0 = torch.cat([R0, t0], dim=-1) 

#         Tr = torch.cat([Rr, tr], dim=-1)                           # [B, J, 2, 3, 4]
#         Tr0 = torch.cat([Rr0, tr0], dim=-1)

#         Ti = torch.cat([Ri, ti], dim=-1)                           # [B, J, 2, 3, 4]
#         Ti0 = torch.cat([Ri0, ti0], dim=-1) 

#         if return_joints:
#             return T.view(B//2,1,-1),T0.view(B//2,1,-1), Tr.view(B//2,1,-1),Tr0.view(B//2,1,-1), Ti.view(B//2,1,-1), Ti0.view(B//2,1,-1), j_coor_1, j_drct_1, j_angl_1, j_coor_2, j_drct_2, j_angl_2
#         else:
#             return T.view(B//2,1,-1),T0.view(B//2,1,-1), Tr.view(B//2,1,-1),Tr0.view(B//2,1,-1), Ti.view(B//2,1,-1), Ti0.view(B//2,1,-1)


from SPConvNets.models.vnn.vn_layers import *



class RTHead1(nn.Module):
    """
    modify the output to be rigid transforms
    """
    def __init__(self, in_channels,out_channels,use_quat, **kwargs):
        super(RTHead1, self).__init__(**kwargs)
        # use quaternion when estimating full rotation
        # use exponential map when estimating delta rotation
        self.use_quat=use_quat
        if self.use_quat: self.num_output=7
        else: self.num_output=6

        self.linear1 = VNLinearLeakyReLU(in_channels, in_channels, dim=4, negative_slope=0.0)
        self.linear2 = VNLinearLeakyReLU(in_channels, in_channels // 2, dim=4, negative_slope=0.0)
        self.linear3 = VNLinearLeakyReLU(in_channels // 2, in_channels // 2, dim=4, negative_slope=0.0)
        self.linearR = VNLinear(in_channels // 2, out_channels)
        self.num_parts= int(out_channels/2)

    def forward(self, inv_feature):
        # output: NxBx(9 rotation + 3 translation)
        bs= inv_feature.shape[0]
        # import pdb;pdb.set_trace()
        x = self.linear1(inv_feature)
        x = self.linear2(x)
        x = self.linear3(x) # (16,64,3,1024)
        R = self.linearR(x) # (16,out_channels,3,1024)
        rot_mat = torch.mean(R, dim=-1) #(16,out_channels,3)

        rts = rot_mat.view(bs,1,-1)
        return rts



class RTHead2(nn.Module):
    """
    modify the output to be rigid transforms
    """
    def __init__(self, in_channels,out_channels,use_quat, **kwargs):
        super(RTHead2, self).__init__(**kwargs)
        # use quaternion when estimating full rotation
        # use exponential map when estimating delta rotation
        self.use_quat=use_quat
        if self.use_quat: self.num_output=7
        else: self.num_output=6

        self.linear_block = nn.Sequential(
            nn.Linear(in_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.Linear(128, out_channels),
            )
        self.linear1 = VNLinearLeakyReLU(in_channels, in_channels, dim=4, negative_slope=0.0)
        self.linear2 = VNLinearLeakyReLU(in_channels, in_channels // 2, dim=4, negative_slope=0.0)
        self.linear3 = VNLinearLeakyReLU(in_channels // 2, in_channels // 2, dim=4, negative_slope=0.0)
        self.linearR = VNLinear(in_channels // 2, out_channels)
        self.num_parts= int(out_channels/2)

    def forward(self, inv_feature):
        # output: NxBx(9 rotation + 3 translation)
        bs= inv_feature.shape[0]
        x = self.linear1(inv_feature)
        x = self.linear2(x)
        x = self.linear3(x) # (16,64,3,1024)
        R = self.linearR(x) # (16,out_channels,3,1024)
        rot_mat = torch.mean(R, dim=-1) #(16,out_channels,3)
        # import pdb;pdb.set_trace()
        # rts = rot_mat.view(bs,self.num_parts,-1)
        rts = rot_mat.view(bs*self.num_parts,-1)
        # tmat= (rts[:,:,0:3] *0.1).view(bs*self.num_parts,-1)

        # rts = rot_mat.view(bs,1,-1)
        # import pdb;pdb.set_trace()
        # rts = x.view(-1, self.num_output)  # bs B,x

        tmat= rts[:,0:3] *0.1

        if self.use_quat:
            rquat=rts[:,3:7]
            rquat=F.normalize(rquat,2,-1)
            rmat=transforms.quaternion_to_matrix(rquat) 
        else:
            rot=rts[:,3:6]
            rmat = transforms.so3_exponential_map(rot)
        rmat = rmat.view(-1,9)

        rts = torch.cat([rmat,tmat],-1)
        rts = rts.view(bs,1,-1)
        return rts


class Encoder(nn.Module):
    """
    adapted from https://github.com/shubhtuls/factored3d/blob/master/nnutils/net_blocks.py
    Current:
    Resnet with 4 blocks (x32 spatial dim reduction)
    Another conv with stride 2 (x64)
    This is sent to 2 fc layers with final output nz_feat.
    """

    def __init__(self, input_shape, in_channels=3,out_channels=128, batch_norm=True):
        super(Encoder, self).__init__()
        self.resnet_conv = ResNetConv(in_channels=in_channels)
        self.conv1 = conv2d(batch_norm, 512, 128, stride=1, kernel_size=3)
        #net_init(self.conv1)

    def forward(self, img):
        feat = self.resnet_conv.forward(img) # 512,4,4
        feat = self.conv1(feat) # 128,4,4
        feat = F.max_pool2d(feat, 4, 4)
        feat = feat.view(img.size(0), -1)
        return feat



class RTExplicit(nn.Module):
    """
    index rigid transforms from a dictionary
    """
    def __init__(self, max_t, delta=False, rand=True):
        super(RTExplicit, self).__init__()
        self.max_t = max_t
        self.delta = delta

        # initialize rotation
        trans = torch.zeros(max_t, 3)
        if delta:
            rot = torch.zeros(max_t, 3) 
        else:
            if rand:
                rot = torch.rand(max_t, 4) * 2 - 1
            else:
                rot = torch.zeros(max_t, 4)
                rot[:,0] = 1
        se3 = torch.cat([trans, rot],-1)

        self.se3 = nn.Parameter(se3)
        self.num_output = se3.shape[-1]


    def forward(self, x):
        # output: NxBx(9 rotation + 3 translation)
        bs = x.shape[0]
        x = self.se3[x] # bs B,x
        rts = x.view(-1,self.num_output)
        B = rts.shape[0]//bs
        
        tmat= rts[:,0:3] *0.1

        if self.delta:
            rot=rts[:,3:6]
            rmat = transforms.so3_exponential_map(rot)
        else:
            rquat=rts[:,3:7]
            rquat=F.normalize(rquat,2,-1)
            rmat=transforms.quaternion_to_matrix(rquat) 
        rmat = rmat.view(-1,9)

        rts = torch.cat([rmat,tmat],-1)
        rts = rts.view(bs,1,-1)
        return rts

class RTExpMLP(nn.Module):
    """
    index rigid transforms from a dictionary
    """
    def __init__(self, max_t, t_embed_dim, delta=False):
        super(RTExpMLP, self).__init__()
        self.root_code = nn.Embedding(max_t, t_embed_dim)
        
        self.base_rt = RTExplicit(max_t, delta=delta,rand=False)
      
        self.mlp_rt = RTHead(use_quat=False, 
                    in_channels=t_embed_dim,
                    out_channels=6, raw_feat=True)

        self.delta_rt = nn.Sequential(self.root_code, self.mlp_rt)


    def forward(self, x):
        # output: NxBx(9 rotation + 3 translation)
        base_rts = self.base_rt(x)
        delt_rts = self.delta_rt(x)

        # magnify gradient by 10x
        base_rts = base_rts * 10 - (base_rts*9).detach()
        
        rmat = base_rts[:,0,:9].view(-1,3,3)
        tmat = base_rts[:,0,9:12]
        
        delt_rmat = delt_rts[:,0,:9].view(-1,3,3)
        delt_tmat = delt_rts[:,0,9:12]
    
        tmat = tmat + rmat.matmul(delt_tmat[...,None])[...,0]
        rmat = rmat.matmul(delt_rmat)
        
        rmat = rmat.view(-1,9)
        rts = torch.cat([rmat,tmat],-1)
        rts = rts.view(-1,1,12)
        return rts

