import torch
import torch.nn as nn
from torch.nn import init
from torch.optim import lr_scheduler

from SPConvNets.models.atlas.model import patchDeformationMLP,AtlasNetLinAdj
import SPConvNets.models.atlas.utils as atlas_utils

from SPConvNets.models.vnn.vn_pointnet import *
from SPConvNets.models.vnn.vn_layers import *
from SPConvNets.models.vnt.utils.vn_dgcnn_util import get_graph_feature_cross

import SPConvNets.models.vnt.vnt_layers as vnt_layers
import SPConvNets.utils.pc_utils.pc_utils as pc_utils



class mlpAdj(nn.Module):
    def __init__(self, nlatent = 1024):
        """Atlas decoder"""

        super(mlpAdj, self).__init__()
        self.nlatent = nlatent
        self.conv1 = torch.nn.Conv1d(self.nlatent, self.nlatent, 1)
        self.conv2 = torch.nn.Conv1d(self.nlatent, self.nlatent//2, 1)
        self.conv3 = torch.nn.Conv1d(self.nlatent//2, self.nlatent//4, 1)
        self.conv4 = torch.nn.Conv1d(self.nlatent//4, 3, 1)

        self.th = nn.Tanh()
        self.bn1 = torch.nn.BatchNorm1d(self.nlatent)
        self.bn2 = torch.nn.BatchNorm1d(self.nlatent//2)
        self.bn3 = torch.nn.BatchNorm1d(self.nlatent//4)

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x_bef = F.relu(self.bn3(self.conv3(x)))
        x = self.th(self.conv4(x_bef))
        return x,x_bef


def get_scheduler(optimizer, opt):
    """Return a learning rate scheduler

    Parameters:
        optimizer          -- the optimizer of the network
        opt (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine

    For 'linear', we keep the same learning rate for the first <opt.n_epochs> epochs
    and linearly decay the rate to zero over the next <opt.n_epochs_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.n_epochs) / float(opt.n_epochs_decay + 1)
            return lr_l

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """

    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__

        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                if hasattr(m, 'no_init_bias') and m.no_init_bias:
                    return
                else:
                    init.constant_(m.bias.data, 0.0)
        elif classname.find(
                'BatchNorm') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        net.to(gpu_ids[0])
        net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net


def net_to_device(net, gpu_ids=[]):
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        net.to(gpu_ids[0])
        net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    return net


def define_encoder(opt):
    net = None
    if opt.net_e == 'simple':
        net = VNTSimpleEncoder(opt, global_feat=True, feature_transform=True)
    net = net_to_device(net, opt.gpu_ids)
    return net


def define_decoder(opt):
    net = None
    if opt.net_d == 'point':
        net = PointTransMLPAdjDecoder(opt)
        net.apply(atlas_utils.weights_init)
    elif opt.net_d == 'patch':
        net = PatchDeformMLPAdjDecoder(opt)
        net.apply(atlas_utils.weights_init)

    net = net_to_device(net, opt.gpu_ids)
    return net


def define_rot_module(net_rot, nlatent, which_strict_rot, gpu_ids, rot_samples=None):
    net = None
    if net_rot == 'simple':
        net = SimpleRot(nlatent // 2 // 3, which_strict_rot)
    elif net_rot == 'complex':
        net = ComplexRot((nlatent // 3), which_strict_rot)
    elif net_rot == 'simple_partial':
        net = SimpleRot_Partial(nlatent // 2 // 3, which_strict_rot, rot_samples)
    else:
        raise NotImplementedError(f"rot module {net_rot} not supported")

    net = net_to_device(net, gpu_ids)
    return net


##############################################################################
# Classes
##############################################################################
class RotationLoss(nn.Module):
    """Define Rotation loss between non-orthogonal matrices.
    """

    def __init__(self, device, which_metric='MSE'):
        super(RotationLoss, self).__init__()
        self.device = device
        self.indentity_rot = torch.eye(3, device=self.device).unsqueeze(0)

        self.which_metric = which_metric
        assert self.which_metric in ['cosine', 'angular', 'orthogonal', 'MSE'], f'{self.which_metric} invalid rot loss'

        if self.which_metric == 'cosine':
            self.metric = torch.nn.CosineSimilarity(dim=2)
        else:
            self.metric = torch.nn.MSELoss()

    def batched_trace(self, mat):
        return mat.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1)

    def cosine_loss(self, R1, R2):
        return torch.mean(1 - self.metric(R1, R2))

    def angular_loss(self, R1, R2):
        M = torch.matmul(R1, R2.transpose(1, 2))
        return torch.mean(torch.acos(torch.clamp((self.batched_trace(M) - 1) / 2., -1 + EPS, 1 - EPS)))

    def __call__(self, R1, R2):
        # Input:
        #    R1, R2 - Bx3x3 (dim=1 - channels, dim=2 - xyz)
        # Output:
        #    loss - torch tensor

        if self.which_metric == 'cosine':
            return self.cosine_loss(R1, R2)
        elif self.which_metric == 'angular':
            return self.angular_loss(R1, R2)
        elif self.which_metric == 'orthogonal':
            return self.criterionMSE(torch.matmul(R1, R2.transpose(1, 2)),
                                     self.indentity_rot.expand(R1.size(0), 3, 3))
        else:
            return self.metric(R1, R2)


class DirichletLoss(nn.Module):
    """Define symmetric dirichlet loss.
    """

    def __init__(self, device):
        super(DirichletLoss, self).__init__()
        self.device = device

    def __call__(self, R):
        RTR = torch.matmul(R.transpose(1, 2), R)
        RTRinv = torch.inverse(RTR)

        # Explicit:
        # a = RTR[:, 0, 0]
        # b = RTR[:, 0, 1]
        # c = RTR[:, 0, 2]
        # d = RTR[:, 1, 0]
        # e = RTR[:, 1, 1]
        # f = RTR[:, 1, 2]
        # g = RTR[:, 2, 0]
        # h = RTR[:, 2, 1]
        # i = RTR[:, 2, 2]
        #
        # RTRinv = torch.zeros_like(RTR, device=self.device)
        # RTRinv[:, 0, 0] = e * i - f * h
        # RTRinv[:, 0, 1] = -1 * (d * i -f * g)
        # RTRinv[:, 0, 2] = d * h - g * e
        # RTRinv[:, 1, 0] = -1 * (b * i - c * h)
        # RTRinv[:, 1, 1] = a * i - c * g
        # RTRinv[:, 1, 2] = -1 * (a * h - b * g)
        # RTRinv[:, 2, 0] = f * b - c * e
        # RTRinv[:, 2, 1] = -1 * (a * f - c * d)
        # RTRinv[:, 2, 2] = a * e - b * d
        #
        # det = a * RTRinv[:, 0, 0] + b * RTRinv[:, 0, 1] + c * RTRinv[:, 0, 2] + 1e-15
        # RTRinv = RTRinv.transpose(1,2) / det.unsqueeze(-1).unsqueeze(-1)

        rigidity_loss = (RTR ** 2).sum(1).sum(1).sqrt() + (RTRinv ** 2).sum(1).sum(1).sqrt()

        return rigidity_loss.mean()


class OrthogonalLoss(nn.Module):
    """Define orthogonal loss for non-orthogonal matrix.
    """

    def __init__(self, device, which_metric='MSE'):
        super(OrthogonalLoss, self).__init__()
        self.device = device
        self.indentity_rot = torch.eye(3, device=self.device).unsqueeze(0)

        self.which_metric = which_metric
        assert self.which_metric in ['dirichlet', 'svd', 'MSE'], f'{self.which_metric} invalid ortho loss'

        if self.which_metric == 'dirichlet':
            self.metric = self.DirichletLoss(self.device)
        else:
            self.metric = torch.nn.MSELoss()

    def __call__(self, R1):
        # Input:
        #    R1, R2 - Bx3x3 (dim=1 - channels, dim=2 - xyz)
        # Output:
        #    loss - torch tensor

        if self.which_metric == 'dirichlet':
            return self.metric(R1)
        elif self.which_metric == 'svd':
            u, s, v = torch.svd(R1)
            return self.metric(R1, torch.matmul(u, v.transpose(1, 2)))
        else:
            return self.metric(torch.matmul(R1, R1.transpose(1, 2)),
                               self.indentity_rot.expand(R1.size(0), 3,
                                                         3))


class PatchDeformMLPAdjDecoder(nn.Module):
    """Atlas net auto decoder"""

    def __init__(self, options):
        super(PatchDeformMLPAdjDecoder, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.patchDim = options.patchDim
        self.patchDeformDim = options.patchDeformDim

        # encoder_decoder decoder and patch deformation module
        # ==============================================================================
        self.decoder = nn.ModuleList(
            [mlpAdj(nlatent=self.patchDeformDim + self.nlatent) for i in range(0, self.npatch)])
        self.patchDeformation = nn.ModuleList(
            patchDeformationMLP(patchDim=self.patchDim, patchDeformDim=self.patchDeformDim) for i in
            range(0, self.npatch))
        # ==============================================================================

    def forward(self, x):
        outs = []
        patches = []
        for i in range(0, self.npatch):
            # random planar patch
            # ==========================================================================
            rand_grid = torch.FloatTensor(x.size(0), self.patchDim, self.npoint // self.npatch).cuda()
            rand_grid.data.uniform_(0, 1)
            rand_grid[:, 2:, :] = 0
            rand_grid = self.patchDeformation[i](rand_grid.contiguous())
            patches.append(rand_grid[0].transpose(1, 0))
            # ==========================================================================

            # cat with latent vector and decode
            # ==========================================================================
            y = x.unsqueeze(2).expand(x.size(0), x.size(1), rand_grid.size(2)).contiguous()
            y = torch.cat((rand_grid, y), 1).contiguous()
            outs.append(self.decoder[i](y))
            # ==========================================================================

        return torch.cat(outs, 2).transpose(2, 1).contiguous(), patches


class PointTransMLPAdjDecoder(nn.Module):
    """Atlas net decoder"""

    def __init__(self, options, mode='full',extra_feature_dim=0):

        super(PointTransMLPAdjDecoder, self).__init__()

        if mode == 'base' or mode == 'partial':
            self.npoint = options.base_decoder_npoint
        elif mode == 'full':
            self.npoint = options.full_resample_npoints
        elif mode == 'cross':
            self.npoint = options.partial_resample_npoints
        else:
            self.npoint = 1024
        self.npatch = options.base_decoder_npatch
        self.nlatent = options.base_decoder_nlatent
        self.dim = options.base_decoder_patchDim

        # encoder_decoder and decoder modules
        # ==============================================================================
        self.decoder = nn.ModuleList([mlpAdj(nlatent=self.dim + self.nlatent+extra_feature_dim) for i in range(0, self.npatch)])
        # ==============================================================================

        # patch
        # ==============================================================================
        self.grid = []
        for patchIndex in range(self.npatch):
            patch = torch.nn.Parameter(torch.FloatTensor(1, self.dim, self.npoint // self.npatch))
            patch.data.uniform_(0, 1)
            patch.data[:, 2:, :] = 0
            self.register_parameter("patch%d" % patchIndex, patch)
            self.grid.append(patch)
        # ==============================================================================

    def forward(self, x):
        outs = []
        outs_bef = []
        patches = []

        for i in range(0, self.npatch):
            # random planar patch
            # ==========================================================================
            rand_grid = self.grid[i].expand(x.size(0), -1, -1)
            patches.append(rand_grid[0].transpose(1, 0))
            # ==========================================================================

            # cat with latent vector and decode
            # ==========================================================================
            y = x.unsqueeze(2).expand(x.size(0), x.size(1), rand_grid.size(2)).contiguous()
            y = torch.cat((rand_grid, y), 1).contiguous()
            out = self.decoder[i](y)
            outs.append(out[0])
            outs_bef.append(out[1])
            # ==========================================================================
        # import pdb
        # pdb.set_trace()
        return torch.cat(outs, 2).transpose(2, 1).contiguous(), torch.cat(outs_bef, 2).transpose(2, 1).contiguous()



def meanpool(x, dim=-1, keepdim=False):
    out = x.mean(dim=dim, keepdim=keepdim)
    return out


class BaseRot(nn.Module):
    def __init__(self, which_strict_rot):
        super(BaseRot, self).__init__()
        self.which_strict_rot = which_strict_rot

    def constraint_rot(self, rot_mat):
        # raw (pre-projection) matrix, used by L_ortho
        self.last_raw = rot_mat
        if self.which_strict_rot == 'None':
            return rot_mat
        if self.which_strict_rot == 'gram_schmidt':
            return pc_utils.to_rotation_mat_gram_schmidt(rot_mat)
        return pc_utils.to_rotation_mat(rot_mat, proper=(self.which_strict_rot == 'svd_proper'))

class SimpleTrans(nn.Module):
    def __init__(self, args, in_ch):
        super(SimpleTrans, self).__init__()
        which_norm_VNT = args.base_encoder_which_norm_VNT
        self.model = vnt_layers.VNTLinearLeakyReLU(in_ch, 1, dim=4, negative_slope=0.0,
                                                         which_norm_VNT=which_norm_VNT)
    def forward(self, x):
        t_mat = self.model(x) #.squeeze(-1)
        return t_mat


class SimpleRot(BaseRot):
    def __init__(self, in_ch, which_strict_rot):
        super(SimpleRot, self).__init__(which_strict_rot)
        self.model = VNLinear(in_ch, 3)

    def forward(self, x):
        rot_mat = self.model(x).squeeze(-1)
        return self.constraint_rot(rot_mat)


class SimpleRot_Partial(BaseRot):
    def __init__(self, in_ch, which_strict_rot, rot_samples=5):
        super(SimpleRot_Partial, self).__init__(which_strict_rot)
        self.model = nn.ModuleList()
        self.rot_samples = rot_samples
        for i in range(rot_samples):
            self.model.append(VNLinear(in_ch, 3))

    def forward(self, x):
        rot_mat = []
        for i in range(self.rot_samples):
            rot_mat_now = self.model[i](x).squeeze(-1)
            rot_mat.append(self.constraint_rot(rot_mat_now))
        rot_mat = torch.stack(rot_mat)
        return rot_mat


class ComplexRot(BaseRot):
    def __init__(self, in_ch, which_strict_rot):
        super(ComplexRot, self).__init__(which_strict_rot)
        self.linear1 = VNLinearLeakyReLU(in_ch, in_ch, dim=4, negative_slope=0.0)
        self.linear2 = VNLinearLeakyReLU(in_ch, in_ch // 2, dim=4, negative_slope=0.0)
        self.linear3 = VNLinearLeakyReLU(in_ch // 2, in_ch // 2, dim=4, negative_slope=0.0)
        self.linearR = VNLinear(in_ch // 2, 3)

    def forward(self, x):
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.linear3(x)
        R = self.linearR(x)
        rot_mat = torch.mean(R, dim=-1)
        return self.constraint_rot(rot_mat)


class VNTSimpleEncoder(nn.Module):
    def __init__(self, args, global_feat=True, feature_transform=False):
        super(VNTSimpleEncoder, self).__init__()
        self.args = args
        # import pdb
        # pdb.set_trace()
        ch_input = args.base_encoder_ch_input
        self.n_knn = args.base_encoder_n_knn
        which_norm_VNT = args.base_encoder_which_norm_VNT
        base_ch = args.base_encoder_base_ch
        output_ch = args.base_encoder_nlatent // 2
        self.conv_pos = vnt_layers.VNTLinearLeakyReLU(ch_input, base_ch // 3, dim=5, negative_slope=0.0,
                                                      which_norm_VNT=which_norm_VNT)
        self.conv_center_ = vnt_layers.VNTLinearLeakyReLU(base_ch // 3, base_ch // 3, dim=4, negative_slope=0.0,
                                                          which_norm_VNT=which_norm_VNT)
        self.conv_center = vnt_layers.VNTLinearLeakyReLU(base_ch // 3, 1, dim=4, negative_slope=0.0,
                                                         which_norm_VNT=which_norm_VNT)

        self.conv1 = VNLinearLeakyReLU(base_ch // 3, base_ch // 3, dim=4, negative_slope=0.0)
        self.conv2 = VNLinearLeakyReLU(base_ch // 3 * 2, (2 * base_ch) // 3, dim=4, negative_slope=0.0)

        self.conv3 = VNLinear((2 * base_ch) // 3, output_ch // 3)
        self.bn3 = VNBatchNorm(output_ch // 3, dim=4)

        self.std_feature = VNStdFeature(output_ch // 3 * 2, dim=4, normalize_frame=False, negative_slope=0.0)

        if args.base_encoder_pooling == 'max':
            self.pool = vnt_layers.VNTMaxPool(base_ch // 3, which_norm_VNT=which_norm_VNT)
        elif args.base_encoder_pooling == 'mean':
            self.pool = mean_pool

        self.global_feat = global_feat
        self.feature_transform = feature_transform

        if self.feature_transform:
            self.fstn = STNkd(args, d=base_ch // 3)

    def forward(self, x, mode='normal'):
        B, D, N = x.size()

        x = x.unsqueeze(1)
        feat = get_graph_feature_cross(x, k=self.n_knn, use_global=self.args.base_encoder_global_bias) #(B, 3, 3, N, k)
        x = self.conv_pos(feat) #(B, base_ch // 3, 3, N, k)
        # import pdb;pdb.set_trace() 
        x_center_ = self.pool(x) #(B, base_ch // 3, 3, N)
        x = self.conv_center_(x_center_)
        # x_center_ = x.clone()
        x_center = self.conv_center(x) #(B, 1, 3, N)
        center_loc = torch.mean(x_center, dim=-1, keepdim=True)
        # import pdb;pdb.set_trace()
        x = x - x_center
        x = self.conv1(x)
        if self.feature_transform:
            x_global = self.fstn(x).unsqueeze(-1).repeat(1, 1, 1, N)
            x = torch.cat((x, x_global), 1)

        x = self.conv2(x)
        x_all = self.bn3(self.conv3(x)) #(B, output_ch // 3, 3, N)
        # import pdb;pdb.set_trace()
        # x_all= x.clone()
        x_mean_out = x_all.mean(dim=-1, keepdim=True)
        x_mean = x_mean_out.expand(x_all.size())
        x = torch.cat((x_all, x_mean), 1) # (B, output_ch // 3 * 2, 3, N)
        # import pdb;pdb.set_trace()
        # x_all= x.clone() 
        x, trans = self.std_feature(x)

        x = x.view(B, -1, N)
        x_bef = x.clone()
        x = torch.max(x, -1, keepdim=False)[0]

        # import pdb
        # pdb.set_trace()
        if mode == 'normal':
            return x, None, x_mean_out, center_loc.squeeze(-1)
        elif mode == 'cross':
            return x, x_bef.permute(0, 2, 1), x_mean_out, center_loc.squeeze(-1)
        elif mode == 'cross_full':
            return x, x_bef.permute(0, 2, 1), x_mean_out, center_loc.squeeze(-1), x_all, x_center_ 
        else:
            raise NotImplementedError('mode %s not supported' % mode)



class VNTSimpleEncoderV2(nn.Module):
    def __init__(self, args, global_feat=True, feature_transform=False):
        super(VNTSimpleEncoderV2, self).__init__()
        self.args = args
        # import pdb
        # pdb.set_trace()
        ch_input = args.base_encoder_ch_input
        self.n_knn = args.base_encoder_n_knn
        which_norm_VNT = args.base_encoder_which_norm_VNT
        base_ch = args.base_encoder_base_ch
        output_ch = args.base_encoder_nlatent // 2
        self.conv_pos = vnt_layers.VNTLinearLeakyReLU(ch_input, base_ch // 3, dim=5, negative_slope=0.0,
                                                      which_norm_VNT=which_norm_VNT)
        self.conv_center_ = vnt_layers.VNTLinearLeakyReLU(base_ch // 3, base_ch // 3, dim=4, negative_slope=0.0,
                                                          which_norm_VNT=which_norm_VNT)
        self.conv_center = vnt_layers.VNTLinearLeakyReLU(base_ch // 3, 1, dim=4, negative_slope=0.0,
                                                         which_norm_VNT=which_norm_VNT)

        self.conv1 = VNLinearLeakyReLU(base_ch // 3, base_ch // 3, dim=4, negative_slope=0.0)
        self.conv2 = VNLinearLeakyReLU(base_ch // 3 * 2, (2 * base_ch) // 3, dim=4, negative_slope=0.0)

        self.conv3 = VNLinear((2 * base_ch) // 3, output_ch // 3)
        self.bn3 = VNBatchNorm(output_ch // 3, dim=4)

        self.std_feature = VNStdFeature(output_ch // 3 * 2, dim=4, normalize_frame=False, negative_slope=0.0)

        if args.base_encoder_pooling == 'max':
            self.pool = vnt_layers.VNTMaxPool(base_ch // 3, which_norm_VNT=which_norm_VNT)
        elif args.base_encoder_pooling == 'mean':
            self.pool = mean_pool

        self.global_feat = global_feat
        self.feature_transform = feature_transform
        self.linear0 = nn.Linear(3, output_ch // 3 * 2)
        if self.feature_transform:
            self.fstn = STNkd(args, d=base_ch // 3)

    def forward(self, x, mode='normal'):
        B, D, N = x.size()

        x = x.unsqueeze(1)
        feat = get_graph_feature_cross(x, k=self.n_knn, use_global=self.args.base_encoder_global_bias) #(B, 3, 3, N, k)
        x = self.conv_pos(feat) #(B, base_ch // 3, 3, N, k)
        # import pdb;pdb.set_trace() 
        x = self.pool(x) #(B, base_ch // 3, 3, N)
        x = self.conv_center_(x)
        x_center_ = x.clone()
        x_center = self.conv_center(x) #(B, 1, 3, N)
        center_loc = torch.mean(x_center, dim=-1, keepdim=True)
        # import pdb;pdb.set_trace()
        x = x - x_center
        x = self.conv1(x)

        if self.feature_transform:
            x_global = self.fstn(x).unsqueeze(-1).repeat(1, 1, 1, N)
            x = torch.cat((x, x_global), 1)

        x = self.conv2(x)
        x = self.bn3(self.conv3(x)) #(B, output_ch // 3, 3, N)
        # import pdb;pdb.set_trace()
        # x_all= x.clone()
        x_mean_out = x.mean(dim=-1, keepdim=True)
        x_mean = x_mean_out.expand(x.size())
        x = torch.cat((x, x_mean), 1) # (B, output_ch // 3 * 2, 3, N)
        x_all= x.clone()
        x, trans = self.std_feature(x)
        # import pdb;pdb.set_trace()
        x = x.view(B, -1, N)
        x_bef = x.clone()
        x = torch.max(x, -1, keepdim=False)[0]

        # inv_x_all = x.clone()
        # import pdb
        # pdb.set_trace()
        if mode == 'normal':
            return x, None, x_mean_out, center_loc.squeeze(-1)
        elif mode == 'cross':
            return x, x_bef.permute(0, 2, 1), x_mean_out, center_loc.squeeze(-1)
        elif mode == 'cross_full':
            return x, x_bef.permute(0, 2, 1), x_mean_out, center_loc.squeeze(-1), x_all, x_center_ 
        else:
            raise NotImplementedError('mode %s not supported' % mode)



class VN_Regressor(nn.Module):
    def __init__(self, args, pc_feat_dim):
        super(VN_Regressor,self).__init__()
        self.args = args
        input_dim = args.base_encoder_nlatent // 3
        self.fc_layers = nn.Sequential(
            VNLinear(input_dim, 512),
            VNLinearLeakyReLU(in_channels=512, negative_slope=0.2),
            VNLinear(512, input_dim),
            VNLinearLeakyReLU(in_channels=input_dim, negative_slope=0.2),
        )
        # Rotation prediction head
        self.rot_head = VNLinear(input_dim, 2)

        # Translation prediction head
        self.VnInv = VNStdFeature(input_dim, dim=3, normalize_frame=False)
        self.trans_head = nn.Linear(input_dim * 3, 3)

    def forward(self, x):
        bs = x.shape[0]
        f = self.fc_layers(x)

        rot = self.rot_head(f) # (bs, 2, 3)
        rot = rot.reshape(bs, 2, 3)
        # rot = F.normalize(rot, p=2, dim=2)
        trans, _ = self.VnInv(f)
        trans  = self.trans_head(trans.reshape(-1, 512 * 3))
        return rot, trans  # (bs, 2, 3), (bs, 3)

class Ori_Regressor(nn.Module):
    def __init__(self, pc_feat_dim):
        super(Ori_Regressor, self).__init__()
        self.fc_layers = nn.Sequential(
            nn.Linear(pc_feat_dim * 3 * 2 , 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )

        # Rotation prediction head
        self.rot_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 6),
        )

        # Translation prediction head
        self.trans_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        # x.shape: (bs, np, 3)
        batch_size = x.shape[0]
        num_feat = x.shape[1]
        x = x.reshape(batch_size, num_feat * 3)  # (bs, np*3)
        f = self.fc_layers(x)
        rot = self.rot_head(f)
        rot = F.normalize(rot, p=2, dim=1)
        rot = rot.reshape(batch_size, 2, 3)

        trans = self.trans_head(f)
        return rot, trans
