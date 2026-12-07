from importlib import import_module
from SPConvNets.models.scapo_stage1 import build_model_from
from SPConvNets.datasets.LightDataset import LightDataset
from SPConvNets.datasets.RealDataset import RealDataset
from tqdm import tqdm
import torch
import vgtk
import vgtk.pc as pctk
import numpy as np
import os
import time
import torch.nn.functional as F
import vgtk.so3conv.functional as L
from thop import profile
from fvcore.nn import FlopCountAnalysis
from SPConvNets.models.seg_loss import KP_SEG_loss
from SPConvNets.models.full_loss import Full_loss
from tensorboardX import SummaryWriter
import open3d as o3d
import matplotlib.pyplot as plt
from pytorch3d.ops import knn_points, knn_gather
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

class Trainer(vgtk.Trainer):
    def __init__(self, opt):
        super(Trainer, self).__init__(opt)

        self.summary.register(['Loss'])
        self.writer = SummaryWriter(logdir=self.root_dir)
        self.epoch_counter = 0
        self.iter_counter = 0
        self.opt=opt
        self.test_accs = 0
        self.best_acc = 0

    def _setup_datasets(self):
        self.color = False
        if self.opt.equi_settings.dataset_type == 'Real':
            D = RealDataset
            if self.opt.model.base_encoder_ch_input == 6:
                self.color = True
        elif self.opt.equi_settings.dataset_type == 'Light':
            D = LightDataset
        else:
            raise NotImplementedError

        dataset = D(
            npoints=self.opt.model.input_num,
            split='train',
            partial=self.opt.equi_settings.partial,
            nmask=self.opt.equi_settings.nmasks,
            shape_type=self.opt.equi_settings.shape_type,
            args=self.opt,
        )
        self.dataset = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.opt.batch_size,
            shuffle=True,
            num_workers=self.opt.num_thread)
        self.dataset_iter = iter(self.dataset)

        dataset_test = D(
            npoints=self.opt.model.input_num,
            split="test",
            partial=self.opt.equi_settings.partial,
            nmask=self.opt.equi_settings.nmasks,
            shape_type=self.opt.equi_settings.shape_type,
            args=self.opt,
        )

        self.opt.model.num_fr = len(dataset)
        self.dataset_test = torch.utils.data.DataLoader(
            dataset_test,
            batch_size=self.opt.test_batch_size,
            shuffle=False,
            num_workers=self.opt.num_thread)

    def _setup_model(self):
        if self.opt.mode == 'train':
            param_outfile = os.path.join(self.root_dir, "params.json")
        else:
            param_outfile = None

        self.model = build_model_from(self.opt, param_outfile)

        if self.opt.resume_path is not None:
            self.logger.log('Training', 'Loading full model from %s' % self.opt.resume_path)
            self.model.load_state_dict(torch.load(self.opt.resume_path))
            self.logger.log('Training', 'Rd model loaded!')

        pytorch_total_params = sum(p.numel() for p in self.model.parameters())
        pytorch_total_buffers = sum(p.numel() for p in self.model.buffers())
        self.logger.log("Training", "Total number of parameters: {}".format(pytorch_total_params))
        self.logger.log("Training", "Total number of buffers: {}".format(pytorch_total_buffers))

        self.profiled = 1

    def _setup_optim(self):
        self.logger.log('Setup', 'Setup optimizer!')
        params = self.model.get_optim_params()
        self.optimizer = torch.optim.Adam(params,
                                    lr=self.opt.train_lr.init_lr*1,
                                    weight_decay=1e-8)
        self.lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                                                                self.optimizer,
                                                                T_max=self.opt.num_epochs,
                                                                eta_min=1e-6
                                                                )

        self.logger.log('Setup', 'Optimizer all-set!')

    def _setup_metric(self):

        self.metric_seg = PART_SEG_loss(self.model.opt)
        self.metric_full= Full_loss(self.model.opt)
        self.metric_lbs = KP_SEG_loss(self.model.opt)

    def epoch_step(self):
        for it, data in tqdm(enumerate(self.dataset)):
            if self.opt.debug_mode == 'check_equiv':
                self._check_equivariance(data)
            else:
                self.timer.set_point('train_epoch')
                self._optimize(data)

    def step(self):
        try:
            data = next(self.dataset_iter)
            if data['pc'].shape[0] < self.opt.batch_size:
                raise StopIteration
        except StopIteration:
            torch.cuda.empty_cache()
            self.epoch_counter += 1
            self.dataset_iter = iter(self.dataset)
            data = next(self.dataset_iter)

        if self.opt.debug_mode == 'check_equiv':
            self._check_equivariance(data)
        else:
            self._optimize(data)
        self.iter_counter += 1

    def cos_sim(self, f1, f2):
        f1_norm = torch.norm(f1, dim=1)
        f2_norm = torch.norm(f2, dim=1)
        cos_similarity = (f1 * f2).sum(1) / (f1_norm * f2_norm)
        return cos_similarity

    def _check_equivariance(self, data):
        self.model.eval()
        in_tensors = data['pc'].to(self.opt.device)
        in_label = data['label'].to(self.opt.device).reshape(-1)
        in_Rlabel = data['R_label'].to(self.opt.device)
        in_R = data['R'].to(self.opt.device)
        feat_conv, x = self.model(in_tensors, in_Rlabel)
        pred, feat, x_feat = x
        n_anchors = feat.shape[-1]
        x_feat = x_feat.reshape(x_feat.shape[0], -1, n_anchors)

        in_tensors_ori = torch.matmul(in_tensors, in_R)
        feat_conv_ori, x_ori = self.model(in_tensors_ori, in_Rlabel)
        pred_ori, feat_ori, x_feat_ori = x_ori
        n_anchors = feat_ori.shape[-1]
        x_feat_ori = x_feat_ori.reshape(x_feat_ori.shape[0], -1, n_anchors)

        trace_idx_ori = self.trace_idx_ori[in_Rlabel.flatten()]
        trace_idx_ori_p = trace_idx_ori[:,None,None].expand_as(feat_conv_ori)
        feat_conv_align = torch.gather(feat_conv, -1, trace_idx_ori_p)

        trace_idx_ori_global = trace_idx_ori[:,None].expand_as(x_feat_ori)
        x_feat_align = torch.gather(x_feat, -1, trace_idx_ori_global)

        cos_sim_before = self.cos_sim(feat_conv, feat_conv_ori)
        cos_sim_after = self.cos_sim(feat_conv_align, feat_conv_ori)

        self.logger.log('TestEquiv', f'per point cos before: {cos_sim_before}, after: {cos_sim_after}')

        cos_sim_before = self.cos_sim(x_feat, x_feat_ori)
        cos_sim_after = self.cos_sim(x_feat_align, x_feat_ori)
        self.logger.log('TestEquiv', f'global cos before: {cos_sim_before}, after: {cos_sim_after}')

    def _optimize(self, data):
        pc = data['pc'].to(self.opt.device)
        color = data['color'].to(self.opt.device)
        pose_label = data['pose_segs'].to(self.opt.device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(self.opt.device)
        segmentation_label = data['label'].to(self.opt.device)
        bdim = pc.shape[0]

        if self.profiled < 1:
            self.logger.log('Profile', f'in_tensors: {pc.shape}')
            flops = FlopCountAnalysis(self.model, (pc, color))
            self.logger.log('Profile', f'flops: {flops.total()/ (1000**3)}')
            self.logger.log('Profile', f'flops.by_module(): {flops.by_module()}')
            self.profiled +=1

        input_list = self.model.online_data_augment(pc)
        pred_f_RandD= self.model(input_list,mode="full")
        self.optimizer.zero_grad()

        loss_list_full, loss = self.metric_full(pred_f_RandD)

        if torch.isnan(loss):
            self.logger.log('Training', 'detect Nan in loss, skip!')
            self.optimizer.zero_grad()
            return

        self.loss = loss
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()

        self.summary.update({'Time': self.timer.reset_point('train_epoch')})
        log_info = {
            'Loss': loss.item(),
        }
        self.summary.update(log_info)

    def _print_running_stats(self, step):
        stats = self.summary.get()

        mem_used_max_GB = torch.cuda.max_memory_allocated() / (1024*1024*1024)
        torch.cuda.reset_peak_memory_stats()
        mem_str = f', Mem: {mem_used_max_GB:.3f}GB'

        self.logger.log('Training', f'{step}: {stats}'+mem_str)

    def test(self, dataset=None):
        self.model.eval()
        self.metric_full.eval()
        self.metric_seg.eval()
        self.metric_lbs.eval()

        torch.cuda.reset_peak_memory_stats()
        best_model = False
        if dataset is None:
            dataset = self.dataset_test

        with torch.no_grad():
            if not self.opt.model.save_vis:
                error_score = val_full(
                    self.dataset_test,
                    self.dataset,
                    self.model,
                    self.metric_full,
                    self.opt.device,
                    self.logger,
                    use_color=self.color
                    )
            else:
                error_score = None
                save_vis(
                    self.dataset_test,
                    self.model,
                    self.opt.device,
                    self.logger,
                    split="test",
                    save_path=self.root_dir,
                    use_color=self.color)
                prior_root = self.opt.shape_prior_dir or os.path.dirname(os.path.dirname(os.path.abspath(self.opt.resume_path)))
                if os.path.basename(os.path.normpath(prior_root)) == "viz_cano":
                    prior_root = os.path.dirname(os.path.normpath(prior_root))
                for split, loader in (("train", self.dataset), ("test", self.dataset_test)):
                    decode_average(
                        loader,
                        self.model,
                        self.opt.model.cross_seg_class,
                        self.opt.device,
                        self.logger,
                        save_path=prior_root,
                        use_color=self.color,
                        split=split)
                self.logger.log('Testing', 'Shape priors written to %s' % os.path.join(prior_root, "viz_cano"))
            torch.cuda.empty_cache()
        if error_score is not None and (error_score < self.best_acc or self.best_acc == 0):
            self.best_acc = error_score
            best_model = True

        self.model.train()
        self.metric_seg.train()
        self.metric_full.train()
        self.metric_lbs.train()
        return best_model

    def train_iter(self):
        for i in range(self.opt.num_iterations+1):
            self.timer.set_point('train_iter')
            self.lr_schedule.step()
            self.step()
            self.summary.update({'Time': self.timer.reset_point('train_iter')})

            if i % self.opt.log_freq == 0:
                if hasattr(self, 'epoch_counter'):
                    step = f'Epoch {self.epoch_counter}, Iter {i}'
                else:
                    step = f'Iter {i}'
                self._print_running_stats(step)
            if i > 0 and i % self.opt.save_freq == 0:
                self._save_network(f'Iter{i}')
                best_model = self.test()
                if best_model:
                    self.logger.log('Testing', 'Best model Update.')
                    self._save_network('best_full')

    def train_epoch(self):
        for i in range(self.opt.num_epochs+1):
            self.lr_schedule.step()
            self.epoch_step()

            if i % self.opt.log_freq == 0:
                self._print_running_stats(f'Epoch {i}')

            if i > 0 and i % self.opt.save_freq == 0:
                self._save_network(f'Epoch{i}')


def make_color_table(K: int, seed: int = 0):
    rng = np.random.RandomState(seed)
    base = np.array([
        [230, 57, 70],
        [29, 53, 87],
        [69, 123, 157],
        [241, 250, 238],
        [168, 218, 220],
        [42, 157, 143],
        [233, 196, 106],
        [244, 162, 97],
        [38, 70, 83],
        [94, 96, 206],
    ], dtype=np.float32)
    if K <= len(base):
        table = base[:K]
    else:
        extra = rng.randint(0, 255, size=(K - len(base), 3)).astype(np.float32)
        table = np.concatenate([base, extra], axis=0)
    return (table / 255.0).astype(np.float32)


from sklearn.cluster import SpectralClustering
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
def cluster_instance_features_to_numpy(features, K):
    B, N, D = features.shape
    labels_all = []

    for i in range(B):
        feat_np = features[i].cpu().numpy()
        kmeans = KMeans(n_clusters=K, random_state=0, n_init=10).fit(feat_np)
        labels_all.append(kmeans.labels_)

    labels_np = np.stack(labels_all, axis=0)
    return labels_np


def sinkhorn(log_alpha, n_iters=50, eps=1e-6):
    A = torch.exp(log_alpha)
    for _ in range(n_iters):
        A = A / (A.sum(dim=1, keepdim=True) + eps)
        A = A / (A.sum(dim=0, keepdim=True) + eps)
    return A


def decode_average(dataset, model, n_clusters, device, logger, save_path, use_color=None, split=""):
    logger.log('Testing', 'Computing the {} shape prior.'.format(split))
    inv_z_sum, n_samples = None, 0
    for data in tqdm(dataset, miniters=100, maxinterval=600):
        pc = data['pc'].to(device)
        color = data['color'].to(device)
        pred_full_RandD = model.forward_test(pc.permute(0, 2, 1), color, use_color=use_color)
        inv_z = pred_full_RandD['inv_f'].sum(0, keepdim=True)
        inv_z_sum = inv_z if inv_z_sum is None else inv_z_sum + inv_z
        n_samples += pc.shape[0]

    inv_z_ave = inv_z_sum / n_samples
    decoded_pc_inv_ave, _ = model.netDecoder(inv_z_ave)
    decoded_pc_inv_ave = decoded_pc_inv_ave.squeeze(0).cpu().numpy()
    os.makedirs(os.path.join(save_path, "viz_cano"), exist_ok=True)
    write_color_pointcloud_as_ply(decoded_pc_inv_ave, save_path=os.path.join(save_path, "viz_cano", "shape_prior_{}_finer.ply".format(split)))
    torch.save(inv_z_ave, os.path.join(save_path, "viz_cano", "shape_prior_{}_finer_feature_embeddings.pt".format(split)))


def val_full(dataset_test, dataset_train, model, metric, device, logger, use_color=None):

    criterionPCRecon = loss.chamfer_distance
    all_trans=[]
    all_time=[]
    all_idx=[]
    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        color = data['color'].to(device)
        pose_label = data['pose_segs'].to(device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(device)
        segmentation_label = data['label'].to(device)
        if 'expand' not in data.keys():
            data['expand'] = torch.ones_like(pc[:,0,0])
        expand_label = data['expand'].to(device)
        if 'center' not in data.keys():
            data['center'] = torch.zeros_like(pc[:,:,0])
        center_label = data['center'].to(device)
        t_start = time.time()
        pc_input = pc.permute(0, 2, 1).to(device)
        pred_full_RandD=model.forward_test(pc_input, color, use_color=use_color)
        pred_recon = pred_full_RandD['pred_recon']
        recon_pc = pred_recon['recon_pc']
        pc = pred_recon['pc']
        decoded_pc_inv=pred_recon['recon_pc_inv']
        pc_at_inv = pred_recon['pc_at_inv']
        trans_error = criterionPCRecon(recon_pc.permute(0, 2, 1), pc.permute(0, 2, 1), batch_reduction=None)[0]
        inv_trans_error = criterionPCRecon(decoded_pc_inv.permute(0, 2, 1), pc_at_inv.permute(0, 2, 1), batch_reduction=None)[0]
        t_inference = time.time() - t_start
        all_trans.append((trans_error+inv_trans_error).unsqueeze(1))
        all_time.append(t_inference)
        all_idx.append(data['idx'])
    mem_used_max_GB = torch.cuda.max_memory_allocated() / (1024*1024*1024)
    all_trans = torch.cat(all_trans, dim=0).detach().cpu()

    all_idx = torch.cat(all_idx, dim=0).detach().cpu()
    if all_idx.dim()==1:
        all_idx = all_idx.reshape(-1,1)
    all_time = torch.tensor(all_time)
    mean_trans, mean_time = all_trans.mean(0), all_time.mean()

    return mean_trans


def val(dataset_test, dataset_train, model, metric, device, logger):

    logger.log('Testing','Standardizating training set.')
    for it, data in enumerate(tqdm(dataset_train, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        color = data['color'].to(device)
        pose_label = data['pose_segs'].to(device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(device)
        segmentation_label = data['label'].to(device)
        pc_input = pc.permute(0, 2, 1)
        inv_z, inv_z_p, eq_z, t_vec = self.model.netEncoder(pc_input)
        decoded_pc_inv, patches = self.model.netDecoder(inv_z)
        metric(pred)
    R_acc, T_acc = metric.standardization_ransac()
    logger.log('Testing', 'RANSAC Rotation Completed with acc: ' + str(100 * R_acc))
    logger.log('Testing', 'RANSAC Translation Completed with acc: ' + str(100 * T_acc))

    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    all_seg, all_joint, all_drct, all_trans, all_rotation, all_idx, all_time, all_viz = [], [], [], [], [], [], [], []
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        color = data['color'].to(device)
        pose_label = data['pose_segs'].to(device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(device)
        segmentation_label = data['label'].to(device)
        if 'expand' not in data.keys():
            data['expand'] = torch.ones_like(pc[:,0,0])
        expand_label = data['expand'].to(device)
        if 'center' not in data.keys():
            data['center'] = torch.zeros_like(pc[:,:,0])
        center_label = data['center'].to(device)
        t_start = time.time()
        pc_input = pc.permute(0, 2, 1)
        pred = model(pc_input, color)
        t_inference = time.time() - t_start
        segmentation_error, joint_error, drct_error, rotation_error, trans_error, viz_f = metric(
            pred, [pose_label, joint_label, segmentation_label, expand_label, center_label], mode="test")
        all_seg.append(segmentation_error)
        all_joint.append(joint_error)
        all_drct.append(drct_error)
        all_trans.append(trans_error)
        all_rotation.append(rotation_error)
        all_idx.append(data['idx'])
        all_time.append(t_inference)
        viz_f['idx'] = data['idx']
        all_viz.append(viz_f)
    mem_used_max_GB = torch.cuda.max_memory_allocated() / (1024*1024*1024)
    all_seg = torch.cat(all_seg, dim=0).detach().cpu()
    all_joint = torch.cat(all_joint, dim=0).detach().cpu()
    all_drct = torch.cat(all_drct, dim=0).detach().cpu()
    all_trans = torch.cat(all_trans, dim=0).detach().cpu()
    all_rotation = torch.cat(all_rotation, dim=0).detach().cpu()
    all_idx = torch.cat(all_idx, dim=0).detach().cpu()
    if all_idx.dim()==1:
        all_idx = all_idx.reshape(-1,1)
    all_time = torch.tensor(all_time)
    mean_seg, mean_joint, mean_drct, mean_trans, mean_rotation, mean_time = all_seg.mean(0), all_joint.mean(0), all_drct.mean(0), all_trans.mean(0), all_rotation.mean(0), all_time.mean()
    if all_joint.shape[-1] == 1:
        joint_5degree = all_drct < 5
        joint_10degree = all_drct < 10
        joint_5cm = all_joint < 0.5
        joint_10cm = all_joint < 1
        part_5degree = torch.logical_and(all_rotation[:,0] < 5, all_rotation[:,1] < 5)
        part_10degree = torch.logical_and(all_rotation[:,0] < 10, all_rotation[:,1] < 10)
        part_5cm = torch.logical_and(all_trans[:,0] < 0.5, all_trans[:,1] < 0.5)
        part_10cm = torch.logical_and(all_trans[:,0] < 1, all_trans[:,1] < 1)
        seg_50 = torch.logical_and(all_seg[:,0] > 0.50, all_seg[:,1] > 0.50)
        seg_75 = torch.logical_and(all_seg[:,0] > 0.75, all_seg[:,1] > 0.75)
    else:
        joint_5degree = torch.logical_and(all_drct[:,0] < 5, all_drct[:,1] < 5)
        joint_10degree = torch.logical_and(all_drct[:,0] < 10, all_drct[:,1] < 10)
        joint_5cm = torch.logical_and(all_joint[:,0] < 0.5, all_drct[:,1] < 0.5)
        joint_10cm = torch.logical_and(all_joint[:,0] < 1, all_drct[:,1] < 1)
        part_5degree = torch.logical_and(torch.logical_and(all_rotation[:,0] < 5, all_rotation[:,1] < 5), all_rotation[:,2] < 5)
        part_10degree = torch.logical_and(torch.logical_and(all_rotation[:,0] < 5, all_rotation[:,1] < 5), all_rotation[:,2] < 5)
        part_5cm= torch.logical_and(torch.logical_and(all_trans[:,0] < 0.5, all_trans[:,1] < 0.5), all_trans[:,2] < 0.5)
        part_10cm = torch.logical_and(torch.logical_and(all_trans[:,0] < 1, all_trans[:,1] < 1), all_trans[:,2] < 1)
        seg_50 = torch.logical_and(torch.logical_and(all_seg[:,0] > 0.50, all_seg[:,1] > 0.50), all_seg[:,2] > 0.50)
        seg_75 = torch.logical_and(torch.logical_and(all_seg[:,0] > 0.75, all_seg[:,1] > 0.75), all_seg[:,2] > 0.75)
    joint_5d5c = torch.logical_and(joint_5degree, joint_5cm).sum() / all_idx.shape[0]
    joint_5d10c = torch.logical_and(joint_5degree, joint_10cm).sum() / all_idx.shape[0]
    joint_10d5c = torch.logical_and(joint_10degree, joint_5cm).sum() / all_idx.shape[0]
    joint_10d10c = torch.logical_and(joint_10degree, joint_10cm).sum() / all_idx.shape[0]
    part_5d5c = torch.logical_and(part_5degree, part_5cm).sum() / all_idx.shape[0]
    part_5d10c = torch.logical_and(part_5degree, part_10cm).sum() / all_idx.shape[0]
    part_10d5c = torch.logical_and(part_10degree, part_5cm).sum() / all_idx.shape[0]
    part_10d10c = torch.logical_and(part_10degree, part_10cm).sum() / all_idx.shape[0]
    seg_50 = seg_50.sum() / all_idx.shape[0]
    seg_75 = seg_75.sum() / all_idx.shape[0]

    acc_score = part_10d10c + joint_10d10c + seg_50

    csv = torch.cat([all_idx, all_time.unsqueeze(-1), all_seg, all_joint, all_drct, all_rotation, all_trans], dim=-1)
    return csv, all_viz, acc_score


def save_vis(dataset_test, model,  device, logger, split="",save_path="", use_color=None):
    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        color = data['color'].to(device)
        pose_label = data['pose_segs'].to(device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(device)
        segmentation_label = data['label'].to(device)
        if 'expand' not in data.keys():
            data['expand'] = torch.ones_like(pc[:,0,0])
        expand_label = data['expand'].to(device)
        if 'center' not in data.keys():
            data['center'] = torch.zeros_like(pc[:,:,0])

        pc_input = pc.permute(0, 2, 1)
        pred_full_RandD = model.forward_test(pc_input)
        pred_recon = pred_full_RandD['pred_recon']
        recon_pc=pred_recon['recon_pc']
        os.makedirs(os.path.join(save_path, "viz_test"), exist_ok=True)

        decoded_pc_inv=pred_recon['recon_pc_inv'].permute(0, 2, 1)
        pc_at_inv = pred_recon['pc_at_inv'].permute(0, 2, 1)

        pc_cone =decoded_pc_inv.squeeze(0).cpu().numpy()
        pc_cone_fm_ori = pc_at_inv.squeeze(0).cpu().numpy()
        pc_rec = recon_pc.permute(0, 2, 1).squeeze(0).cpu().numpy()
        color=color.squeeze(0).cpu().numpy()

        write_color_pointcloud_as_ply(pc_cone,color=None, save_path=os.path.join(save_path, "viz_test", "{}_cone.ply".format(data['name'][0])))
        write_color_pointcloud_as_ply(pc_cone_fm_ori, color, save_path=os.path.join(save_path, "viz_test", "{}.ply".format(data['name'][0])))
        write_color_pointcloud_as_ply(data['pc'].squeeze(0).numpy(), color, save_path=os.path.join(save_path, "viz_test", "{}_ori.ply".format(data['name'][0])))


def write_color_pointcloud_as_ply(pc, color=None,save_path=""):
    pc = (pc -  pc.mean(0, keepdims=True))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)
    if color is None:
        color = np.ones_like(pc) * np.array([[0.5,0.5,0.5]])
    pcd.colors = o3d.utility.Vector3dVector(color)
    o3d.io.write_point_cloud(save_path, pcd)
    print(f"Segmented point cloud saved as: {save_path}")

def visualize_and_save_point_cloud(points, probs, save_path):
    probs = (probs / (probs.sum(dim=1, keepdim=True) + 1e-8)).cpu().numpy()

    labels = np.argmax(probs, axis=1)

    num_parts = probs.shape[1]
    cmap = plt.get_cmap("tab20")
    colors = cmap(labels % 20)[:, :3]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(save_path, pcd)
    print(f"Segmented point cloud saved as: {save_path}")


import torch
import torch.nn as nn
from pytorch3d import loss
import torch.nn.functional as F

class PART_SEG_loss(nn.Module):
    def __init__(self, opt):
        super(PART_SEG_loss, self).__init__()
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionCosine = F.cosine_similarity

    def part_recon_loss(self, pred_rd_full):
        pc, probs, part_recons = pred_rd_full['pc'], pred_rd_full['pc_seg'], pred_rd_full['part_recons']
        B, N, _ = pc.shape
        K = probs.shape[-1]

        recon_loss = 0.0
        for k in range(K):
            mask = probs[:,:,k]
            mask = mask / (mask.sum(dim=1, keepdim=True) + 1e-8)
            pc_part = torch.einsum('bn,bnd->bnd', mask, pc)
            recon_loss += self.criterionPCRecon(pc_part, part_recons[k])[0]

        return recon_loss / K

    def knn_smoothness_loss(self,pred_rd_full, k=10):
        pc = pred_rd_full['pc']
        probs = pred_rd_full['pc_seg']
        B, N, K = probs.shape

        dist = torch.cdist(pc, pc)

        knn_idx = dist.topk(k=k+1, dim=-1, largest=False).indices[:, :, 1:]

        idx_expanded = knn_idx.unsqueeze(-1).expand(-1, -1, -1, K)
        neighbor_probs = torch.gather(probs.unsqueeze(1).expand(B, N, N, K), 2, idx_expanded)

        center_probs = probs.unsqueeze(2).expand_as(neighbor_probs)

        smoothness = ((center_probs - neighbor_probs)**2).mean()
        return smoothness

    def entropy_loss(self, pred_rd_full):
        probs =pred_rd_full['pc_seg']
        entropy = torch.sum(-probs * torch.log(probs + 1e-8), dim=-1)
        avg_probs = probs.mean(dim=(0,1))
        diversity_loss = torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        return entropy.mean() + diversity_loss

    def prototype_separation_loss(self, pred_rd_full, margin=0.1, reduction="mean"):
        prototypes = pred_rd_full['prototypes']
        K, D = prototypes.shape
        protos = F.normalize(prototypes, dim=-1)

        sim = torch.matmul(protos, protos.T)
        mask = torch.eye(K, device=prototypes.device).bool()
        sim = sim.masked_fill(mask, 0.0)

        loss = torch.exp(sim).mean()

        return loss

    def canonical_consistency_loss(self, pred_rd_full):
        probs, pc, canon_points = pred_rd_full['pc_seg'], pred_rd_full['pc'], pred_rd_full['keypoints']
        B, N, K = probs.shape
        canon = canon_points.unsqueeze(0).unsqueeze(0)
        pc_exp = pc.unsqueeze(2)
        diff = ((pc_exp - canon)**2).sum(-1)
        return (probs * diff).mean()

    def anchor_reg_loss(self, pred_rd_full):
        learned_anchors, canon_targets = pred_rd_full['keypoints'], pred_rd_full['canon_targets']
        return torch.mean((learned_anchors - canon_targets)**2)

    def forward(self, pred_rd_full=None, pred_rd_partial=None):
        loss_name_list = {}
        loss_sum = 0.0
        loss_part_recon = self.part_recon_loss(pred_rd_full)
        loss_name_list['part_recon'] = loss_part_recon
        loss_sum += loss_part_recon

        loss_entropy = self.entropy_loss(pred_rd_full)*0.1
        loss_name_list['entropy'] = loss_entropy
        loss_sum += loss_entropy

        loss_knn_smoothness = self.knn_smoothness_loss(pred_rd_full, k=10)*0.05
        loss_name_list['knn_smooth'] = loss_knn_smoothness
        loss_sum += loss_knn_smoothness

        if 'prototypes' in pred_rd_full:
            loss_prototype_separation = self.prototype_separation_loss(pred_rd_full, margin=0.1, reduction="mean")*0.05
            loss_name_list['prototype_separation'] = loss_prototype_separation
            loss_sum += loss_prototype_separation

        loss_canonical_consistency = self.canonical_consistency_loss(pred_rd_full)*0.1
        loss_name_list['canonical_consistency'] = loss_canonical_consistency
        loss_sum += loss_canonical_consistency

        return loss_name_list, loss_sum
