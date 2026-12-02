from importlib import import_module
from SPConvNets.models.scapo_stage1 import build_model_from as build_model_from_full
from SPConvNets.models.scapo_stage2 import build_model_from
from SPConvNets.datasets.LightDataset import LightDataset
from SPConvNets.datasets.RealDataset import RealDataset
#from SPConvNets.datasets.MotionDatasetPartial import MotionDataset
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
from SPConvNets.models.seg_loss import KP_SEG_loss #Cross_loss
from SPConvNets.models.full_loss import Full_loss_simple,Full_loss
from SPConvNets.models.supp_loss_funcs import RotationLoss, OrthogonalLoss, u_chamfer_distance
from tensorboardX import SummaryWriter
import open3d as o3d
import matplotlib.pyplot as plt
from pytorch3d.ops import knn_points, knn_gather
import copy
# from SPConvNets.utils.pc.io import write_color_pointcloud_as_ply as wpp
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
EPS = 1e-10

class Trainer(vgtk.Trainer):
    def __init__(self, opt):
        """Trainer for modelnet40 classification. """
        super(Trainer, self).__init__(opt)

        self.summary.register(['Loss','kp_seg','kp_seg_cano','seg','seg_cano','cano_reco','cyc_loss','balance_diversity','joint_reg','prob_consis','kp_bones','centroid_separation','part_recon','entropy','base_var','as_seg','as_ang','ps','pj','pa'])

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
        # dataset = MotionDataset(
        #    npoints=1024,
        #    split='train',
        #    nmask=self.opt.equi_settings.nmasks,
        #    shape_type=self.opt.equi_settings.shape_type,
        #    args=self.opt,
        #    global_rot=1,
        # )
        # import pdb; pdb.set_trace()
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
        # dataset_test = MotionDataset(
        #    npoints=1024,
        #    split='test',
        #    nmask=self.opt.equi_settings.nmasks,
        #    shape_type=self.opt.equi_settings.shape_type,
        #    args=self.opt,
        #    global_rot=1,
        # )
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

        self.model_full = build_model_from_full(self.opt, param_outfile)
        self.model = build_model_from(self.opt, param_outfile)

        if self.opt.resume_path is not None:
            self.logger.log('Training', 'Loading full model from %s' % self.opt.resume_path)
            missing, unexpected = self.model_full.load_state_dict(torch.load(self.opt.resume_path), strict=False)
            missing, unexpected = self.model.load_state_dict(torch.load(self.opt.resume_path), strict=False)
            print("Missing keys:", missing)        # likely the new seg_head
            print("Unexpected keys:", unexpected)
            self.logger.log('Training', 'Rd model loaded!')

        pytorch_total_params = sum(p.numel() for p in self.model.parameters())
        pytorch_total_buffers = sum(p.numel() for p in self.model.buffers())
        self.logger.log("Training", "Total number of parameters: {}".format(pytorch_total_params))
        self.logger.log("Training", "Total number of buffers: {}".format(pytorch_total_buffers))

        self.model_full.eval()
        for param in self.model_full.parameters():
            param.requires_grad = False
        self.model.netRotation.eval()
        self.model.netEncoder.eval()
        self.model.netDecoder.eval()
        for param in self.model.netRotation.parameters():
            param.requires_grad = False
        for param in self.model.netEncoder.parameters():
            param.requires_grad = False
        for param in self.model.netDecoder.parameters():
            param.requires_grad = False
        # for param in self.model.body_rts3.parameters():
        #     param.requires_grad = False
        # for param in self.model.delta_shape.parameters():
        #     param.requires_grad = False
            
        # self.model.full_seg_net.eval()
        # self.model.full_keypoint_net.eval()
        # for param in self.model.full_seg_net.parameters():
        #     param.requires_grad = False
        # for param in self.model.full_keypoint_net.parameters():
        #     param.requires_grad = False
        # self.model.bones.requires_grad = False
        # self.model.skin_aux.requires_grad = False


        # for param in self.model.parameters():
        #     param.requires_grad = False
        # # Set the whole model to eval mode
        # self.model.eval()
        # # Step 2: Make self.delta_shape trainable again
        # for param in self.model.delta_shape.parameters():
        #     param.requires_grad = True
        # self.model.delta_shape.train()
        # for param in self.model.body_rts3.parameters():
        #     param.requires_grad = True
        # self.model.body_rts3.train()
        self.pseudo = None   # --s2_pseudo_seg: {instance name: (N,) int8 labels, -1 = ignore}
        if getattr(self.opt.model, 's2_pseudo_seg', ''):
            self.pseudo = torch.load(self.opt.model.s2_pseudo_seg)
            self.logger.log('Setup', f'pseudo-labels: {self.opt.model.s2_pseudo_seg} ({len(self.pseudo)} instances)')
        self.pjoint = None   # --s2_pseudo_joint: pseudo joint (pivot, axis) and synchronised angles per instance
        if getattr(self.opt.model, 's2_pseudo_joint', ''):
            J = torch.load(self.opt.model.s2_pseudo_joint)
            piv = J['pivot_cat_ds'] if getattr(self.opt.model, 's2_pj_cat', 1) else J['pivot_ds']
            self.pjoint = {'idx': {n: i for i, n in enumerate(J['names'])}, 'pj': torch.cat([piv, J['axis_ds']], -1).float(),
                           'pa': J['alpha'].float(), 'pcomp': J['comp'].long()}
            self.logger.log('Setup', f'pseudo joint: {self.opt.model.s2_pseudo_joint} ({len(J["names"])} instances)')
        self.profiled = 1 # 0

        for name, param in self.model.named_parameters():
            print(name, param.requires_grad)
        # import pdb; pdb.set_trace()
    def _setup_optim(self):
        self.logger.log('Setup', 'Setup optimizer!')
        # torch.autograd.set_detect_anomaly(True)
        # params,params_full, params_aux= self.model.get_optim_params()
        self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()),
                                    lr=self.opt.train_lr.init_lr,
                                    weight_decay=1e-8)
    
        self.lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                                                                self.optimizer,
                                                                T_max=self.opt.num_epochs,
                                                                eta_min=1e-6
                                                                )
        self.logger.log('Setup', 'Optimizer all-set!')

    def _setup_metric(self):

        self.metric_seg = PART_SEG_loss(self.model.opt,shape_type= self.opt.equi_settings.shape_type, noise_exist=self.opt.equi_settings.dataset_type == 'Real')
        self.metric_base_full= Full_loss(self.model.opt)
        self.metric_full = Full_loss_simple(self.model.opt)
  

    # For epoch-based training
    def epoch_step(self):
        # import pdb; pdb.set_trace()
        for it, data in tqdm(enumerate(self.dataset)):
            if self.opt.debug_mode == 'check_equiv':
                self._check_equivariance(data)
            else:
                self.timer.set_point('train_epoch')
                self._optimize(data)
        self.epoch_counter += 1

    # For iter-based training
    def step(self):
        try:
            data = next(self.dataset_iter)
            if data['pc'].shape[0] < self.opt.batch_size:
                raise StopIteration
        except StopIteration:
            # New epoch
            torch.cuda.empty_cache()
            self.epoch_counter += 1
            #print("[DataLoader]: At Epoch %d!"%self.epoch_counter)
            self.dataset_iter = iter(self.dataset)
            data = next(self.dataset_iter)

        if self.opt.debug_mode == 'check_equiv':
            self._check_equivariance(data)
        else:
            # import pdb; pdb.set_trace()
            self._optimize(data)
        self.iter_counter += 1

    def cos_sim(self, f1, f2):
        ### both bc(p)a
        f1_norm = torch.norm(f1, dim=1)
        f2_norm = torch.norm(f2, dim=1)
        cos_similarity = (f1 * f2).sum(1) / (f1_norm * f2_norm)
        return cos_similarity

    def _check_equivariance(self, data):
        self.model.eval()
        in_tensors = data['pc'].to(self.opt.device)
        in_label = data['label'].to(self.opt.device).reshape(-1)
        in_Rlabel = data['R_label'].to(self.opt.device) #if self.opt.debug_mode == 'knownatt' else None #!!!!
        in_R = data['R'].to(self.opt.device)
        feat_conv, x = self.model(in_tensors, in_Rlabel)
        pred, feat, x_feat = x
        n_anchors = feat.shape[-1]
        x_feat = x_feat.reshape(x_feat.shape[0], -1, n_anchors)

        in_tensors_ori = torch.matmul(in_tensors, in_R) # B*n*3, B*3*3
        feat_conv_ori, x_ori = self.model(in_tensors_ori, in_Rlabel)  # bn, bra, b[ca]
        pred_ori, feat_ori, x_feat_ori = x_ori
        n_anchors = feat_ori.shape[-1]
        x_feat_ori = x_feat_ori.reshape(x_feat_ori.shape[0], -1, n_anchors)

        trace_idx_ori = self.trace_idx_ori[in_Rlabel.flatten()] # ba
        trace_idx_ori_p = trace_idx_ori[:,None,None].expand_as(feat_conv_ori) #bcpa
        feat_conv_align = torch.gather(feat_conv, -1, trace_idx_ori_p)

        trace_idx_ori_global = trace_idx_ori[:,None].expand_as(x_feat_ori) #bca
        x_feat_align = torch.gather(x_feat, -1, trace_idx_ori_global)

        # self.logger.log('TestEquiv', f'feat_ori: {feat_ori.shape}, x_feat_ori: {x_feat_ori.shape}')
        # self.logger.log('TestEquiv', f'x_feat: {x_feat.shape}, x_feat_from_ori: {x_feat_from_ori.shape}')
        # self.logger.log('TestEquiv', f'in_Rlabel: {in_Rlabel}, in_R: {in_R}')

        cos_sim_before = self.cos_sim(feat_conv, feat_conv_ori)
        cos_sim_after = self.cos_sim(feat_conv_align, feat_conv_ori)

        self.logger.log('TestEquiv', f'per point cos before: {cos_sim_before}, after: {cos_sim_after}')

        cos_sim_before = self.cos_sim(x_feat, x_feat_ori)
        cos_sim_after = self.cos_sim(x_feat_align, x_feat_ori)
        self.logger.log('TestEquiv', f'global cos before: {cos_sim_before}, after: {cos_sim_after}')

    def _optimize(self, data):
        pc = data['pc'].to(self.opt.device)
        # if 'pc_cano' in data.keys():
        #     pc_cano = data['pc_cano'].to(self.opt.device)
        # else:
        #     pc_cano = None
        color = data['color'].to(self.opt.device)
        pose_label = data['pose_segs'].to(self.opt.device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(self.opt.device)
        segmentation_label = data['label'].to(self.opt.device)
        bdim = pc.shape[0]

        if self.profiled < 1:
            self.logger.log('Profile', f'in_tensors: {pc.shape}')
            # import pdb; pdb.set_trace()
            flops = FlopCountAnalysis(self.model, (pc, color))
            self.logger.log('Profile', f'flops: {flops.total()/ (1000**3)}')
            self.logger.log('Profile', f'flops.by_module(): {flops.by_module()}')
            self.profiled +=1
        # import pdb; pdb.set_trace()


        # input_list = self.model.online_data_augment(pc,label=segmentation_label)
        # pred_f_RandD, pred_f_RandD_can, pred_rd_lbs, pred_rd_lbs_can= self.model(input_list,mode="rd_lbs")
        
        with torch.no_grad():
            pred_rd_full = self.model_full.forward_full_base(pc.permute(0,2,1), mode='cross')  # to set the cano pc buffer
            if getattr(self.opt.model, 's1_rot', ''):    # per-scan frames of scripts/s1_reg.py
                self._apply_s1_rot(pred_rd_full, pc.permute(0, 2, 1), s1_rot_lookup(self.opt, data['name'], 'train'))
        input_list = self.model.online_data_augment(pred_rd_full['recon_pc'].permute(0, 2, 1).detach().clone(),label=segmentation_label,joint_label =joint_label, pose_label=pose_label, color=color)
        if self.pseudo is not None:
            input_list['pseudo_label'] = torch.stack([self.pseudo[nm] for nm in data['name']]).long().to(self.opt.device)
            self.model.ps_on = self.epoch_counter < getattr(self.opt.model, 's2_ps_end', 40)   # seeding phase
        if getattr(self.opt.model, 's2_sup_seg', 0):    # real-world SJ setting: training part labels
            sl = segmentation_label.long()
            if self.opt.equi_settings.dataset_type == 'Real':   # real-world labels: 0 = noise / background, parts 1..P
                sl = sl - 1
            input_list['pseudo_label'] = torch.where((sl >= 0) & (sl < self.opt.model.cross_seg_class), sl, torch.full_like(sl, -1))
            self.model.ps_on = self.epoch_counter < getattr(self.opt.model, 's2_ps_end', 40)
        if getattr(self.opt.model, 's2_sup_joint', 0):  # real-world SJ setting: training joint labels
            input_list['pj'] = joint_label.reshape(joint_label.shape[0], -1, 6).float()
        if self.pjoint is not None:
            ii = torch.tensor([self.pjoint['idx'][nm] for nm in data['name']])
            pj_ = self.pjoint['pj'][ii]
            input_list['pj'] = (pj_.unsqueeze(1) if pj_.dim() == 2 else pj_).to(self.opt.device)   # B,J,6
            input_list['pa'] = self.pjoint['pa'][ii].to(self.opt.device)
            input_list['pcomp'] = self.pjoint['pcomp'][ii].to(self.opt.device)
        pred_f_RandD, pred_f_RandD_can, pred_rd_lbs, pred_rd_lbs_can= self.model(input_list, pred_f_RandD = pred_rd_full,full_model=self.model_full, mode="rd_lbs")


        self.optimizer.zero_grad()
        
        self.model.as_on = self.epoch_counter >= getattr(self.opt.model, 's2_as_start', 0)  # warm-up without angle search
        loss_name_list, loss_seg = self.metric_seg(pred_rd_lbs, pred_rd_lbs_can)
   
        # # import pdb; pdb.set_trace()
        # loss_list_full, loss_full = self.metric_full(pred_f_RandD_can)
        # # import pdb; pdb.set_trace()
        # loss_list_full_can, loss_full_can = self.metric_base_full(pred_f_RandD)

        loss = loss_seg #+ loss_full_can  #* 0.8 + loss_full_can * 0.1 + loss_full*0.1
        # loss_name_list = {
        #     "loss_seg":loss_seg, 
        #     # "loss_full_can":loss_full_can, 
        #     # "loss_full":loss_full
        #     }
        # import pdb; pdb.set_trace()
        if torch.isnan(loss):
            self.logger.log('Training', 'detect Nan in loss, skip!')
            self.optimizer.zero_grad()
            return
        
        self.loss = loss #+ loss_cross
        self.loss.backward()
        #torch.nn.utils.clip_grad_norm_(self.model.parameters(), 32)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.)
        self.optimizer.step()

        # Log training stats

        # if self.epoch_counter % self.opt.log_freq  == 0:
        #     self.writer.add_scalar(tag='sum_loss', scalar_value=loss, global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='kp_seg', scalar_value=loss_list['kp_seg'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='kp_recon', scalar_value=loss_list['kp_recon'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='seg', scalar_value=loss_list['seg'], global_step=self.epoch_counter)
           
        #     self.writer.add_scalar(tag='seg', scalar_value=loss_cross_list['seg'], global_step=self.epoch_counter)
        #     # self.writer.add_scalar(tag='recon', scalar_value=loss_cross_list['recon'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='pd', scalar_value=loss_cross_list['pd'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='kp_seg', scalar_value=loss_cross_list['kp_seg'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='kp_recon', scalar_value=loss_cross_list['kp_recon'], global_step=self.epoch_counter)
        #     self.writer.add_scalar(tag='kp', scalar_value=loss_cross_list['kp'], global_step=self.epoch_counter)
        #     # self.writer.add_scalar(tag='feat', scalar_value=loss_cross_list['feat'], global_step=self.epoch_counter)


        self.summary.update({'Time': self.timer.reset_point('train_epoch')})
        log_info={
            'kp_seg':loss_name_list['kp_seg'],
            'kp_seg_cano':loss_name_list['kp_seg_cano'],
            'seg': loss_name_list['seg'],
            'seg_cano': loss_name_list['seg_cano'],
            'cano_reco':loss_name_list['cano_recon'],
            # 'kp_recon': loss_name_list['kp_recon'],
            'cyc_loss': loss_name_list['cyc_loss'],
            'joint_reg': loss_name_list['joint_reg'],
            # "frame_rigloss": loss_name_list["frame_rigloss"],
            'kp_bones': loss_name_list['kp_bones'],
            'balance_diversity': loss_name_list['balance_diversity'],
            'prob_consis': loss_name_list['prob_consis'],
            'part_recon': loss_name_list['part_recon'],
            'centroid_separation': loss_name_list['centroid_separation'],
            'entropy': loss_name_list['entropy'],
            'base_var': loss_name_list['base_var'],
            'as_seg': loss_name_list['as_seg'],
            'as_ang': loss_name_list['as_ang'],
            'ps': loss_name_list['ps'],
            'pj': loss_name_list['pj'],
            'pa': loss_name_list['pa'],
            'Loss': loss.item(),
        }
        self.summary.update(log_info)



    def _apply_s1_rot(self, pred_rd_full, pc_full, Rt):
        """--s1_rot: replace the Stage-1 R, t by the per-instance frame of scripts/s1_reg.py (s = R (x - t))."""
        rot = Rt[0].to(pred_rd_full['rot']); t = Rt[1].to(pred_rd_full['t']).reshape(pred_rd_full['t'].shape)
        pc_at_inv = torch.matmul(pc_full.permute(0, 2, 1) - t, rot.transpose(1, 2)).permute(0, 2, 1)
        pred_rd_full['rot'] = rot; pred_rd_full['t'] = t; pred_rd_full['recon_pc'] = pc_at_inv
        pr = pred_rd_full['pred_recon']; pr['rot'] = rot; pr['pc_at_inv'] = pc_at_inv; pr['t_vec'] = t
        pr['recon_pc'] = (torch.matmul(pr['recon_pc_inv'].permute(0, 2, 1), rot) + t).permute(0, 2, 1)

    def _print_running_stats(self, step):
        stats = self.summary.get()
        
        mem_used_max_GB = torch.cuda.max_memory_allocated() / (1024*1024*1024)
        torch.cuda.reset_peak_memory_stats()
        mem_str = f', Mem: {mem_used_max_GB:.3f}GB'

        self.logger.log('Training', f'{step}: {stats}'+mem_str)
        # self.summary.reset(['Loss', 'Pos', 'Neg', 'Acc', 'InvAcc'])

    def test_full(self, dataset=None):
        self.model.eval()
        self.metric_full.eval()
        self.metric_seg.eval()
        self.metric_base_full.eval()

        torch.cuda.reset_peak_memory_stats()
        best_model = False
        if dataset is None:
                dataset = self.dataset_test
        # import pdb; pdb.set_trace()
        with torch.no_grad():
            if not self.opt.model.save_vis:
                acc_score = val_full(
                    self.dataset_test,
                    self.dataset,
                    self.model,
                    self.metric_full,
                    self.opt.device,
                    self.logger,
                    use_color=self.color
                    )
            else:
                save_vis( 
                    self.dataset_test,
                    self.dataset,
                    self.model,
                    # self.metric,
                    self.opt.device,
                    self.logger,
                    split="test",
                    save_path= self.root_dir,
                    use_color=self.color)
                
            torch.cuda.empty_cache()
        if acc_score < self.best_acc or self.best_acc == 0:
                self.best_acc = acc_score
                best_model = True
        self.model.train()
        self.metric_seg.train()
        self.metric_full.train()
        self.metric_base_full.train()
        return best_model

    def test(self, dataset=None):
        self.model.eval()
        self.metric_full.eval()
        self.metric_seg.eval()
        self.metric_base_full.eval()

        torch.cuda.reset_peak_memory_stats()
        best_model = False
        if dataset is None:
                dataset = self.dataset_test
        # import pdb; pdb.set_trace()
        with torch.no_grad():
            if not self.opt.model.save_vis:
              
                csv, viz_file, acc_score = val(
                    self.dataset_test,
                    self.dataset,
                    self.model,
                    self.model_full,
                    self.metric_seg,
                    self.opt.device,
                    self.logger,
                    # self.root_dir,
                    )
               
            else:
                
                # self.select_support()
                # decode_average(
                #     self.dataset_test,
                #     # self.dataset,
                #     self.model,
                #     self.opt.model.cross_seg_class,
                #     self.opt.device,
                #     self.logger,
                #     # os.path.dirname(self.opt.resume_path).replace("ckpt",""),
                #     "log/model_full_lbs/{}".format(self.opt.equi_settings.shape_type),
                #     use_color=self.color,
                #     split="test") #opt.run_mode
                acc_score, csv = None, None
                save_vis( 
                    self.dataset_test,
                    self.dataset,
                    self.model,
                    # self.metric,
                    self.opt.device,
                    self.logger,
                    split="test",
                    save_path= self.root_dir,
                    use_color=self.color)
            # import pdb; pdb.set_trace()
            torch.cuda.empty_cache()
        if acc_score is not None and (acc_score > self.best_acc or self.best_acc == 0):
            self.best_acc = acc_score
            best_model = True
            self._save_csv(csv)
            # self._save_viz(viz_file)

        self.model.train()
        self.metric_seg.train()
        self.metric_full.train()
        self.metric_base_full.train()
        return best_model
        
    def train_iter(self):
        for i in range(self.opt.num_iterations+1):
            self.timer.set_point('train_iter')
            self.lr_schedule.step()
            self.step()
            # print({'Time': self.timer.reset_point('train_iter')})
            self.summary.update({'Time': self.timer.reset_point('train_iter')})

            if i % self.opt.log_freq == 0:
                if hasattr(self, 'epoch_counter'):
                    step = f'Epoch {self.epoch_counter}, Iter {i}'
                else:
                    step = f'Iter {i}'
                self._print_running_stats(step)
            if i > 0 and i % self.opt.save_freq == 0:
                self._save_network(f'Iter{i}')
                best_model = self.test_full()
                if best_model:
                    self.logger.log('Testing', 'Best model Update.')
                    self._save_network('best_full') #,path = os.path.join(self.root_dir, 'ckpt_f', save_filename))

    def train_epoch(self):
        for i in range(self.opt.num_epochs+1):
            self.lr_schedule.step()
            self.epoch_step()

            if i % self.opt.log_freq == 0:
                self._print_running_stats(f'Epoch {i}')

            if i > 0 and i % self.opt.save_freq == 0:
                self._save_network(f'Epoch{i}')
                # import pdb; pdb.set_trace()
                best_model = self.test_full()
                # import pdb; pdb.set_trace()
                if best_model:
                    self.logger.log('Testing', 'Best model Update.')
                    self._save_network('best')
                




def val_full(dataset_test, dataset_train, model, metric, device, logger, use_color=None):

    #Standardization Step
    #dataset_test.dataset.set_seed(0)
    criterionPCRecon = loss.chamfer_distance
    #Test Step
    all_trans=[]
    all_time=[]
    all_idx=[]
    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    # all_seg, all_joint, all_drct, all_trans, all_rotation, all_idx, all_time, all_viz = [], [], [], [], [], [], [], []
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        # if 'pc_cano' in data.keys():
        #     pc_cano = data['pc_cano'].to(device)
        # else:
        #     pc_cano = None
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
        #name = data['name']
        t_start = time.time()
        
        pc_input = pc.permute(0, 2, 1)
        # if use_color:
        #     pc_input = torch.cat([pc_input, color.permute(0,2,1)], dim=1)
        # pred_full_RandD=model.forward_test(pc_input, color, use_color=use_color)
        pred_full_RandD = model.forward_test_n(pc_input, seg_label=segmentation_label , pose_label=pose_label, joint_label=joint_label)
        pred_recon = pred_full_RandD['pred_recon']
        recon_pc = pred_recon['recon_pc']
        pc = pred_recon['pc']
        decoded_pc_inv=pred_recon['recon_pc_inv']
        pc_at_inv = pred_recon['pc_at_inv']

       
        trans_error = criterionPCRecon(pred_full_RandD["xyz_frame"], pred_full_RandD["xyz_frame_cyc"], batch_reduction=None)[0]
        inv_trans_error = trans_error #criterionPCRecon(pred_full_RandD['xyz_frame_cano'], pred_full_RandD['pc_cano'].unsqueeze(0), batch_reduction=None)[0]
        
        # trans_error = criterionPCRecon(recon_pc.permute(0, 2, 1), pc.permute(0, 2, 1), batch_reduction=None)[0] 
        # inv_trans_error = criterionPCRecon(decoded_pc_inv.permute(0, 2, 1), pc_at_inv.permute(0, 2, 1), batch_reduction=None)[0] 
        t_inference = time.time() - t_start
        # import pdb; pdb.set_trace()
        all_trans.append((trans_error+inv_trans_error).unsqueeze(1))
        all_time.append(t_inference)
        all_idx.append(data['idx'])
        # all_viz.append(viz_f)
    mem_used_max_GB = torch.cuda.max_memory_allocated() / (1024*1024*1024)
    # import pdb; pdb.set_trace()
    all_trans = torch.cat(all_trans, dim=0).detach().cpu()

    all_idx = torch.cat(all_idx, dim=0).detach().cpu()
    if all_idx.dim()==1:
        all_idx = all_idx.reshape(-1,1)
    all_time = torch.tensor(all_time)
    mean_trans, mean_time = all_trans.mean(0), all_time.mean()
    
    return mean_trans

_S1ROT = {}
def s1_rot_lookup(opt, names, split):
    """--s1_rot log/s1reg/<c>.pt (scripts/s1_reg.py): per-instance (R, t) by name within the split; None if not set."""
    f = getattr(opt, 's1_rot', '')
    if not f and not isinstance(getattr(opt, 'model', None), (str, type(None))):
        f = getattr(opt.model, 's1_rot', '')
    if not f:
        return None
    if f not in _S1ROT:
        d = torch.load(f)
        _S1ROT[f] = {sp: dict(zip(d[sp]['names'], zip(d[sp]['R'], d[sp]['t']))) for sp in ('train', 'test')}
    tab = _S1ROT[f][split]
    miss = [n for n in names if n not in tab]
    assert not miss, f'--s1_rot {f}: no frame for {miss[:3]} ({split})'
    return torch.stack([tab[n][0] for n in names]), torch.stack([tab[n][1] for n in names])

def val(dataset_test, dataset_train,model,model_full, metric, device, logger):

    #Standardization Step
    #dataset_test.dataset.set_seed(0)
    logger.log('Testing','Standardizating training set.')
    for it, data in enumerate(tqdm(dataset_train, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        if 'pc_cano' in data.keys():
            pc_cano = data['pc_cano'].to(device)
        else:
            pc_cano = None

        color = data['color'].to(device)
        pose_label = data['pose_segs'].to(device)
        joint_label = torch.cat([data['part_pv_point'], data['part_axis']], dim=-1).to(device)
        segmentation_label = data['label'].to(device)
        
        pc_input = pc.permute(0, 2, 1)
        model.s1_rot_cur = s1_rot_lookup(model.opt, data['name'], 'train')
        pred_full_RandD = model.forward_test_n(pc_input, seg_label=segmentation_label , pose_label=pose_label, joint_label=joint_label)
        # import pdb; pdb.set_trace()
        metric.forward_test(pred_rd_lbs=pred_full_RandD, label = [pose_label, joint_label, segmentation_label], mode="standardization")
        
        
        
    R_acc, T_acc = metric.standardization_ransac()
    # import pdb; pdb.set_trace()
    logger.log('Testing', 'RANSAC Rotation Completed with acc: ' + str(100 * R_acc))
    logger.log('Testing', 'RANSAC Translation Completed with acc: ' + str(100 * T_acc))
        
    #Test Step
    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    all_seg, all_joint, all_drct, all_trans, all_rotation, all_idx, all_time, all_viz = [], [], [], [], [], [], [], []
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        if 'pc_cano' in data.keys():
            pc_cano = data['pc_cano'].to(device)
        else:
            pc_cano = None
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
        #name = data['name']
        t_start = time.time()
       
        # pred = model(pc, color)
        # with torch.no_grad():
        #     pred_rd_full = model_full.forward_full_base(pc.permute(0,2,1), mode='cross')  # to set the cano pc buffer
        # input_list = model.online_data_augment(pred_rd_full['recon_pc'].permute(0, 2, 1).detach().clone(),label=segmentation_label,joint_label =joint_label, pose_label=pose_label, color=color)
        # pred_f_RandD, pred_f_RandD_can, pred_rd_lbs, pred_rd_lbs_can= model(input_list, pred_f_RandD = pred_rd_full,full_model=model_full, mode="rd_lbs")
        pc_input = pc.permute(0, 2, 1)
        model.s1_rot_cur = s1_rot_lookup(model.opt, data['name'], 'test')
        pred_full_RandD = model.forward_test_n(pc_input, seg_label=segmentation_label , pose_label=pose_label, joint_label=joint_label)
        
        t_inference = time.time() - t_start
        # segmentation_error, joint_error, drct_error, rotation_error, trans_error, viz_f = metric(
        #     pred, [pose_label, joint_label, segmentation_label, expand_label, center_label], mode="test")
        # import pdb; pdb.set_trace()
        segmentation_error, joint_error, drct_error, rotation_error, trans_error, viz_f = metric.forward_test(
            pred_rd_lbs=pred_full_RandD, label=[pose_label, joint_label, segmentation_label, expand_label, center_label], mode="test")
        # import pdb; pdb.set_trace()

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
    # 1 Joint, 2 Part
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
    # 2 Joint, 3 Part
    else:
        joint_5degree = torch.logical_and(all_drct[:,0] < 5, all_drct[:,1] < 5)
        joint_10degree = torch.logical_and(all_drct[:,0] < 10, all_drct[:,1] < 10)
        joint_5cm = torch.logical_and(all_joint[:,0] < 0.5, all_joint[:,1] < 0.5)
        joint_10cm = torch.logical_and(all_joint[:,0] < 1, all_joint[:,1] < 1)
        part_5degree = torch.logical_and(torch.logical_and(all_rotation[:,0] < 5, all_rotation[:,1] < 5), all_rotation[:,2] < 5)
        part_10degree = torch.logical_and(torch.logical_and(all_rotation[:,0] < 10, all_rotation[:,1] < 10), all_rotation[:,2] < 10)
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
    print("mean_seg:{}-mean_joint:{}-mean_drct:{}-mean_trans:{}-mean_rotation:{}-mean_time:{}".format(mean_seg, mean_joint, mean_drct, mean_trans, mean_rotation, mean_time ))
    csv = torch.cat([all_idx, all_time.unsqueeze(-1), all_seg, all_joint, all_drct, all_rotation, all_trans], dim=-1)
    return csv, all_viz, acc_score


def compute_part_iou(P_prob: torch.Tensor, P_gt: torch.Tensor, num_parts: int):
    """
    Compute per-part IoU given softmax probabilities and ground-truth labels.

    Args:
        P_prob: torch.Tensor of shape (N, K) - predicted probabilities.
        P_gt: torch.Tensor of shape (N,) - ground-truth part labels.
        num_parts: int - total number of parts (K).

    Returns:
        ious: torch.Tensor of shape (K,) with IoU for each part.
    """
    P_pred = P_prob.argmax(dim=1)  # (N,)
    ious = []

    for k in range(num_parts):
        pred_mask = (P_pred == k)
        gt_mask = (P_gt == k)

        intersection = torch.sum(pred_mask & gt_mask).float()
        union = torch.sum(pred_mask | gt_mask).float()

        if union == 0:
            iou = torch.tensor(float('nan'))  # or 1.0 if you want to ignore empty classes
        else:
            iou = intersection / union

        ious.append(iou)
        # import pdb;pdb.set_trace()

    return torch.stack(ious)  # (K,)


def save_vis(dataset_test, dataset_train, model,  device, logger, split="", save_path="", use_color=None):
    #Test Step
    logger.log('Testing','Running test set.')
    torch.cuda.reset_peak_memory_stats()
    all_seg, all_joint, all_drct, all_trans, all_rotation, all_idx, all_time, all_viz = [], [], [], [], [], [], [], []
    for it, data in enumerate(tqdm(dataset_test, miniters=100, maxinterval=600)):
        pc = data['pc'].to(device)
        # if 'pc_cano' in data.keys():
        #     pc_cano = data['pc_cano'].to(device)
        # else:
        #     pc_cano = None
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
        # inv_z, inv_z_p, eq_z, t_vec = model.netEncoder(pc)
        # rot_mat = model.netRotation(eq_z)
        # decoded_pc_inv, patches = model.netDecoder(inv_z)
        # recon_pc = (torch.matmul(decoded_pc_inv, rot_mat) + t_vec)
        pred_full_RandD = model.forward_test_n(pc_input, seg_label=segmentation_label , pose_label=pose_label, joint_label=joint_label)
        # pred_recon = pred_full_RandD['pred_recon']
        # pc_seg = pred_full_RandD['pc_seg']
        # pc_seg_cano = pred_full_RandD['pc_seg_cano']
        # pc_seg_cano_d = pred_full_RandD['pc_seg_d']
        pc_seg_cano_ori = pred_full_RandD['pc_seg_ori']
        # recon_pc=pred_recon['recon_pc']
        os.makedirs(os.path.join(save_path, "viz_test"), exist_ok=True)

        # decoded_pc_inv=pred_recon['recon_pc_inv'].permute(0, 2, 1)
        # pc_at_inv = pred_recon['pc_at_inv'].permute(0, 2, 1)

        # xyz_frame_cyc = pred_full_RandD["xyz_frame_cyc"]

        # pc_cone =decoded_pc_inv[:1,...].squeeze(0).cpu().numpy()  # (1024,3)
        # pc_cone_fm_ori = pc_at_inv[:1,...].squeeze(0).cpu().numpy()

        # pc_prior_cone =decoded_pc_inv[1:,...].squeeze(0).cpu().numpy()  # (1024,3)
        # pc_prior_cone_fm_ori = pc_at_inv[1:,...].squeeze(0).cpu().numpy()
        # pc_rec = recon_pc.permute(0, 2, 1).squeeze(0).cpu().numpy()
        color = color.squeeze(0).cpu().numpy()
        # import pdb;pdb.set_trace()
        pc_label = F.one_hot(data['label'], num_classes=2).squeeze(0).float() # (N, K)
        labels = pc_label / (pc_label.sum(dim=0, keepdim=True) + 1e-8)
        keypoints_gt = torch.matmul(labels.T,data['pc'].squeeze(0)) # (K,3)

        keypoints_cano_gt = torch.matmul(labels.T,pred_full_RandD['xyz_frame_cano'].squeeze(0).cpu()) # (K,3)


        iou=compute_part_iou(P_prob = pred_full_RandD['pc_seg'].cpu().squeeze(0), P_gt=data['label'], num_parts=pc_label.shape[-1])
        # import pdb; pdb.set_trace()
        visualize_and_save_point_cloud(pred_full_RandD['xyz_frame_cano'].squeeze(0).cpu().numpy(), pc_label, os.path.join(save_path,  "viz_test", "{}_cano_seg_gt.ply".format(data['name'][0])),centroids = keypoints_cano_gt, joints= pred_full_RandD['pc_joint_gt'][...,:3].squeeze(0).cpu().numpy(),joint_dirs=pred_full_RandD['pc_joint_gt'][...,3:].squeeze(0).cpu().numpy())
        visualize_and_save_point_cloud(pred_full_RandD['xyz_frame_cano'].squeeze(0).cpu().numpy(), pred_full_RandD['pc_seg_cano'].squeeze(0), os.path.join(save_path,  "viz_test", "{}_cano_seg.ply".format(data['name'][0])),centroids=pred_full_RandD['keypoints_cano_2'].squeeze(0).cpu().numpy(), joints=pred_full_RandD['part_pv_point'].squeeze(0).cpu().numpy())
        
        visualize_and_save_point_cloud(pred_full_RandD['pc_cano'].cpu().numpy(), pc_seg_cano_ori.squeeze(0), os.path.join(save_path,  "viz_test", "{}_shape_prior.ply".format(data['name'][0])),centroids=pred_full_RandD['keypoints_cano_2'].squeeze(0).cpu().numpy(), joints=pred_full_RandD['part_pv_point_c'].squeeze(0).cpu().numpy(),joint_dirs=pred_full_RandD['part_direction_c'].squeeze(0).cpu().numpy())
        visualize_and_save_point_cloud(pred_full_RandD['xyz_frame_cano_d'].squeeze(0).cpu().numpy(), pred_full_RandD['pc_seg_2'].squeeze(0), os.path.join(save_path,  "viz_test", "{}_dfm_seg.ply".format(data['name'][0])),centroids=pred_full_RandD['keypoints_2'].squeeze(0).cpu().numpy(), joints=pred_full_RandD['part_pv_point_c'].squeeze(0).cpu().numpy(),joint_dirs=pred_full_RandD['part_direction_c'].squeeze(0).cpu().numpy())
        # visualize_and_save_point_cloud(pred_full_RandD['xyz_frame_cano_d'].squeeze(0).cpu().numpy(), pc_seg_cano_d.squeeze(0), os.path.join(save_path,  "viz_test", "{}_cano_seg_dfm.ply".format(data['name'][0])),centroids=pred_full_RandD['keypoints_cano_d'].squeeze(1).cpu().numpy(), joints=pred_full_RandD['part_pv_point_c'].cpu().numpy())
        visualize_and_save_point_cloud(data['pc'].squeeze(0).numpy(), pc_label, os.path.join(save_path,  "viz_test", "{}_ori_gt.ply".format(data['name'][0])),centroids=  keypoints_gt, joints= data['part_pv_point'].squeeze(0).numpy())

        visualize_and_save_point_cloud(pred_full_RandD['xyz_frame'].squeeze(0).cpu().numpy(), pc_label, os.path.join(save_path,  "viz_test", "{}_seg_gt.ply".format(data['name'][0])),centroids= pred_full_RandD['keypoints'].squeeze(0).cpu().numpy(), joints=pred_full_RandD['pc_joint_gt'][...,:3].squeeze(0).cpu().numpy(),joint_dirs=pred_full_RandD['pc_joint_gt'][...,3:].squeeze(0).cpu().numpy())
        visualize_and_save_point_cloud(pred_full_RandD['xyz_frame'].squeeze(0).cpu().numpy(), pred_full_RandD['pc_seg'].squeeze(0), os.path.join(save_path,  "viz_test", "{}_seg.ply".format(data['name'][0])), centroids= pred_full_RandD['keypoints_cano'].squeeze(0).cpu().numpy(), joints=pred_full_RandD['part_pv_point'].squeeze(0).cpu().numpy(),joint_dirs=pred_full_RandD['part_direction'].squeeze(0).cpu().numpy())
        
        write_color_pointcloud_as_ply(pred_full_RandD["xyz_frame_cyc"].squeeze(0).cpu().numpy(),  color, os.path.join(save_path,  "viz_test", "{}_cyc.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(pred_full_RandD["xyz_frame_cyc"].squeeze(0).cpu().numpy(), color, os.path.join(save_path,  "viz_test", "{}_cyc.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(pc_cone, color, os.path.join(save_path, "viz_test", "{}_cone.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(pc_cone_fm_ori, color, os.path.join(save_path, "viz_test", "{}.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(pc_prior_cone, color, os.path.join(save_path, "viz_test", "{}_cone_prior.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(pc_prior_cone_fm_ori, color, os.path.join(save_path, "viz_test", "{}_prior.ply".format(data['name'][0])))
        # write_color_pointcloud_as_ply(data['pc'].squeeze(0).numpy(), color, os.path.join(save_path, "viz_test", "{}_ori.ply".format(data['name'][0])))

        # import pdb; pdb.set_trace()
        # wpp(colored_pc, os.path.join(os.path.join(save_path, "viz"), "%d_cone.ply"%(it)), use_color=True)

# def write_color_pointcloud_as_ply(pc, color,save_path):
#     pc = (pc -  pc.mean(0, keepdims=True))
#     mean_center_distance = np.linalg.norm(pc, axis=-1).mean()
#     #print(instance_file['idx'].item(), mean_center_distance)
#     pc_nor = pc / mean_center_distance * 0.25
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(pc_nor)
#     pcd.colors = o3d.utility.Vector3dVector(color) 
#     o3d.io.write_point_cloud(save_path, pcd)

def get_rotation_matrix_from_two_vectors(vec1, vec2):
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)
    v = np.cross(vec1, vec2)
    c = np.dot(vec1, vec2)
    s = np.linalg.norm(v)

    if s == 0:
        return np.eye(3)  # no rotation needed

    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

    R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
    return R


def write_color_pointcloud_as_ply(pc, color=None,save_path=""):
    pc = (pc -  pc.mean(0, keepdims=True))
    # mean_center_distance = np.linalg.norm(pc, axis=-1).mean()
    #print(instance_file['idx'].item(), mean_center_distance)
    # pc_nor = pc / mean_center_distance * 0.25
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)
    if color is None:
        color = np.ones_like(pc) * np.array([[0.5,0.5,0.5]])
    # import pdb; pdb.set_trace()
    pcd.colors = o3d.utility.Vector3dVector(color)
    o3d.io.write_point_cloud(save_path, pcd)

def visualize_and_save_point_cloud(points, probs, save_path,centroids=None, joints=None, joint_dirs=None):
    """
    Visualize and save a point cloud with part segmentation probabilities (torch version).
    
    Args:
        points (torch.Tensor): (N, 3) tensor of xyz coordinates.
        probs (torch.Tensor): (N, C) tensor of part segmentation probabilities.
        filename (str): File name to save the segmented point cloud.
    """
    # Step 1: Predict the most likely part label for each point
    probs = (probs / (probs.sum(dim=1, keepdim=True) + 1e-8)).cpu().numpy()
 
    labels = np.argmax(probs, axis=1)

    # Step 2: Convert points to numpy
    # points_np = points.cpu().numpy()

    # Step 3: Generate colors based on predicted labels
    num_parts = probs.shape[1]
    cmap = plt.get_cmap("tab20")  # Up to 20 colors
    colors = cmap(labels % 20)[:, :3]  # Map labels to colors


    if centroids is not None:
        # import pdb;pdb.set_trace()
        points = np.vstack([points, centroids])  # (N+K, 3)
        # Assign colors: gray for point cloud, red for centroids
        colors = np.vstack([
            colors,   # gray for pc
            np.tile(np.array([[1.0, 0.0, 0.0]]), (centroids.shape[0], 1))  # red for centroids
        ])
        print(centroids)
    if joints is not None: 
        points = np.vstack([points, joints])  # (N+K, 3)
        # Assign colors: gray for point cloud, red for centroids
        colors = np.vstack([
            colors,   # gray for pc
            np.tile(np.array([[0.0, 1.0, 0.0]]), (joints.shape[0], 1))  # red for centroids
        ])
  
    # import pdb;pdb.set_trace()
    if joint_dirs is not None:
        i = 0
        for pivot, direction in zip(joints, joint_dirs):
            direction = direction / (np.linalg.norm(direction) + 1e-6)  # normalize
            # Arrow along X-axis
            arrow_length = 1.0    
            arrow = o3d.geometry.TriangleMesh.create_arrow(
                cylinder_radius=0.02, cone_radius=0.04,
                cylinder_height= arrow_length * 0.95, cone_height= arrow_length * 0.05
            )

            # Define rotation from x-axis to desired axis
            axis_dir = direction #np.array([0, 1, 0])  # e.g., y-axis
            default_axis = np.array([0, 0, 1])  # default arrow direction
            rotation_matrix = get_rotation_matrix_from_two_vectors(default_axis, axis_dir)

            arrow.paint_uniform_color([1.0, 0.5, 0.5])  # red arrow
            arrow.rotate(rotation_matrix, center=False)
            arrow.translate(pivot)  # set pivot

            o3d.io.write_triangle_mesh(save_path.replace('.ply',"_joint_directions_{}.ply".format(i)), arrow)
            i = i + 1
    # Step 4: Create the point cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Step 5: Save the point cloud
    o3d.io.write_point_cloud(save_path, pcd)
    print(f"Segmented point cloud saved as: {save_path}")

    # Step 6: Visualize the point cloud
    # o3d.visualization.draw_geometries([arrow, pcd])


# import torch
import torch.nn as nn
from pytorch3d import loss
from pytorch3d.ops import knn_points, knn_gather



def project_to_rotation_matrix(R):
    """
    Ensure R is a valid rotation matrix via orthogonalization using SVD.
    Args:
        R: [B, J, 3, 3]
    Returns:
        R_orth: [B, J, 3, 3]
    """
    U, _, Vh = torch.linalg.svd(R)
    R_orth = torch.matmul(U, Vh)
    # Fix possible reflection due to SVD sign ambiguity
    det = torch.det(R_orth).unsqueeze(-1).unsqueeze(-1)
    R_orth = torch.where(det < 0, -R_orth, R_orth)
    return R_orth


def rotation_matrix_to_angle_axis(R):
    """
    Convert rotation matrix to (axis, angle, axis*angle vector).
    Args:
        R: [B, J, 3, 3]
    Returns:
        axis: [B, J, 3] - unit rotation axis
        theta: [B, J] - rotation angle (radians)
        axis_angle: [B, J, 3] - axis * angle
    """
    B, J = R.shape[:2]
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    theta = torch.acos(cos_theta)

    rx = R[..., 2, 1] - R[..., 1, 2]
    ry = R[..., 0, 2] - R[..., 2, 0]
    rz = R[..., 1, 0] - R[..., 0, 1]
    axis = torch.stack([rx, ry, rz], dim=-1)
    axis_norm = torch.norm(axis, dim=-1, keepdim=True) + 1e-8
    axis = axis / axis_norm

    # Handle near-identity rotations (avoid NaN)
    axis[torch.isnan(axis)] = 0.0
    theta = torch.where(theta.isnan(), torch.zeros_like(theta), theta)

    axis_angle = axis * theta.unsqueeze(-1)
    return axis, theta, axis_angle


def compute_joint_pivots_stable(R_j, t_j, reg_lambda=1e-3):
    """
    Compute joint pivots p_j stably from SE(3) transformations.
    Args:
        R_j: [B, J, 3, 3]
        t_j: [B, J, 3, 1]
    Returns:
        p_j: [B, J, 3] joint pivots
    """
    B, J = R_j.shape[:2]
    I = torch.eye(3, device=R_j.device).view(1, 1, 3, 3)
    A = R_j - I
    AT = A.transpose(-1, -2)
    # import pdb; pdb.set_trace()
    # Regularized least squares solve: (AᵀA + λI)p = Aᵀt
    reg_term = reg_lambda * I
    lhs = torch.matmul(AT, A) + reg_term
    rhs = torch.matmul(AT, t_j)
    p_j = torch.linalg.solve(lhs, rhs).squeeze(-1)  # [B, J, 3]
    return p_j


def extract_full_joint_params(T_j, reg_lambda=1e-3):
    """
    Extract all joint parameters from SE(3) transforms.
    Args:
        T_j: [B, J, 3, 4] transformation matrix (R|t)
    Returns:
        p_j: [B, J, 3] - joint pivot (rotation center)
        a_j: [B, J, 3] - unit joint axis
        θ_j: [B, J] - rotation angle
        axis_angle: [B, J, 3] - axis * angle vector
    """
    R_j = T_j[..., :3, :3]
    t_j = T_j[..., :3, 3:] if T_j.shape[-1] == 4 else T_j[..., :3, -1].unsqueeze(-1)

    # 1️⃣ Ensure orthogonality
    R_j = project_to_rotation_matrix(R_j)

    # 2️⃣ Get rotation axis + angle
    a_j, θ_j, axis_angle = rotation_matrix_to_angle_axis(R_j)
    # import pdb; pdb.set_trace()
    # 3️⃣ Get joint pivot (stable)
    p_j = compute_joint_pivots_stable(R_j, t_j, reg_lambda=reg_lambda)

    return a_j, θ_j,p_j,  axis_angle

from sklearn.decomposition import PCA

def estimate_target_dir_pca(points):
    """
    Estimate dominant direction from a point cluster using PCA.

    Args:
        points: Tensor or ndarray of shape [N, 3], points in local region (e.g., part boundary or moved region)

    Returns:
        direction: Tensor [3], unit vector (principal axis)
    """
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()
    
    pca = PCA(n_components=1)
    pca.fit(points)
    dir_vector = pca.components_[0]  # [3]
    return torch.tensor(dir_vector, dtype=torch.float32)

from vgtk.functional.rotation import so3_mean
from SPConvNets.utils.lietorch import ExpSO3, drct_rotation

class PART_SEG_loss(nn.Module):
    def __init__(self, opt,shape_type= None, noise_exist=False):
        super(PART_SEG_loss, self).__init__()
        # real-world data: label 0 = background / detection noise, parts are 1..P (OP-Align protocol)
        self.noise_exist = noise_exist
        self.opt = opt
        self.criterionPCRecon = loss.chamfer_distance
        self.criterionMSE = nn.MSELoss()
        self.criterionCosine = F.cosine_similarity
        # self.criterionROT = RotationLoss(device=opt.base_device, which_metric=opt.partial_which_rot_metric)
        self.criterionOrtho = OrthogonalLoss(device=opt.base_device, which_metric=opt.partial_which_ortho_metric)
        self.standardization_list = []
        self.register_buffer("mean_rotation", torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(opt.cross_seg_class,1,1))
        self.register_buffer("mean_translation", torch.zeros(3, dtype=torch.float32).unsqueeze(0).repeat(opt.cross_seg_class,1))
        self.shape_type = shape_type
        # import pdb;pdb.set_trace()
     # keypoints extracted should be better in the center of its support region
    # def cal_kp_seg_loss(self, pred_rd_lbs, min_support_pixels=20):
        
     
        # pc_seg_probs = F.one_hot(pred_rd_lbs['pc_seg_gt'], num_classes=pred_rd_lbs['pc_seg_s'].shape[-1]).float()
        # B, N, K = pc_seg_probs.shape
        # keypoints = pred_rd_lbs['keypoints'][:B]
        # pc_xyz = pred_rd_lbs['xyz_frame'][:B]
        # # Number of points supporting each keypoint (soft assignment)
        # kp_support = pc_seg_probs.sum(dim=1)  # (B, K)

        # # Weighted center for each part (keypoint)
        # weighted_center = torch.einsum('bnk,bnd->bkd', pc_seg_probs, pc_xyz)  # (B, K, 3)
        # safe_support = kp_support.clamp(min=EPS).unsqueeze(-1)  # (B, K, 1)
        # center = weighted_center / safe_support  # (B, K, 3)
        # # import pdb;pdb.set_trace()
        # # Squared distance between keypoint and its center
        # dist_sq = ((keypoints - center) ** 2).sum(dim=-1)  # (B, K)

        # # Mask for sufficient support
        # valid_mask = (kp_support >= min_support_pixels).float()  # (B, K)

        # if valid_mask.sum() == 0:
        #     return torch.tensor(0.0, dtype=dist_sq.dtype, device=dist_sq.device)

        # # Apply mask and average
        # loss = (dist_sq * valid_mask).sum() / valid_mask.sum()
        # return loss
    def _kp_seg_weights(self, pred):
        """Part weights for L_kp-seg: predicted soft part weights."""
        return {'pc_seg_full': F.softmax(pred['pc_logits'], dim=-1).detach()}

    def cal_kp_seg_loss(self,xyz_frame, keypoints,pc_logits, pc_seg_gt=None, pc_seg_full=None, min_support_pixels=20):
        # # import pdb; pdb.set_trace()
        if pc_seg_gt is not None:
            B = pc_seg_gt.shape[0] #pred_rd_lbs['pc_seg_gt'].shape[0]
            pc_seg_s = pc_seg_gt #pred_rd_lbs['pc_seg_gt']
            P_ = pc_logits.shape[-1]
            # real-world labels: 0 = background, 1..P = parts -> background rows all-zero
            pc_seg_full = (F.one_hot(pc_seg_s, num_classes=P_ + 1)[..., 1:] if pc_seg_s.max() >= P_
                           else F.one_hot(pc_seg_s, num_classes=P_)).float()
        kp_full = keypoints #pred_rd_lbs['keypoints']
        
        recon_pc_full = xyz_frame #pred_rd_lbs['xyz_frame']#[:B]  # bs x nofP x 3
        bs, nofP, nofKP = pc_seg_full.shape
        if kp_full.dim() == 2:
            kp_full = kp_full.unsqueeze(0).repeat(bs, 1, 1)  # (B,N,3)
        kp_support_pixel_num_full = torch.sum(pc_seg_full.detach(), dim=1)  # soft arrangement, bs x nofkp
        # bs x nfkp x 3
        kp_seg_full_loss = []
        pc_seg_center_full = (pc_seg_full.permute(0, 2, 1) @ recon_pc_full)  # bs  nofKP x 3

        # import pdb;pdb.set_trace()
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


    
    def part_recon_loss(self, pred_rd_lbs):
        """
        pc: (B, N, 3) input cloud
        probs: (B, N, K) segmentation
        part_recons: list of K tensors (B, M, 3), reconstructed parts
        """
        pc = pred_rd_lbs["xyz_frame"]
        pc_cano = pred_rd_lbs["pc_cano"]
        masks = pred_rd_lbs['pc_seg_s']
        masks_cano=pred_rd_lbs['pc_seg_ori']
        # probs_ori = pred_rd_lbs['pc_seg_ori']
        # prototype_parts =pred_rd_lbs['part_recons']
        # pc_can, probs_can = pred_rd_lbs_can['xyz_frame'], pred_rd_lbs_can['pc_seg']
        B, N, _ = pc.shape
        K = masks.shape[-1]


        # Disable reduction so we can apply weights manually
        cdist, _ = self.criterionPCRecon(
            pc,         # (B, N, 3)
            pc_cano.unsqueeze(0).repeat(B,1,1),        # (B, M, 3)
            batch_reduction=None,
            point_reduction=None
        )  # Returns (B, N) and (B, M)

        cdist_c, _ = self.criterionPCRecon(
            pc_cano.unsqueeze(0).repeat(B,1,1),        # (B, M, 3)
            pc,         # (B, N, 3)
            batch_reduction=None,
            point_reduction=None
        )  # Returns (B, N) and (B, M)
        # import pdb;pdb.set_trace()
        loss_per_part = []
        loss_per_part_c = []
        recon_loss = 0.0
        for k in range(K):
            weights = masks[:, :, k]  # (B, N)
            # import pdb;pdb.set_trace()
            # Apply weights to the per-point Chamfer distances
            weighted_loss = (cdist[k] * weights).sum(dim=1) / (weights.sum(dim=1) + EPS)  # (B,)

            weights_c = masks_cano[:, :, k]  # (B, N)
            # Apply weights to the per-point Chamfer distances
            weighted_c_loss = (cdist_c[k] * weights_c).sum(dim=1) / (weights_c.sum(dim=1) + EPS)  # (B,)
            loss_per_part.append(weighted_loss)
            loss_per_part_c.append(weighted_c_loss) 
        loss_per_part = torch.stack(loss_per_part, dim=1)
        loss_per_part_c = torch.stack(loss_per_part_c, dim=1)
        recon_loss = loss_per_part.mean() + loss_per_part_c.mean()
       
        return recon_loss 

    
    def knn_smoothness_loss(self,pred_rd_full, k=10):
        """
        pc: (B, N, 3)  - point cloud coordinates
        probs: (B, N, K) - predicted probabilities
        """
        pc = pred_rd_full['xyz_frame']
        probs = pred_rd_full['pc_seg']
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
    
    def cal_kp_recon_loss(self, pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        recon_pc_full = pred_rd_full['xyz_frame']
        if kp_full.dim() == 2:
            bs=recon_pc_full.shape[0]
            kp_full=kp_full.unsqueeze(0).repeat(bs, 1, 1)
        # import pdb;pdb.set_trace()
        loss_kp_recon_full, _ = self.criterionPCRecon(kp_full, recon_pc_full)
        
        return loss_kp_recon_full

    def cal_seg_loss(self,pred_rd_full):
        kp_full = pred_rd_full['keypoints']
        pc_seg_full = torch.softmax(pred_rd_full['pc_logits'], dim=-1)  # bs x nofP x nofkp
        recon_pc_full = pred_rd_full['xyz_frame'].detach().clone()  # bs x nofP x 3
        
        distance = torch.cdist(recon_pc_full,kp_full)
        dis,dis_idx = torch.topk(distance,k=1,dim = -1,largest= False)
        gt_pc_seg = F.one_hot(dis_idx.squeeze(-1))
        # import pdb; pdb.set_trace()
        loss_seg = torch.mean((pc_seg_full - gt_pc_seg.detach())*(pc_seg_full - gt_pc_seg.detach()))
        
        return loss_seg, pc_seg_full # + loss_seg_can + loss_seg_con
    

    def centroid_separation_loss(self, pred_rd_lbs_can, margin=0.3):
        """
        centroids: Tensor of shape (B,K, 3)
        margin: minimum desired distance between centroids
        """
        centroids = pred_rd_lbs_can['keypoints']
        
        if centroids.dim() <3:
            centroids=centroids.unsqueeze(0)
        B, K, _ = centroids.shape

        # Compute pairwise distances for each batch element: (B, K, K)
        dist = torch.cdist(centroids, centroids, p=2)  # Euclidean

        # Mask out diagonal entries (self-distances)
        # Create batch-compatible mask to ignore diagonal (self-distances)
        eye = torch.eye(K, device=centroids.device).bool()         # (K, K)
        mask = ~eye.unsqueeze(0).expand(B, -1, -1)                 # (B, K, K)
       
        # Apply mask to ignore diagonal, get only off-diagonal distances
        valid_dists = dist[mask].view(B, K, K - 1)  # (B, K, K-1)

        # Penalize distances smaller than the margin
        repulsion_loss = torch.clamp(margin - valid_dists, min=0.0).mean()
        # import pdb; pdb.set_trace()
        return repulsion_loss

    def batch_rotation_diversity_loss(self,R_all):
        """
        R_all: (B, K, 3, 3) - Part rotations per instance
        Returns: scalar loss encouraging each part rotation to differ from others (within each instance)
        """
        B, K, _, _ = R_all.shape
        loss = 0.0

        for b in range(B):
            for i in range(K):
                for j in range(i + 1, K):
                    # Frobenius norm between R_i and R_j for same instance
                    diff = R_all[b, i] - R_all[b, j]
                    dist = torch.norm(diff, p='fro')
                    loss += torch.exp(-dist)  # closer → larger penalty

        # Normalize by number of pairs and batch
        num_pairs = K * (K - 1) / 2
        return loss / (B * num_pairs)

    def balance_diversity_loss(self, pred_rd_full,P=None, eps=1e-8, lambda_bal=10, lambda_div=10):
        """
        P: (B,N,K) softmax probabilities
        Returns scalar loss that encourages balanced and diverse part assignments
        """
        if P is None:
            P = pred_rd_full['pc_seg']
        B, N, K = P.shape
        # ----- Diversity loss (encourages each point to use all parts) -----
        # e.g., across points, average over batch
        point_usage = P.mean(dim=0)                    # [N, K]
        entropy_div = -(point_usage * torch.log(torch.clamp(point_usage, min=eps))).sum(dim=-1).mean()
        loss_div = -entropy_div  # maximize entropy → encourage part usage diversity

        loss = lambda_div * loss_div #loss_ent + lambda_bal * loss_bal+ 
        return loss


    def soft_part_rigidity_loss(self, pred_rd_lbs_can):
        """
        X_mean: [B, N1, 3] - canonical shape
        S_mean_logits: [B, N1, P] - logits for mean shape
        X_inst: [B, N2, 3] - deformed instance shape
        S_inst_logits: [B, N2, P] - logits for instance shape
        """
        from pytorch3d.loss import chamfer_distance
        B = pred_rd_lbs_can["xyz_frame"].shape[0]
        X_inst = pred_rd_lbs_can["xyz_frame"]
        X_mean = pred_rd_lbs_can["pc_cano"].unsqueeze(0).expand(B, -1, -1)
        S_inst_logits = pred_rd_lbs_can['pc_seg']
        S_mean_logits = pred_rd_lbs_can['pc_seg_ori'].expand(B, -1, -1)

        # B, N1, _ = X_mean.shape
        N2 = X_inst.shape[1]
        num_parts = S_mean_logits.shape[-1]
        # Softmax over logits
        S_mean = F.softmax(S_mean_logits, dim=-1)  # [B, N1, P]
        S_inst = F.softmax(S_inst_logits, dim=-1)  # [B, N2, P]

        total_loss = 0.0

        for p in range(num_parts):
            # Part weights
            w_mean = S_mean[:, :, p].unsqueeze(-1)  # [B, N1, 1]
            w_inst = S_inst[:, :, p].unsqueeze(-1)  # [B, N2, 1]

            # Weight the point sets
            Xp_mean = X_mean * w_mean              # [B, N1, 3]
            Xp_inst = X_inst * w_inst              # [B, N2, 3]

            # Compute Chamfer distance for part-p
            # Use mask to avoid empty parts
            valid_mask_mean = (w_mean.squeeze(-1) > 0.01)
            valid_mask_inst = (w_inst.squeeze(-1) > 0.01)
            # import pdb; pdb.set_trace()
            for b in range(B):
                if valid_mask_mean[b].any() and valid_mask_inst[b].any():
                    d, _ = chamfer_distance(
                        Xp_mean[b][valid_mask_mean[b]].unsqueeze(0), 
                        Xp_inst[b][valid_mask_inst[b]].unsqueeze(0)
                    )
                    total_loss += d

        return total_loss / (B * num_parts)

    def weak_revolute_regularization(self, T, eps=1e-6):
        """
        Weak regularization for revolute joints without explicit joint parameters.

        Args:
            T: Tensor of shape [B, J, 3, 4] — bone transformations
        Returns:
            A dict of loss components
        """

        # Split into rotation and translation
        R = T[:, :, :, :3]   # [B, J, 3, 3]
        t = T[:, :, :, 3]    # [B, J, 3]

        # 1. Orthogonality loss: RᵀR ≈ I
        I = torch.eye(3, device=T.device).view(1, 1, 3, 3)
        R_T_R = torch.matmul(R.transpose(-1, -2), R)  # [B, J, 3, 3]
        loss_ortho = torch.mean((R_T_R - I).pow(2))

        # 2. Rotation axis consistency (optional)
        axis = torch.stack([
            R[:, :, 2, 1] - R[:, :, 1, 2],
            R[:, :, 0, 2] - R[:, :, 2, 0],
            R[:, :, 1, 0] - R[:, :, 0, 1]
        ], dim=-1)  # [B, J, 3]
        axis = F.normalize(axis + eps, dim=-1)
        axis_mean = axis.mean(dim=1, keepdim=True)  # mean over J
        loss_axis = torch.mean((axis - axis_mean).pow(2))

        # 3. Translation should be small (close to pure rotation)
        loss_trans = torch.mean(t.pow(2))  # ||t||²

        # Combine weighted loss
        loss_total = loss_trans +  1.0 * loss_ortho + 0.5 * loss_axis

        return loss_total

    def cyc_loss(self, pred_rd_lbs):
        # B = pred_rd_lbs["xyz_frame"].shape[0]//2
        xyz_frame = pred_rd_lbs["xyz_frame"]
        xyz_frame_cyc = pred_rd_lbs["xyz_frame_cyc"]
        # loss_cycle_recon_full, _ = self.criterionPCRecon(xyz_frame_cyc, xyz_frame)
        loss_cycle_recon_full = self.criterionMSE(xyz_frame,xyz_frame_cyc) #(xyz_frame - xyz_frame_cyc).norm(2,-1)
        loss_cycle_recon_full_2 = self.criterionMSE(pred_rd_lbs["xyz_frame_2"],pred_rd_lbs["xyz_frame_cyc_2"])
        return loss_cycle_recon_full + loss_cycle_recon_full_2
    
    def loss_base_part_reg(self, cano):

        base_mean = cano.mean(-1)
        distance_2 = torch.norm(base_mean, dim=-1) ** 2

        return distance_2.mean()
    
    def loss_cano_variance_reg(self, shape_v, dcd=60):
        d_s = torch.norm(shape_v, dim=-1) ** 2 #B,M
        d_s = 1 - torch.exp(-dcd * d_s)
        d_s = d_s.mean()

        return d_s

    def loss_joint_closest_reg(self, I_joint, I_cano, k=8, dcd=30):
        # B,N = I_cano.shape[0], I_cano.shape[-1]
        cano_d = I_cano.detach().clone()
        dist_cano = knn_points(I_joint, cano_d, K=k).dists
        loss_cano = torch.sqrt(dist_cano).mean(-1)
        loss_cano = 1 - torch.exp(-dcd * (loss_cano**2))
        return loss_cano.mean()
    
    def loss_joint_closest_part_boundary_reg(self,pc_logits,part_pv_point,xyz_frame):
        # Entropy as soft boundary indicator
        part_logits = pc_logits #pred_rd_lbs['pc_logits']
        joint_pivots = part_pv_point #pred_rd_lbs['part_pv_point']
        X_cano = xyz_frame #pred_rd_lbs['xyz_frame']
        B, N, P = part_logits.shape
        # Step 1: compute softmax part probabilities
        part_probs = F.softmax(part_logits, dim=-1)  # [B, N, P]
        boundary_scores =  - (part_probs * torch.log(part_probs + 1e-8)).sum(dim=-1) / torch.log(torch.tensor(P, dtype=torch.float32))

        dists = torch.cdist(joint_pivots, X_cano)  # [B, J, N]
        weights = F.softmax(-dists, dim=-1)  # soft-min
        # import pdb;pdb.set_trace()
        # Compute weighted boundary score for each joint pivot
        joint_boundary_scores = (weights * boundary_scores.unsqueeze(1)).sum(dim=-1)  # [B, J]

        loss_joint_boundary_attract = - joint_boundary_scores.mean()

        return loss_joint_boundary_attract

    def loss_box_scale_reg(self,Y_base, delta_X, Y_target):
        # canonical: [B, N, 3] — learnable canonical shape
        # bbox_min = canonical.min(dim=1).values  # [B, 3]
        # bbox_max = canonical.max(dim=1).values  # [B, 3]

        # # Diagonal length of bounding box per instance
        # bbox_diag = (bbox_max - bbox_min).norm(dim=-1)  # [B]

        # # Loss: penalize shrinking or expanding outside [~1.0] scale
        # loss_bbox = ((bbox_diag - 1.0) ** 2).mean()
        bbox_min = (Y_base + delta_X).min(dim=1).values
        bbox_max = (Y_base + delta_X).max(dim=1).values
        bbox_diag = (bbox_max - bbox_min).norm(dim=-1)  # [B]

        mean_diag = (Y_base.max(dim=1).values - Y_base.min(dim=1).values).norm(dim=-1)  # [1] or [B]
        target_diag = (Y_target.max(dim=1).values - Y_target.min(dim=1).values).norm(dim=-1) 
        loss_scale = ((bbox_diag - target_diag) ** 2).mean()
        loss_scale1 = ((mean_diag - target_diag) ** 2).mean()
        return loss_scale + loss_scale1

    def loss_cano_joint_reg(self, drct, part_logits, points, enforce_unit_norm=True, symmetry_aware= True):
        """Joint-direction regulariser (L_dir-align): align each joint axis with the principal
        direction of the boundary between the two parts it connects.

        drct: B,J,3 joint axes; part_logits: B,N,P; points: B,N,3.
        Joint j connects base part 0 with part j+1 (OP-Align part order). Summed over the batch.
        """
        drct_norm = F.normalize(drct, dim=-1) if enforce_unit_norm else drct
        if drct_norm.dim() == 2:
            drct_norm = drct_norm.unsqueeze(1)
        part_probs = F.softmax(part_logits, dim=-1)  # [B,N,P]
        loss_target = 0
        for j in range(drct_norm.shape[1]):
            p_a, p_b = part_probs[..., 0], part_probs[..., j + 1]
            boundary_mask = ((p_a - p_b).abs() < 0.2) & ((p_a + p_b) > 0.5)
            for b in range(points.shape[0]):
                boundary_points = points[b][boundary_mask[b]]  # [M, 3]
                if boundary_points.shape[0] >= 10:  # ensure enough points
                    target_dir = F.normalize(estimate_target_dir_pca(boundary_points).to(drct_norm.device), dim=-1)
                    dot = (drct_norm[b, j] * target_dir).sum(-1)
                    if symmetry_aware:
                        dot = dot.abs()
                    loss_target += (1 - dot)
        return loss_target

    def loss_joint_drec_reg(self,pred_rd_lbs, pred_rd_lbs_can):
        gt_dir = F.normalize(pred_rd_lbs['keypoints'][:,0,:].detach().clone() - pred_rd_lbs['keypoints'][:,1,:].detach().clone(), dim=-1)  # [B, 3]
        # Dot similarity between predicted and pseudo-ground-truth
        cos_sim = F.cosine_similarity(pred_rd_lbs['part_direction'], gt_dir, dim=-1).abs()  # [B]

        gt_dir_c = F.normalize(pred_rd_lbs['keypoints_2'][:,0,:].detach().clone() - pred_rd_lbs['keypoints_2'][:,1,:].detach().clone(), dim=-1)  # [B, 3]
        # Dot similarity between predicted and pseudo-ground-truth
        cos_sim_c = F.cosine_similarity(pred_rd_lbs_can['part_direction'], gt_dir_c, dim=-1).abs()  # [B]

        loss_dir = ((1.0 - cos_sim)**2).mean()
        loss_dir_c = ((1.0 - cos_sim_c)**2).mean()
        return loss_dir + loss_dir_c 
   
    def inverse_consistency_loss(self,T1, T2):
        # T1, T2: [B, J, 3, 4]
        R1 = T1[..., :3]  # [B, J, 3, 3]
        t1 = T1[..., 3:]  # [B, J, 3, 1]

        R2 = T2[..., :3]
        t2 = T2[..., 3:]

        # Compute inverse of T1
        R1_inv = R1.transpose(-1, -2)  # [B, J, 3, 3]
        # t1_inv = -R1_inv @ t1  # [B, J, 3, 1]

        # Loss 1: rotation inverse consistency: R1^{-1} ≈ R2
        loss_rot = self.criterionMSE(R1_inv, R2)

        # Loss 2: translation consistency: -R1^T * t1 ≈ t2
        # loss_trans = self.criterionMSE(t1_inv, t2)

        return loss_rot #+ loss_trans

    def joint_reg_all(self,pred_rd_lbs, pred_rd_lbs_can):
        loss = 0
         # shape variance
        loss += 10 * self.loss_cano_variance_reg(pred_rd_lbs_can['shape_v'], dcd=60)
        # part direction along the boundary
        loss += 0.1 * self.loss_cano_joint_reg(pred_rd_lbs['part_direction'], pred_rd_lbs['pc_logits'].detach().clone(),pred_rd_lbs['xyz_frame'].detach().clone()) 
        B = pred_rd_lbs_can['shape_v'].shape[0]
        pc_cano = pred_rd_lbs_can['pc_cano'].detach().clone()
        xyz_frame_2 = pred_rd_lbs_can['shape_v'].detach().clone()+ pc_cano.unsqueeze(0).repeat(B,1,1)
        loss += 0.1 * self.loss_cano_joint_reg(pred_rd_lbs_can['part_direction'], pred_rd_lbs['pc_logits_2'].detach().clone(), xyz_frame_2)
        # enforce joint pivots on the surface
        loss += 1 * self.loss_joint_closest_reg(pred_rd_lbs['part_pv_point'], pred_rd_lbs['xyz_frame'].detach().clone(), k=8, dcd=30) 
        loss += 1 * self.loss_joint_closest_reg(pred_rd_lbs_can['part_pv_point'], xyz_frame_2, k=8, dcd=30)
        # bones equals to the part keypoints
        loss +=  5 * (self.criterionMSE(pred_rd_lbs['bones'][...,:3],pred_rd_lbs['keypoints'].detach().clone()) + self.criterionMSE(pred_rd_lbs['bones_2'][...,:3],pred_rd_lbs['keypoints_2'].detach().clone()))
        # enforce joint pivots lie on the part boundaries
        loss += 3 * self.loss_joint_closest_part_boundary_reg(pc_logits = pred_rd_lbs['pc_logits'].detach().clone(),part_pv_point=pred_rd_lbs['part_pv_point'],xyz_frame=pred_rd_lbs['xyz_frame'].detach().clone()) 
        loss += 3 * self.loss_joint_closest_part_boundary_reg(pc_logits = pred_rd_lbs['pc_logits_2'].detach().clone(),part_pv_point=pred_rd_lbs_can['part_pv_point'],xyz_frame=xyz_frame_2)
        loss += 0#1 * self.loss_joint_closest_part_boundary_reg(pc_logits = pred_rd_lbs_can['pc_logits'].detach().clone(),part_pv_point=pred_rd_lbs['part_pv_point'],xyz_frame=pred_rd_lbs_can['xyz_frame'].detach().clone()) 
        # import pdb;pdb.set_trace()
        return loss

    def forward(self, pred_rd_lbs=None, pred_rd_lbs_can=None):
        loss_name_list = {}
        loss_sum = 0.0
        
        # loss_kp_seg = self.cal_kp_seg_loss(pred_rd_lbs)* 10
        B = pred_rd_lbs_can['shape_v'].shape[0]
        pc_cano = pred_rd_lbs_can['pc_cano'].detach().clone()
        xyz_frame_2 = pred_rd_lbs_can['shape_v'].detach().clone()+ pc_cano.unsqueeze(0).repeat(B,1,1) # detached xyz_frame_2

        loss_kp_seg = self.cal_kp_seg_loss(pred_rd_lbs['xyz_frame'], pred_rd_lbs['keypoints'],pred_rd_lbs['pc_logits'], **self._kp_seg_weights(pred_rd_lbs))* 1
        loss_kp_seg1 = self.cal_kp_seg_loss(xyz_frame_2, pred_rd_lbs['keypoints_2'],pred_rd_lbs['pc_logits_2'], pc_seg_gt = None, pc_seg_full = pred_rd_lbs['pc_seg_s_2'].detach().clone())* 1
        loss_name_list['kp_seg'] = loss_kp_seg + loss_kp_seg1
        loss_sum += loss_name_list['kp_seg']

        
        # loss_kp_seg_can = self.cal_kp_seg_loss(pred_rd_lbs_can)*10
        loss_kp_seg_can = self.cal_kp_seg_loss(pred_rd_lbs_can['xyz_frame'].detach().clone(), pred_rd_lbs_can['keypoints'],pred_rd_lbs_can['pc_logits'], **self._kp_seg_weights(pred_rd_lbs_can))*1
        loss_name_list['kp_seg_cano'] = loss_kp_seg_can
        loss_sum += loss_kp_seg_can

        loss_part_recon = 0 #self.soft_part_rigidity_loss(pred_rd_lbs_can)*10#self.part_recon_loss(pred_rd_lbs,pc = pred_rd_lbs['recon_pc'])
        loss_name_list['part_recon'] = loss_part_recon
        loss_sum += loss_part_recon

        # loss_part_recon = self.part_recon_loss(pred_rd_lbs_can)*10
        # loss_name_list['part_recon'] = loss_part_recon
        # loss_sum += loss_part_recon

        loss_seg,pc_seg_full = self.cal_seg_loss(pred_rd_lbs)* 1
        loss_name_list['seg'] = loss_seg
        loss_sum += self.opt.s2_seg_w * loss_seg

        loss_seg_can,pc_seg_full_can =  self.cal_seg_loss(pred_rd_lbs_can)* 1
        loss_name_list['seg_cano'] = loss_seg_can
        loss_sum += self.opt.s2_seg_w * loss_seg_can



        # import pdb; pdb.set_trace()
        B= pred_rd_lbs['pc_logits'].shape[0]
        loss_cano_recon1 =  0 #10 * self.criterionPCRecon(pred_rd_lbs_can["xyz_frame_2"], pred_rd_lbs['xyz_frame'])[0]
        loss_cano_recon = 0# 10 * self.criterionPCRecon(pred_rd_lbs_can["xyz_frame"]-pred_rd_lbs_can['shape_v'], pred_rd_lbs_can['pc_cano'].detach().unsqueeze(0).expand(B, -1, -1))[0]  #(self.criterionPCRecon(pred_rd_lbs_can["xyz_frame"], pred_rd_lbs_can['pc'])[0]) * 10 #self.criterionPCRecon(pred_rd_lbs_can["xyz_frame"], pred_rd_lbs_can['pc_cano'].unsqueeze(0).expand(B, -1, -1))[0] * 10
        loss_name_list['cano_recon'] =  loss_cano_recon + loss_cano_recon1
        loss_sum += loss_name_list['cano_recon']


        # loss_inv_feat = self.criterionMSE(pred_rd_lbs_can['inv_f'].mean(0).unsqueeze(0),pred_rd_lbs_can['inv_f_prior']) *1000#
        # loss_name_list['inv_feat'] = loss_inv_feat
        # loss_sum += loss_inv_feat


        loss_balance_diversity = 0 # (self.balance_diversity_loss(pred_rd_lbs,P=pred_rd_lbs['pc_seg_2'])+self.balance_diversity_loss(pred_rd_lbs_can,P=pred_rd_lbs_can['pc_seg_2'])) * 5
        loss_name_list['balance_diversity'] = loss_balance_diversity 
        loss_sum += loss_name_list['balance_diversity']

        # labels = pred_rd_lbs_can['pc_seg_gt'].view(-1)
        # logits = pred_rd_lbs_can['pc_logits']
        # logits = logits.view(-1, logits.size(-1))
        # loss_prob =  (F.cross_entropy(logits,labels, reduction='mean'))* 1.0  #self.criterionMSE(pred_rd_lbs['pc_seg_s'].detach(), pred_rd_lbs_can['pc_seg']) * 0
        loss_seg_con = 10 * torch.mean((pc_seg_full_can - pc_seg_full.detach())*(pc_seg_full_can - pc_seg_full.detach()))
        loss_name_list['prob_consis'] = loss_seg_con #loss_prob
        loss_sum += loss_name_list['prob_consis']
        # import pdb;pdb.set_trace()
        


        # logits_ = pred_rd_lbs['pc_logits'][:B]
        # logits_ = logits_.view(-1, logits_.size(-1))
        # labels_ = pred_rd_lbs['pc_seg_gt'].view(-1)
        # assert labels_.dtype == torch.long
        # assert logits_.shape[0] == labels_.shape[0]
        # assert labels_.max().item() < logits_.size(-1)
        # loss_entropy = (F.cross_entropy(logits_,labels_, reduction='mean') )*1.0 #+ F.cross_entropy(pred_rd_lbs_can['pc_logits'].permute(0, 2, 1), pred_rd_lbs['pc_seg_gt'], reduction='mean')
        loss_name_list['entropy'] = 0# loss_entropy
        loss_sum += loss_name_list['entropy']
        loss_name_list['as_seg'] = pred_rd_lbs['as_seg_loss']; loss_name_list['as_ang'] = pred_rd_lbs['as_ang_loss']
        loss_sum += getattr(self.opt, 's2_as_w', 0.0) * loss_name_list['as_seg'] + getattr(self.opt, 's2_as_ang_w', 0.0) * loss_name_list['as_ang']
        loss_name_list['base_var'] = pred_rd_lbs['base_var_loss']
        loss_sum += getattr(self.opt, 's2_base_w', 0.0) * loss_name_list['base_var']
        loss_name_list['ps'] = pred_rd_lbs.get('ps_loss', 0.0)
        loss_name_list['pj'] = pred_rd_lbs.get('pj_loss', 0.0); loss_name_list['pa'] = pred_rd_lbs.get('pa_loss', 0.0)
        loss_sum += getattr(self.opt, 's2_pj_w', 0.0) * loss_name_list['pj'] + getattr(self.opt, 's2_pa_w', 0.0) * loss_name_list['pa']
        loss_sum += loss_name_list['ps']


        # cross-space alignment: template deformed to the observation vs. the observation, and observation deformed
        # to the template vs. the template
        s_y2x, s_x2y = pred_rd_lbs['xyz_frame_cyc_c'], pred_rd_lbs['xyz_frame_cyc_2c']
        loss_cyc0 = 10 * (self.criterionPCRecon(pred_rd_lbs['xyz_frame'], s_y2x)[0] + self.criterionPCRecon(xyz_frame_2, s_x2y)[0])
        loss_cyc = 10 * self.cyc_loss(pred_rd_lbs) 
    
        loss_name_list['cyc_loss'] = loss_cyc + loss_cyc0
        loss_sum += loss_name_list['cyc_loss']
        
     
       
        ############loss_joint_closest_part_boundary_reg(self,pc_logits,part_pv_point,xyz_frame)
        # import pdb; pdb.set_trace()
        # loss_cano_joint_reg = 1 *self.criterionMSE(pred_rd_lbs['part_pv_point'],pred_rd_lbs_can['pc_joint_gt'][...,:3]) #torch.mean(torch.norm(pred_rd_lbs['part_pv_point'] - pred_rd_lbs_can['pc_joint_gt'][...,:3], dim=-1) ** 2)
        # pred_axis = pred_rd_lbs['part_direction'] / (torch.norm(pred_rd_lbs['part_direction'], dim=-1, keepdim=True) + 1e-8)
        # loss_cano_drec_reg = 1 * (1 - F.cosine_similarity(pred_axis, pred_rd_lbs_can['pc_joint_gt'][...,3:], dim=-1).mean()) #self.criterionMSE(pred_rd_lbs['part_direction'], pred_rd_lbs_can['pc_joint_gt'][...,3:] ) #torch.mean(torch.norm(pred_rd_lbs['part_direction'] - pred_rd_lbs_can['pc_joint_gt'][...,3:], dim=-1) ** 2)

        joint_reg_loss = self.joint_reg_all(pred_rd_lbs, pred_rd_lbs_can)
        ############
        loss_name_list["joint_reg"] =  joint_reg_loss
        loss_sum += loss_name_list["joint_reg"] #loss_identity + loss_can_rot_ortho + loss_rot_axis_consistency + loss_rot_angle_nonzero + loss_translation_perp + loss_radius_variation + loss_no_axial_motion
        # import pdb; pdb.set_trace()
        ############################((pred_rd_lbs_can['part_direction'].norm(dim=-1) - 1.0)**2).mean()

        # loss_center_sep = self.centroid_separation_loss(pred_rd_lbs) 
        loss_center_sep_cano = 0 #self.centroid_separation_loss(pred_rd_lbs_can) 
        loss_name_list["centroid_separation"] = loss_center_sep_cano * 10
        loss_sum += loss_name_list["centroid_separation"]
      
        loss_name_list['kp_bones'] = 0 #(self.criterionMSE(pred_rd_lbs_can['inv_f_2_dfm'],pred_rd_lbs_can['inv_f_can'])+ self.criterionMSE(pred_rd_lbs_can['inv_z_can_inter'],pred_rd_lbs_can['inv_f_can']))*100 #+ loss_keypoints#loss_keypoints +loss_keypoints_cano 
        loss_sum += loss_name_list['kp_bones']
   
        
        loss_name_list['loss_sum']=loss_sum
        # import pdb; pdb.set_trace()

        return loss_name_list, loss_sum
    

    def forward_test(self, pred_rd_lbs=None, label=None, mode='standardization'):
        if len(label) == 3:
            gt_pose, gt_joint, gt_segmentation = label
        else:
            gt_pose, gt_joint, gt_segmentation, gt_expand, gt_center = label

        B,R,P = pred_rd_lbs['R_g'].shape[0], pred_rd_lbs['R_g'].shape[1], pred_rd_lbs['pc_seg'].shape[-1]
         #Align Input
        # I_cano_input = torch.bmm(pred_rd_lbs['R_g'], pred_rd_lbs['t_g'], I_cano + T_select.unsqueeze(-1))
        # S_drct_input = torch.bmm(pred_rd_lbs['R_g'], pred_rd_lbs['part_direction'].permute(0,2,1)).permute(0,2,1)
        # S_joint_input = torch.bmm(pred_rd_lbs['R_g'], pred_rd_lbs['part_pv_point'].permute(0,2,1) + pred_rd_lbs['t_g']).permute(0,2,1)
        
        # our predictions in input space
        S_drct_input = torch.bmm(pred_rd_lbs['part_direction'],pred_rd_lbs['R_g'])
        S_joint_input = torch.bmm(pred_rd_lbs['part_pv_point'], pred_rd_lbs['R_g']) + pred_rd_lbs['t_g']#).permute(0,2,1)

        # Gt in canonical space
        gt_joint_input = torch.bmm(gt_joint[...,:3] - pred_rd_lbs['t_g'], pred_rd_lbs['R_g'].transpose(1, 2)) 
        J_1 = torch.bmm((gt_joint[...,3:]), pred_rd_lbs['R_g'].transpose(1, 2)) #+ pc_joint_gt[...,:3]
        gt_rect_input  = J_1 / (torch.norm(J_1, dim=-1, keepdim=True) + 1e-8)

        if mode == 'standardization':
            # import pdb; pdb.set_trace()
            gt_pose,_,_ = self.standardization_order(gt_pose, gt_joint, gt_segmentation, pred_rd_lbs['pc_seg'].permute(0,2,1), self.noise_exist)
            # import pdb; pdb.set_trace()
            gt_pose_align = self.standardization_pose_align(gt_pose, pred_rd_lbs['R_g'], pred_rd_lbs['t_g'], pred_rd_lbs['part_pv_point'], pred_rd_lbs['part_direction'], pred_rd_lbs['part_theta'], pred_rd_lbs['part_pv_point_c'], pred_rd_lbs['part_direction_c'], pred_rd_lbs['part_theta_c'])
            # gt_pose_align = self.standardization_pose_align(gt_pose, pred_rd_lbs['R_g'], pred_rd_lbs['t_g'], pred_rd_lbs['Tc'], pred_rd_lbs['part_pv_point'])
            self.standardization_list.append(gt_pose_align)
            return
        elif mode == 'test':
            gt_pose, gt_joint, gt_segmentation = self.standardization_order(gt_pose, gt_joint, gt_segmentation, pred_rd_lbs['pc_seg'].permute(0,2,1), self.noise_exist)
            pred_rotation_align, pred_trans_align = self.evaluation_pose_align(pred_rd_lbs['R_g'], pred_rd_lbs['t_g'], pred_rd_lbs['part_pv_point'], pred_rd_lbs['part_direction'], pred_rd_lbs['part_theta'],  pred_rd_lbs['part_pv_point_c'], pred_rd_lbs['part_direction_c'], pred_rd_lbs['part_theta_c'])
            # import pdb;pdb.set_trace()
            pred_pose_align = torch.eye(4, device=gt_pose.device, dtype=gt_pose.dtype).reshape(1,1,4,4).repeat(B,P,1,1)
            pred_pose_align[:,:,:3,:] = torch.concat([pred_rotation_align, pred_trans_align.unsqueeze(-1)], dim=-1)

            rotation_error, trans_error = self.evaluation_pose(gt_pose, pred_rotation_align, pred_trans_align, gt_expand)#B,P,  B,P
            segmentation_error = self.evaluation_segmentation(gt_segmentation, pred_rd_lbs['pc_seg'].permute(0,2,1), self.noise_exist)#B,P
            joint_error, drct_error = self.evaluation_joint(gt_joint[:,:,:3], gt_joint[:,:,3:], S_joint_input, S_drct_input, gt_expand)#B,J
            viz_f = {
                # 'input': S_input.detach().cpu(),
                # 'input_align': S_align.detach().cpu(),
                # 'input_align_2': S_align_2.detach().cpu(),
                # 'input_seg': S_segmentation.detach().cpu(),
                # 'input_joint': S_joint_input.detach().cpu(),
                # 'input_drct': S_drct_input.detach().cpu(),
                # 'input_angl': S_angl.detach().cpu(),

                # 'gt_pose': gt_pose.detach().cpu(),
                # 'pred_pose':pred_pose_align.detach().cpu(),
                # 'gt_expand': gt_expand.detach().cpu(),
                # 'gt_center': gt_center.detach().cpu(),

                # 'recon': I_cano.detach().cpu(),
                # 'recon_seg': I_segmentation.detach().cpu(),
                # 'recon_joint': I_joint.detach().cpu(),
                # 'recon_drct': I_drct.detach().cpu(),
                # 'recon_angl': I_angl.detach().cpu(),
            }
            return segmentation_error, joint_error, drct_error, rotation_error, trans_error, viz_f
        
        else:
            raise NotImplementedError

    def standardization_ransac(self):
        T, s, r_th, t_th = 100, 5, 10, 0.25
        self.standardization_list = torch.cat(self.standardization_list, dim=0)#B,P,4,4
        B, P = self.standardization_list.shape[0], self.standardization_list.shape[1]
        self.mean_rotation = torch.zeros_like(self.standardization_list[0,:,:3,:3])
        self.mean_translation = torch.zeros_like(self.standardization_list[0,:,:3,-1])
        best_r, best_t = 0, 0
        for t in range(T):
            cur_idx = torch.tensor(np.random.choice(B, size=s, replace=False))
            cur_rotation = self.standardization_list[cur_idx,:,:3,:3]
            cur_translation = self.standardization_list[cur_idx,:,:3,3]
            # import pdb;pdb.set_trace()
            cur_mean_rotation = so3_mean(cur_rotation.permute(1,0,2,3)).unsqueeze(0)#1,P,3,3
            cur_mean_translation = torch.mean(cur_translation, dim=0).unsqueeze(0)#1,P,3
            r_error, t_error = self.evaluation_pose(self.standardization_list, cur_mean_rotation, cur_mean_translation)
            r_performance, t_performance = (r_error <= r_th).sum(), (t_error <= t_th).sum()
            if best_r < r_performance:
                self.mean_rotation = cur_mean_rotation.squeeze(0)
                best_r = r_performance
            if best_t < t_performance:
                self.mean_translation = cur_mean_translation.squeeze(0)
                best_t = t_performance
        #Clear this standardiazation
        self.standardization_list = []
        return best_r / (B*P), best_t / (B*P)
    

    def standardization_order(self, gt_pose, gt_joint, gt_seg, pred_seg, noise_exist=False):
        # pred_seg in [B,P,N]
        B,P = pred_seg.shape[0], pred_seg.shape[1]
        if P == 2:
            order = [[0,1], [1,0]]
        elif P == 3:
            order = [[0,1,2], [0,2,1]]

        iou_list = []
        for o in order:
            cur_seg = torch.argmax(pred_seg[:,o], dim=1)#B,N

            if not noise_exist:
                acc = cur_seg == gt_seg #B,N
                iou = acc.sum(-1) / acc.shape[-1]#B
            else:
                iou = torch.zeros_like(pred_seg[:,0,0])#B
                for b in range(B):
                    valid_idx = gt_seg[b] != 0
                    valid_cur_seg = cur_seg[b, valid_idx]
                    valid_gt_seg = gt_seg[b, valid_idx] - 1
                    acc = valid_cur_seg == valid_gt_seg
                    iou[b] = acc.sum() / acc.shape[-1]
            iou_list.append(iou)
        iou_list = torch.stack(iou_list, dim=1)#B,O
        best_order = torch.argmax(iou_list, dim=-1)

        for b in range(B):
            #Segmentation exchange
            if not noise_exist:
                cur_order = order[best_order[b]]
                gt_seg[b] = torch.argmax(F.one_hot(gt_seg[b], num_classes=P)[:, cur_order], dim=-1)
            else:
                cur_order = copy.copy(order[best_order[b]])
                for i in range(len(cur_order)):
                    cur_order[i] += 1
                cur_order.insert(0,0)
                gt_seg[b] = torch.argmax(F.one_hot(gt_seg[b], num_classes=P+1)[:, cur_order], dim=-1)
            #Joint Exchange
            if best_order[b] == 1 and P == 3:
                gt_joint[b] = gt_joint[b, [1,0]]
            #Pose Exchange
            gt_pose[b] = gt_pose[b, order[best_order[b]]]
                # unsymm object
            if self.shape_type in ['safe', 'oven', 'washing_machine']:
                pass
                # laptop HOI4D, laptop Motion
            elif best_order[b] == 1 and self.shape_type in ['laptop_h', 'laptop_m']:
                additional_r = torch.tensor([[[0,0,1],[0,-1,0],[1,0,0]]]).reshape(1,3,3).to(gt_pose.device).to(gt_pose.dtype)
                gt_pose[b,:,:3,:3] = torch.einsum('pij, pjk -> pik', gt_pose[b,:,:3,:3], additional_r)
                # eyeglasses Motion
            elif best_order[b] == 1 and self.shape_type == 'eyeglasses':
                additional_r = torch.tensor([[1,0,0],[0,-1,0],[0,0,-1]]).reshape(1,3,3).to(gt_pose.device).to(gt_pose.dtype)
                gt_pose[b,:,:3,:3] = torch.einsum('pij, pjk -> pik', gt_pose[b,:,:3,:3], additional_r)
                #scissor Real
            elif best_order[b] == 1 and self.shape_type == 'scissor_output':
                additional_r = torch.tensor([[1,0,0],[0,-1,0],[0,0,-1]]).reshape(1,3,3).to(gt_pose.device).to(gt_pose.dtype)
                gt_pose[b,:,:3,:3] = torch.einsum('pij, pjk -> pik', gt_pose[b,:,:3,:3], additional_r)
            elif best_order[b] == 1 and self.shape_type == 'basket_output':
                additional_r = torch.tensor([[-1,0,0],[0,-1,0],[0,0,1]]).reshape(1,3,3).to(gt_pose.device).to(gt_pose.dtype)
                gt_pose[b,:,:3,:3] = torch.einsum('pij, pjk -> pik', gt_pose[b,:,:3,:3], additional_r)
            elif best_order[b] == 1 and self.shape_type in ['laptop_output', 'suitcase_output']:
                additional_r = torch.tensor([[-1,0,0],[0,1,0],[0,0,-1]]).reshape(1,3,3).to(gt_pose.device).to(gt_pose.dtype)
                gt_pose[b,:,:3,:3] = torch.einsum('pij, pjk -> pik', gt_pose[b,:,:3,:3], additional_r)
        # import pdb; pdb.set_trace()
        return gt_pose, gt_joint, gt_seg
    
    # def standardization_pose_align(self, gt_pose, R_base, T_base, Tc,S_joint):
    #     gt_pose[:,:,:3,:3] = torch.einsum("bpij, bpjk -> bpik", R_base.permute(0,2,1).unsqueeze(1), gt_pose[:,:,:3,:3])
    #     gt_pose[:,:,:3,3] = gt_pose[:,:,:3,3] - T_base

    #     # gt_pose[:,:,:3,3] = gt_pose[:,:,:3,3] - Tmat.squeeze(-1)
    #     B,P = gt_pose.shape[0], gt_pose.shape[1]
    #     rts = Tc.view(-1,P,3,4)
    #     Rmat = rts[:,:,:3,:3]   
    #     Tmat = rts[:,:,:3,3:4]  
        
    #     gt_pose[:,:,:3,:3] = torch.einsum("bpij, bpjk -> bpik", Rmat.transpose(3,2), gt_pose[:,:,:3,:3])
        
    #     zeros_t = torch.zeros_like(gt_pose[:,:,:3,3])
    #     # new_t = zeros_t - S_joint
    #     # new_t1 =  torch.einsum("bpij, bpjk -> bpik", Rmat, new_t.unsqueeze(-1))
    #     # new_t = (new_t1 + Tmat).squeeze(-1)
       
    #     new_t1 =  torch.einsum("bpij, bpjk -> bpik", Rmat, ( zeros_t - S_joint + T_base).unsqueeze(-1)) 
    #     new_t = (new_t1 - Tmat).squeeze(-1)
    #     gt_pose[:,:,:3,3] = gt_pose[:,:,:3,3] - new_t #gt_pose[:,:,:3,3] +
    #     # import pdb; pdb.set_trace()
    #     return gt_pose

    def standardization_pose_align(self, gt_pose, R_base, T_base, S_joint, S_drct, S_angl, I_joint, I_drct, I_angl):
        B,P,J = gt_pose.shape[0], gt_pose.shape[1], S_angl.shape[1]
        # import pdb;pdb.set_trace()
        # SCAPO canonicalisation: x = s @ R_g + t_g (row vectors)  <=>  s = R_g (x - t_g) (column vectors).
        # Bring the GT part poses from the observation frame into the canonical frame.
        T_base = T_base.reshape(T_base.shape[0], 1, 3)
        gt_pose[:,:,:3,:3] = torch.einsum("bij, bpjk -> bpik", R_base, gt_pose[:,:,:3,:3])
        gt_pose[:,:,:3,3] = torch.einsum("bij, bpj -> bpi", R_base, gt_pose[:,:,:3,3] - T_base) #torch.einsum("bpij, bpjk -> bpik", R_base.permute(0,2,1).unsqueeze(1), (gt_pose[:,:,:3,3] - T_base).unsqueeze(-1)).squeeze(-1) #


    
        #rigid transformation
        res_drct = drct_rotation(S_drct, I_drct)#B,P-1,3,3
        res_angl = ExpSO3(I_drct.unsqueeze(2) * (I_angl - S_angl).unsqueeze(-1)) #B,P-1,2,3,3

        #joint base transformation
        t_align, r_align = [], []
        order = [0,1, 0,2] if P == 3 else [0,1]
        for j in range(J):
            for a in range(2):
                part_idx = order[2*j + a]
                new_t = gt_pose[:,part_idx,:3,3].unsqueeze(-1).clone()#B,3,1
                new_t = new_t - S_joint[:,j].unsqueeze(-1)
                new_t = torch.bmm(res_drct[:,j], new_t)
                new_t = torch.bmm(res_angl[:,j,a], new_t)
                new_t = new_t + I_joint[:,j].unsqueeze(-1)
                t_align.append(new_t.squeeze(-1))
                new_r = gt_pose[:,part_idx, :3,:3]#B,3,3
                new_r = torch.bmm(res_drct[:,j], new_r)
                new_r = torch.bmm(res_angl[:,j,a], new_r)
                r_align.append(new_r)
        t_align = torch.stack(t_align, dim=1)#B,2j,3
        r_align = torch.stack(r_align, dim=1)#B,2j,3,3

        #return to part base
        if P == 3:
            t_align[:,0] = 0.5*(t_align[:,0] + t_align[:,2])
            t_align = t_align[:,[0,1,3]]  # [base(merged), part1, part2]; entry 2 is the 2nd base estimate
            r_align[:,0] = so3_mean(r_align[:,[0,2]])
            r_align = r_align[:,[0,1,3]]

        gt_pose[:,:,:3,:3] = r_align
        gt_pose[:,:,:3,3] = t_align
        # import pdb; pdb.set_trace()
        return gt_pose
    
    # def evaluation_pose_align(self, R_base, T_base, Tc,Tc0, P=2 ):
    #     # B,P = Tc.shape[0], Tc.shape[1]
    #     rts = Tc.view(-1,P,3,4)
    #     Rmat = rts[:,:,:3,:3]   
    #     Tmat = rts[:,:,:3,3:4]  
    #     R_final = torch.einsum("bpij, bpjk -> bpik", R_base.unsqueeze(1), r_align) 

    def evaluation_pose_align(self, R_base, T_base, S_joint, S_drct, S_angl, I_joint, I_drct, I_angl):
        B,J = S_angl.shape[0], S_angl.shape[1]
        base_rotation = self.mean_rotation.unsqueeze(0).repeat(B,1,1,1).clone().detach()#B,P,3,3
        base_translation = self.mean_translation.unsqueeze(0).repeat(B,1,1).clone().detach()#B,P,3
        part_order = [0,1,0,2] if J == 2 else [0,1]

        res_drct = drct_rotation(I_drct, S_drct)#B,J,3,3
        res_angl = ExpSO3(S_drct.unsqueeze(2) * (S_angl - I_angl).unsqueeze(-1)) #B,J,2,3,3
        t_align, r_align = [], []

        for j in range(J):
            for a in range(2):
                part_idx = part_order[2*j+a]
                new_t = base_translation[:, part_idx].unsqueeze(-1).clone()#B,3,1
                new_t = new_t - I_joint[:,j].unsqueeze(-1)
                new_t = torch.bmm(res_drct[:,j], new_t)
                new_t = torch.bmm(res_angl[:,j,a], new_t)
                new_t = new_t + S_joint[:,j].unsqueeze(-1)
                t_align.append(new_t.squeeze(-1))
                new_r = base_rotation[:,part_idx].clone()
                new_r = torch.bmm(res_drct[:,j], new_r)
                new_r = torch.bmm(res_angl[:,j,a], new_r)
                r_align.append(new_r)
        t_align = torch.stack(t_align, dim=1)#B,2j,3
        r_align = torch.stack(r_align, dim=1)#B,2j,3,3
        #return to part base
        if J == 2:
            t_align[:,0] = 0.5*(t_align[:,0] + t_align[:,2])
            t_align = t_align[:,[0,1,3]]  # [base(merged), part1, part2]; entry 2 is the 2nd base estimate
            r_align[:,0] = so3_mean(r_align[:,[0,2]])
            r_align = r_align[:,[0,1,3]]
        # import pdb; pdb.set_trace()
        # canonical frame -> observation frame: x = R_g^T s + t_g
        T_base = T_base.reshape(T_base.shape[0], 1, 3)
        t_align = torch.einsum("bji, bpj -> bpi", R_base, t_align) + T_base
        r_align = torch.einsum("bji, bpjk -> bpik", R_base, r_align)
        # import pdb; pdb.set_trace()
        return r_align, t_align
    
    def evaluation_pose(self, gt_pose, pred_rotation, pred_translation, gt_expand=None):
        B,P = gt_pose.shape[0], gt_pose.shape[1]

        t_error = torch.norm(gt_pose[:,:,:3,3] - pred_translation, dim=-1)#B,P
        u, s, vh = torch.linalg.svd(pred_rotation)
        R = u @ vh
        R = torch.einsum('bpij, bpjk -> bpik', gt_pose[:,:,:3,:3], R.permute(0,1,3,2))
        cos_theta = 0.5 * (torch.diagonal(R, offset=0, dim1=2, dim2=3).sum(-1) - 1)
        #cos_theta = torch.abs(cos_theta)
        r_error = torch.acos(torch.clamp(cos_theta, -1+1e-10, 1-1e-10)) * 180 / torch.pi

        '''
        if self.shape_type in ['laptop_m', 'laptop_h', 'scissor', 'eyeglasses']:
            if self.shape_type in ['laptop_m', 'laptop_h', 'scissor']:
                order = [1,0]
            elif self.shape_type in ['eyeglasses']:
                order = [0,2,1]
            else:
                raise NotImplementedError
            t_error2 = torch.norm(gt_pose[:,order,:3,3] - pred_translation, dim=-1)#B,P
            R = torch.einsum('bpij, bpjk -> bpik', gt_pose[:,order,:3,:3], pred_rotation.permute(0,1,3,2))
            cos_theta = 0.5 * (torch.diagonal(R, offset=0, dim1=2, dim2=3).sum(-1) - 1)
            #cos_theta = torch.abs(cos_theta)
            r_error2 = torch.acos(torch.clamp(cos_theta, -1+1e-10, 1-1e-10)) * 180 / torch.pi

            t_error[t_error2.sum(-1) < t_error.sum(-1)] = t_error2[t_error2.sum(-1) < t_error.sum(-1)]
            r_error[t_error2.sum(-1) < t_error.sum(-1)] = r_error2[t_error2.sum(-1) < t_error.sum(-1)]
        '''
        if gt_expand != None:
            t_error /= gt_expand.reshape(-1,1)
        # import pdb; pdb.set_trace()
        return r_error, t_error
    
    def evaluation_segmentation(self, gt_seg, pred_seg, noise_exist=False):
        B,P = pred_seg.shape[0], pred_seg.shape[1]
        hard_seg = torch.argmax(pred_seg, dim=1)#B,N
        iou_list = torch.zeros_like(pred_seg[:,:,0])#B,P

        for b in range(B):
            for p in range(P):
                if noise_exist:
                    valid_idx = gt_seg[b] != 0
                    valid_hard_seg = hard_seg[b, valid_idx]
                    valid_gt_seg = gt_seg[b, valid_idx]-1
                else:
                    valid_hard_seg = hard_seg[b]
                    valid_gt_seg = gt_seg[b]
                intersection = torch.logical_and(valid_hard_seg == p, valid_gt_seg == p).sum(-1)
                union = torch.logical_or(valid_hard_seg == p, valid_gt_seg == p).sum(-1)
                iou = intersection / union
                if torch.isnan(iou):
                    print('detect Nan in Segmentation')


                '''
                if self.shape_type in ['laptop_m', 'laptop_h', 'scissor', 'eyeglasses']:
                    if self.shape_type in ['laptop_m', 'laptop_h', 'scissor']:
                        order = [1,0]
                    elif self.shape_type in ['eyeglasses']:
                        order = [0,2,1]
                    else:
                        raise NotImplementedError
                    valid_gt_seg2 = torch.argmax(F.one_hot(valid_gt_seg, num_classes=P)[:,order], dim=-1)
                    intersection2 = torch.logical_and(valid_hard_seg == p, valid_gt_seg2 == p).sum(-1)
                    union2 = torch.logical_or(valid_hard_seg == p, valid_gt_seg2 == p).sum(-1)
                    iou2 = intersection2 / union2
                    iou = iou2 if iou2 > iou else iou
                '''
                iou_list[b,p] = iou
        # import pdb; pdb.set_trace()
        return iou_list


    def evaluation_joint(self, gt_joint, gt_drct, pred_joint, pred_drct, gt_expand=None):
        B,J = gt_joint.shape[0], gt_joint.shape[1]
        gt_drct = gt_drct / torch.norm(gt_drct, dim=-1, keepdim=True)
        pred_drct = pred_drct / torch.norm(pred_drct, dim=-1, keepdim=True)

        inner = torch.abs((pred_drct * gt_drct).sum(-1)) #B,J
        theta = torch.acos(torch.clamp(inner, min=1e-8, max=1-1e-8))
        theta = theta * 180 / torch.pi
        residual = pred_joint - gt_joint
        distance_on_drct = (residual * gt_drct).sum(-1)
        distance = torch.norm(residual,dim=-1) ** 2 - distance_on_drct ** 2
        distance = torch.sqrt(distance)

        if gt_expand != None:
            distance /= gt_expand.reshape(-1,1)
        # import pdb; pdb.set_trace()
        return distance, theta

    