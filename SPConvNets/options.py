
import vgtk


parser = vgtk.HierarchyArgmentParser()

######### Experiment arguments
exp_args = parser.add_parser("experiment")
exp_args.add_argument('--experiment-id', type=str, default='playground',
                      help='experiment id (subpath after model_dir)')
exp_args.add_argument('-d', '--dataset-path', type=str, default='dataset',
                      help='path to datasets')
exp_args.add_argument('--dataset', type=str, default='kpts',
                      help='name of the datasets')    # used in 3d match
exp_args.add_argument('--model-dir', type=str, default='log',
                      help='path to models (the root of all outputs)')
exp_args.add_argument('-s', '--seed', type=int, default=1234,
                      help='random seed')
exp_args.add_argument('--run-mode', type=str, default='train',
                      help='train | eval | test')
exp_args.add_argument('--shape_type', type=str, default='none',
                      help='input instance category')

######### Network arguments
net_args = parser.add_parser("model")
net_args.add_argument('-m', '--model', type=str, default='I_RED_full',
                      help='type of model to use')
net_args.add_argument('--input-num', type=int, default=1024,
                      help='the number of the input points')
net_args.add_argument('--output-num', type=int, default=32,
                      help='the number of the input points')
net_args.add_argument('--search-radius', type=float, default=0.4)
net_args.add_argument('--normalize-input', action='store_true',
                      help='normalize the input points')
net_args.add_argument('--dropout-rate', type=float, default=0.,
                      help='dropout rate, no dropout if set to 0')
net_args.add_argument('--init-method', type=str, default="xavier",
                      help='method for weight initialization')
# net_args.add_argument('-k','--kpconv', action='store_true', help='If set, use a kpconv structure instead')
net_args.add_argument('--kanchor', type=int, default=12, help='# of anchors used: {1,20,40,60}')
net_args.add_argument('--normals', action='store_true', help='If set, add normals to the input (default setting is false)')
net_args.add_argument('-u', '--flag', type=str, default='max',
                      help='pooling method: max | mean | attention | permutation')
net_args.add_argument('--representation', type=str, default='quat',
                      help='how to represent rotation: quaternion | ortho6d ')
#############################################################################
#                        basic settings                                   #
#############################################################################
net_args.add_argument('--base_encoder_ch_input', type=int, default=3,
                      help='the channel of the input points, if include color, set to 6')
net_args.add_argument('--base_encoder_n_knn', default=40, type=int,
                  help='Number of nearest neighbors to use [default: 40]')
net_args.add_argument('--base_encoder_which_norm_VNT', type=str, default='norm',
                  help='Normalization method of VNTLinear layer [default: norm]')
net_args.add_argument('--base_encoder_base_ch', default=64, type=int, help='base encoder_decoder channels')
net_args.add_argument('--base_encoder_nlatent', type=int, default=768, help='')
net_args.add_argument('--base_encoder_pooling', type=str, default='mean', help='Pooling method [default: mean]',
                  choices=['mean', 'max'])
net_args.add_argument('--base_encoder_global_bias', type=float, default=0.0, help='')
###########################################################################################

###########################################################################################
net_args.add_argument('--base_decoder_name', default='point', type=str,
                  help='use which decoder')
net_args.add_argument('--base_decoder_npoint', default=1024, type=int,
                  help='number of points after sampling the point cloud')
net_args.add_argument('--base_decoder_patchDim', type=int, default=2,
                  help='Dimension of patch, relevant for atlasNet')
net_args.add_argument('--base_decoder_patchDeformDim', type=int, default=3,
                  help='Output dimension of atlas net decoder, relevant for atlasNet')
net_args.add_argument('--base_decoder_npatch', type=int, default=8,
                  help='number of patches, relevant for atlasNet')
net_args.add_argument('--base_decoder_nlatent', type=int, default=768, help='')
#############################################################################################
net_args.add_argument('--base_rot_net_name', default='simple', type=str,
                  help='use which rot net')
net_args.add_argument('--base_rot_nlatent', type=int, default=768, help='')
net_args.add_argument('--base_rot_which_strict_rot', type=str, default='svd_proper',
                  choices=['svd_proper', 'svd', 'gram_schmidt', 'None'],
                  help="projection of the predicted rotation: 'svd_proper' = closest proper rotation, 'svd' = polar factor, "
                       "'gram_schmidt' = Gram-Schmidt")
##############################################################################################
net_args.add_argument('--num-fr', type=int, default=1024,
                      help='the number of the input data')
#################################
#############################################################################
#                        network settings                                   #
#############################################################################
net_args.add_argument('--full_add_noise', action='store_false', help="default=True")
net_args.add_argument('--full_fps', action='store_true', help="default=False")
net_args.add_argument('--full_remove_knn', action='store_true', help="default=False")
net_args.add_argument('--full_resample', action='store_true', help="default=False")
net_args.add_argument('--full_randRT', action='store_false', help="default=True")
net_args.add_argument('--full_downsample', action='store_true', help="default=False")
net_args.add_argument('--full_which_rot_metric', type=str, default='cosine',
                            help='loss selection for augmented rotation loss')
net_args.add_argument('--full_which_ortho_metric', type=str, default='MSE',
            help='loss selection for orthogonal loss')
net_args.add_argument('--full_weight_ortho', type=float, default=1.0, help='weight of orthogonal loss')
net_args.add_argument('--full_weight_recon1', type=float, default=10., help='weight of reconstruction loss')
net_args.add_argument('--full_weight_recon2', type=float, default=1.,
            help='weight of reconstruction loss2 (see code)')
net_args.add_argument('--full_noise_amp', type=float, default=0.025,
            help='noise level')
net_args.add_argument('--full_weight_noise_T', type=float, default=1.0, help='scale noise for translation branch')
net_args.add_argument('--full_weight_noise_R', type=float, default=1.0, help='scale noise for rotation branch')
net_args.add_argument('--full_min_num_fps_points', type=int, default=300, help='min range for fps')
net_args.add_argument('--full_max_num_fps_points', type=int, default=500, help='max range for fps')
net_args.add_argument('--full_weight_fps_T', type=float, default=1.0, help='FPS weight for translation branch')
net_args.add_argument('--full_weight_fps_R', type=float, default=1.0, help='FPS weight for rotation branch')
net_args.add_argument('--full_remove_knn_points', type=int, default=100,
            help='KNN removal points for translation branch')
net_args.add_argument('--full_weight_part_T', type=float, default=1.0,
            help='KNN removal weight for translation branch')
net_args.add_argument('--full_weight_part_R', type=float, default=1.0,
            help='KNN removal weight for rotation branch')
net_args.add_argument('--full_weight_sample_T', type=float, default=1.0,
            help='Resample weight for translation branch')
net_args.add_argument('--full_weight_sample_R', type=float, default=1.0,
            help='Resample weight for rotation branch')
net_args.add_argument('--s2_delta_shape', type=int, default=1,
                      help='Stage 2: 1 = per-instance template Y_X = Y_base + residual; 0 = Y_X = Y_base')
net_args.add_argument('--s2_seg_source', type=str, default='skin', choices=['skin', 'segnet'],
                      help='Stage 2 part weights: skin = skinning field, segnet = segmentation network')
net_args.add_argument('--s2_segnet_enc', type=str, default='', choices=['', 'dgcnn'],
                      help='Stage 2: trainable point encoder (dgcnn) for the segmentation network')
net_args.add_argument('--s2_segnet_xyz', type=int, default=0,
                      help='Stage 2: 1 = append canonical xyz to the segmentation-network input, 2 = xyz relative to the median point')
net_args.add_argument('--s2_segnet_xyz_raug', type=float, default=0.0,
                      help='Stage 2: max angle (deg) of a random rotation of the segmentation-network xyz in training (0 = off)')
net_args.add_argument('--s2_segnet_xyz_aug', type=float, default=0.0,
                      help='Stage 2: std of a random shift of the segmentation-network xyz in training (0 = off)')
net_args.add_argument('--s2_base_w', type=float, default=0.0, help='Stage 2 weight of the base-part consistency loss')
net_args.add_argument('--s2_as_w', type=float, default=0.0, help='Stage 2 weight of the angle-search segmentation loss')
net_args.add_argument('--s2_as_ang_w', type=float, default=0.0, help='Stage 2 weight of the angle-search angle loss')
net_args.add_argument('--s2_as_start', type=int, default=0, help='Stage 2: first epoch of the angle-search losses')
net_args.add_argument('--s2_pseudo_seg', type=str, default='', help='Stage 2: part labels of the training scans (.pt)')
net_args.add_argument('--s2_ps_end', type=int, default=40,
                      help='Stage 2: until this epoch the part labels replace the network segmentation in LBS')
net_args.add_argument('--s2_pseudo_joint', type=str, default='', help='Stage 2: joint labels of the training scans (.pt)')
net_args.add_argument('--s2_pj_w', type=float, default=0.0, help='Stage 2 weight of the joint-label loss')
net_args.add_argument('--s2_pj_cat', type=int, default=1, help='Stage 2 joint-label pivot: 1 = category-level, 0 = per-instance')
net_args.add_argument('--s1_rot', type=str, default='',
                      help='Stage 2: per-scan canonical frames {train/test: names, R, t} from scripts/s1_reg.py (s = R (x - t))')
net_args.add_argument('--s2_sup_seg', type=int, default=0, help='Stage 2: use the dataset part labels of the training scans')
net_args.add_argument('--s2_sup_joint', type=int, default=0, help='Stage 2: use the dataset joint labels of the training scans')
net_args.add_argument('--s2_pj_axw', type=float, default=1.0, help='weight of the axis term in the joint-label loss')
net_args.add_argument('--s2_pj_axang', type=int, default=0, help='1: axis term = angle between the axes (rad), 0: 1 - |cos|')
net_args.add_argument('--s2_pa_w', type=float, default=0.0, help='Stage 2 weight of the joint-angle consistency loss')
net_args.add_argument('--s2_seg_w', type=float, default=1.0, help='Stage 2 weight of the keypoint segmentation loss L_seg')
net_args.add_argument('--save_vis', type=lambda x: str(x).lower() in ('1', 'true', 'yes'), default=False,
                      help='1: dump visualisations (and, for Stage 1, export the shape priors)')
######### ESCNN arguments
net_args.add_argument('--joint-type', type=str, default='r',
                      help='r for revolute, p for prismatic.')
net_args.add_argument('--full_resample_npoints', type=int, default=1024, help='')
net_args.add_argument('--full_apply_can_rot', type=int, default=1, help='Use can shape as augmentation')
net_args.add_argument('--base_device', type=str, default='cuda')
net_args.add_argument('--base_rot', type=str, default='se3', help='Apply transformation to input point cloud')
net_args.add_argument('--base_se3_T', type=float, default=0.1, help='range of translation')
# Can rot loss:
net_args.add_argument('--full_weight_can_T', type=float, default=1.0,
            help='Canonical aug of weight for translation branch')
net_args.add_argument('--full_weight_can_R', type=float, default=1.0,
            help='Canonical aug weight for rotation branch')

net_args.add_argument('--full_weight_rand_RT', type=float, default=1.0,
            help='rand rt aug of weight for translation branch')

net_args.add_argument('--full_detached_recon_2', default=False, type=bool,
            help='Detach original rotated point cloud for loss')
net_args.add_argument('--full_detach_aug_loss', default=False, type=bool,
            help='Detach non-augmented rotation matrix for aug losses')
net_args.add_argument('--full_add_ortho_aug', default=False, type=bool,
            help='Apply orthogonal loss on augmented rotation')
#############
net_args.add_argument('--cross_seg_flag', type=bool, default=True)
net_args.add_argument('--cross_feat_flag', type=bool, default=True)
net_args.add_argument('--cross_recon_flag', type=bool, default=True)
net_args.add_argument('--cross_pd_flag', type=bool, default=True)
net_args.add_argument('--cross_kp_flag', type=bool, default=True)
# net_args.add_argument('--cross_deform_flag', type=bool, default=True)
net_args.add_argument('--cross_kp_seg_flag', type=bool, default=True)
net_args.add_argument('--cross_kp_recon_flag', type=bool, default=True)
net_args.add_argument('--cross_deform_dim_input', type=int, default=768 * 2)
net_args.add_argument('--cross_seg_class', type=int, default=2)
net_args.add_argument('--cross_seg_dim_input', type=int, default=768 * 2)
net_args.add_argument('--partial_which_rot_metric', type=str, default='cosine',
                            help='loss selection for augmented rotation loss')
net_args.add_argument('--partial_which_ortho_metric', type=str, default='MSE',
                            help='loss selection for orthogonal loss')
net_args.add_argument('--n_keypoints', type=int, default=2,
                       help='type of keypoints')
net_args.add_argument('--cross_R_and_D_average_error', type=float, default=0.025,
                            help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_seg', type=float, default=1.0, help='weight of seg consistency loss')
net_args.add_argument('--cross_weight_feature', type=float, default=1.0, help='weight of feat consistency loss')
net_args.add_argument('--cross_weight_recon', type=float, default=1.0, help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_pd', type=float, default=1.0, help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_kp', type=float, default=1.0, help='weight of kp consistency loss')
# net_args.add_argument('--cross_weight_deform', type=float, default=1.0, help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_kp_seg', type=float, default=1.0, help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_kp_recon', type=float, default=0.25, help='weight of recon consistency loss')
net_args.add_argument('--cross_weight_R_and_D', type=float, default=1.0,
                  help='weight of r and d consistency loss')

######### Training arguments
train_args = parser.add_parser("train")
train_args.add_argument('-e', '--num-epochs', type=int, default=200,
                        help='maximum number of training epochs')
train_args.add_argument('-i', '--num-iterations', type=int, default=20000,
                        help='maximum number of training iterations')
train_args.add_argument('-b', '--batch-size', type=int, default=16,
                        help='batch size to train')
train_args.add_argument('--npt', type=int, default=24,
                        help='number of point per fragment')
train_args.add_argument('-t', '--num-thread', default=4, type=int,
                        help='number of threads for loading data')
train_args.add_argument('--no-augmentation', action="store_true",
                        help='no data augmentation if set true')
train_args.add_argument('-r','--resume-path', type=str, default=None,
                        help='Training using the pre-trained model')
train_args.add_argument('--shape-prior-dir', type=str, default=None,
                        help='Folder holding the Stage-1 category shape prior '
                             '(shape_prior_{train,test}_finer.ply and *_feature_embeddings.pt). '
                             'Defaults to <stage-1 run>/viz_cano derived from --resume-path.')
train_args.add_argument('--save-freq', type=int, default=20,
                        help='the frequency of saving the checkpoint (iters)')
train_args.add_argument('-lf','--log-freq', type=int, default=1,
                        help='the frequency of logging training info (iters)')
train_args.add_argument('--eval-freq', type=int, default=5000,
                        help='frequency of evaluation (iters)')
train_args.add_argument('--debug-mode', type=str, default=None,
                        help='if specified, train with a certain debug procedure')
train_args.add_argument('--sigma', type=float, default=0.06,
                     help='sigma from sdf to occ value')
train_args.add_argument('--rot-ref-tgt', action="store_true",
                        help='regress rotation with tgt as reference if set true')
train_args.add_argument('--topk', type=int, default=1,
                        help='number of permutations to pick when regressing rotation')
train_args.add_argument('--test_batch_size', type=int, default=1,
                        help='batch size to train')
train_args.add_argument('--shift', action='store_true',
                  help='scale and shift in training')
train_args.add_argument('--jitter', action='store_true',
                  help='jitter in training')
train_args.add_argument('--dropout_pt', action='store_true',
                  help='dropout input points in training')
train_args.add_argument('--test_aug', action='store_true',
                  help='use training augmentation in validation')
train_args.add_argument('--train_rot', type=str, default='so3', const=None,
                  help='rotation mode in training', choices=[None, 'z', 'so3', 'ico'],)   # by default so3, if --train_rot without following arg, then None 
train_args.add_argument('--test_rot', type=str, default=None,
                  help='rotation mode in validation', choices=[None, 'z', 'so3', 'ico'],)
train_args.add_argument('--group_test', action='store_true',
                  help='test all conditions in validation, in which case test_aug and test_rot are ineffective')
train_args.add_argument('--train_frac', type=float, default=1.0,
                       help='use less than 1.0 to test if the network can be trained with fewer data. ')


######### Learning rate arguments
lr_args = parser.add_parser("train_lr")
lr_args.add_argument('-lr', '--init-lr', type=float, default=1e-4,
                     help='the initial learning rate')
# lr_args.add_argument('-lrt', '--lr-type', type=str, default='exp_decay',
#                      help='learning rate schedule type: exp_decay | constant')
lr_args.add_argument('--decay-rate', type=float, default=0.5,
                     help='the rate of exponential learning rate decaying')
lr_args.add_argument('--decay-step', type=int, default=5000,
                     help='the frequency of exponential learning rate decaying')
lr_args.add_argument('--full_first_decay', type=int, default=140, help='')
lr_args.add_argument('--full_second_decay', type=int, default=180, help='')
lr_args.add_argument('--cross_lr', default=0.001 / 5., type=float)


######### Loss funtion arguments
loss_args = parser.add_parser("train_loss")
loss_args.add_argument('--temperature', type=float, default=3,
                       help='temperature in attention') # appears in modelnet models
### modelnet40 classification specific options
loss_args.add_argument('--attention-loss-type', type=str, default='no_reg',
                       help='composition of attention loss function')
loss_args.add_argument('--attention-margin', type=float, default=1.0,
                       help='weight of rotational attention loss wrt category classification loss')
loss_args.add_argument('--cls-attention-loss', action='store_true', 
                       help='if not set, only calculate category classification loss \
                             and leave rotational attention unsupervised, given model.flag=="attention"')
loss_args.add_argument('--anchor-ab-loss', action='store_true', 
                       help='if set anchor_ab_loss, apply bce loss on 12*12 matrix instead of 60*12, given model.flag=="permutation"')
loss_args.add_argument('--cross-ab', action='store_true', 
                       help='if set cross_ab, apply cross entropy loss on 12*12 matrix, on the input anchor dim, given model.flag=="permutation"')
loss_args.add_argument('--cross-ab-T', action='store_true', 
                       help='if set cross_ab_T, apply cross entropy loss on 12*12 matrix, on the template anchor dim, given model.flag=="permutation"')
### modelnet40 rotation registration specific options
loss_args.add_argument('--reg-r-cls-loss', action='store_true', 
                       help='if set, also use cross entropy loss on rotation classification in registration task \
                             besides binary classification on anchors, given model.flag=="permutation"')
### 3DMatch specific options
loss_args.add_argument('--loss-type', type=str, default='soft',
                       help='type of loss function')
loss_args.add_argument('--margin', type=float, default=1.0,
                       help='margin of hard batch loss')
loss_args.add_argument('--equi-alpha', type=float, default=0.0,
                       help='weight for equivariance loss')
loss_args.add_argument('--equi-beta', type=float, default=0.0,
                       help='weight for equivariance loss, given model.flag=="permutation"')
loss_args.add_argument('--equi-gamma', type=float, default=0.0,
                       help='weight for equivariance loss, given model.flag=="attention"')
loss_args.add_argument('--use-innerp', action='store_true', 
                       help='if set, use inner product instead of cross entropy loss for equivariance training, given beta or gamma > 0')
loss_args.add_argument('--equi-eta', type=float, default=0.0,
                       help='weight for equivariance loss, given model.flag=="attention" and normals==True and normal_for_sup==True')

### classification benchmark 

# loss_args.add_argument('--attention-pretrain-step', type=int, default=3000,
#                        help='step for scheduled pretrain (only used in attention model)')
art_args = parser.add_parser("equi_settings")
art_args.add_argument('--shape-type', type=str, default="DefineRequire",
                       help='type of loss function')
art_args.add_argument('--num-iters', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--global-rot', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--nmasks', type=int, default=2,
                       help='type of loss function')
art_args.add_argument('--njoints', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--use-equi', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--bsz', type=int, default=32,
                       help='type of loss function')
art_args.add_argument('--part-pred-npoints', type=int, default=128,
                       help='type of loss function')
art_args.add_argument('--model-type', type=str, default='so3pose',
                       help='type of loss function')
art_args.add_argument('--decoder-type', type=str, default='regular',
                       help='type of loss function')
art_args.add_argument('--inv-attn', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--orbit-attn', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--topk', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--slot-iters', type=int, default=3,
                       help='type of loss function')
art_args.add_argument('--dataset-type', type=str, default='Real',
                       help='type of loss function')
art_args.add_argument('--rot-factor', type=float, default=0.5,
                       help='joint rotation range')
art_args.add_argument('--init-radius', type=float, default=0.2,
                       help='type of loss function')
art_args.add_argument('--rot-anchors', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--translation', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--feat-pooling', type=str, default='mean',
                       help='type of loss function')
art_args.add_argument('--cent-trans', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--soft-attn', type=int, default=0,
                       help='type of loss function')
# art_args.add_argument('--', type=int, default=0,
#                        help='type of loss function')
art_args.add_argument('--recon-prior', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--factor', type=float, default=0.9,
                       help='type of loss function')
art_args.add_argument('--queue-len', type=int, default=200,
                       help='type of loss function')
# art_args.add_argument('--factor', type=float, default=0.9,
#                        help='type of loss function')
art_args.add_argument('--glb-recon-factor', type=float, default=2.0,
                       help='type of loss function')
art_args.add_argument('--slot-recon-factor', type=float, default=4.0,
                       help='type of loss function')
art_args.add_argument('--use-sigmoid', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--lr-adjust', type=int, default=2,
                       help='type of loss function')
art_args.add_argument('--n-dec-steps', type=int, default=20,
                       help='type of loss function')
art_args.add_argument('--lr-decay-factor', type=float, default=0.7,
                       help='type of loss function')
art_args.add_argument('--use-flow-reg', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--pre-compute-delta', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--use-multi-sample', type=int, default=1,
                       help='if using fixed multiple rotation')
art_args.add_argument('--n-samples', type=int, default=100,
                       help='number of multiple frame input for the same object')
art_args.add_argument('-pal', '--partial', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--use-axis-queue', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--exp-indicator', type=str, default='xxx',
                       help='type of loss function')
art_args.add_argument('--loss-weight-reg', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--est-normals', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--kpconv-kanchor', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--cur-stage', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--r-representation', type=str, default='quat',
                       help='type of loss function')
art_args.add_argument('--slot-single-mode', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--sel-mode', type=int, default=-1,
                       help='type of loss function')
art_args.add_argument('--sel-mode-trans', type=int, default=-1,
                       help='type of loss function')
art_args.add_argument('--permute-modes', type=int, default=1,
                       help='type of loss function')
art_args.add_argument('--use-2d', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--use-inv-angles', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--rot-angle-factor', type=float, default=0.5,
                       help='type of loss function')
art_args.add_argument('--pred-axis', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--pred-pv-equiv', type=int, default=0,
                       help='type of loss function')
art_args.add_argument('--mtx-based-axis-regression', type=bool, default=False,
                       help='type of loss function')
art_args.add_argument('--axis-reg-stra', type=int, default=0,
                       help='type of loss function')  # axis_reg_stra # --axis-reg-stra=1
art_args.add_argument('--glb-single-cd', type=int, default=0,
                       help='type of loss function') # slot_single_cd
art_args.add_argument('--slot-single-cd', type=int, default=0,
                       help='type of loss function') # slot_single_cd
art_args.add_argument('--rel-for-points', type=int, default=0,
                       help='type of loss function') # slot_single_cd
art_args.add_argument('--feat-partition', type=int, default=0,
                       help='type of loss function') # slot_single_cd
art_args.add_argument('--use-art-mode', type=bool, default=False,
                       help='type of loss function')
art_args.add_argument('--with-part-proposal', type=bool, default=True, # with_part_proposal
                       help='type of loss function')
art_args.add_argument('--add-normal-noise', type=float, default=-1,
                       help='type of loss function') # slot_single_cd # add_normal_noise
# eval_data_sv_dict # eval_data_sv_dict_fn
art_args.add_argument('--eval_data_sv_dict_fn', type=str, default="/data1/sim/equi_arti_pose",
                       help='type of loss function') # slot_single_cd # add_normal_noise
##############################################################################################
art_args.add_argument('--base_normalize', default='unit_box', type=str)
# dataset parameters
art_args.add_argument('--base_loaded_npoints', default=1024, type=int,
                  help='number of points in the loaded point cloud')
art_args.add_argument('--base_resample_npoints', default=1024, type=int,
                  help='number of points after sampling the point cloud')


art_args = parser.add_parser("parallel")
art_args.add_argument('--local_rank', type=int, default=0,
                       help='type of loss function')


######### Eval arguments
eval_args = parser.add_parser("eval")

######### Test arguments
test_args = parser.add_parser("test")

opt = parser.parse_args()


opt.mode = opt.run_mode