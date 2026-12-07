import sys
import os
import torch
sys.path.append(os.path.join(os.path.dirname(__file__),'vgtk') )

from SPConvNets.trainer_stage1 import Trainer
from SPConvNets.options import opt


with torch.autograd.set_detect_anomaly(False):
    if __name__ == '__main__':
        opt.model.model = "I_RED_rd"
        trainer = Trainer(opt)
        if opt.mode == 'train':
            trainer.train()
        elif opt.mode == 'test':
            trainer.test()
