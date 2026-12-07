from __future__  import print_function
import torch.nn as nn
import torch.nn.functional as F
from SPConvNets.models.atlas.utils import *


class linearTransformMLP(nn.Module):

    def __init__(self, nlatent = 1024):
        super(linearTransformMLP, self).__init__()

        self.conv1 = torch.nn.Conv1d(nlatent, nlatent//2, 1)
        self.conv2 = torch.nn.Conv1d(nlatent//2, nlatent//2, 1)
        self.conv3 = torch.nn.Conv1d(nlatent//2, 16, 1)
        self.bn1 = torch.nn.BatchNorm1d(nlatent//2)
        self.bn2 = torch.nn.BatchNorm1d(nlatent//2)
        self.th = nn.Tanh()

    def forward(self, x):

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.th(self.conv3(x))
        x = x.view(x.size(0),4,4).contiguous()
        return x

class linearAdj(nn.Module):

    def __init__(self, dim = 3,nlatent = 1024):
        super(linearAdj, self).__init__()

        self.conv1 = torch.nn.Conv1d(nlatent, nlatent//2, 1)
        self.conv2 = torch.nn.Conv1d(nlatent//2, nlatent//2, 1)
        self.conv3 = torch.nn.Conv1d(nlatent//2, (dim+1)*3, 1)
        self.bn1 = torch.nn.BatchNorm1d(nlatent//2)
        self.bn2 = torch.nn.BatchNorm1d(nlatent//2)
        self.th = nn.Tanh()
        self.dim = dim

    def forward(self, x):

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.th(self.conv3(x))
        R = x[:,0:self.dim*3].view(x.size(0),self.dim,3).contiguous()
        T = x[:,self.dim*3:].view(x.size(0),1,3).contiguous()
        return R,T

class mlpAdj(nn.Module):
    def __init__(self, nlatent = 1024):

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
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.th(self.conv4(x))
        return x

class patchDeformationMLP(nn.Module):

    def __init__(self,patchDim=2,patchDeformDim=3,tanh=True):

        super(patchDeformationMLP, self).__init__()
        layer_size = 128
        self.tanh=tanh
        self.conv1 = torch.nn.Conv1d(patchDim, layer_size, 1)
        self.conv2 = torch.nn.Conv1d(layer_size, layer_size, 1)
        self.conv3 = torch.nn.Conv1d(layer_size, patchDeformDim, 1)
        self.bn1 = torch.nn.BatchNorm1d(layer_size)
        self.bn2 = torch.nn.BatchNorm1d(layer_size)
        self.th = nn.Tanh()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        if self.tanh:
            x = self.th(self.conv3(x))
        else:
            x = self.conv3(x)
        return x

class PointNetfeat(nn.Module):
    def __init__(self, npoint = 2500, nlatent = 1024):

        super(PointNetfeat, self).__init__()
        self.conv1 = torch.nn.Conv1d(3, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, nlatent, 1)
        self.lin = nn.Linear(nlatent, nlatent)

        self.bn1 = torch.nn.BatchNorm1d(64)
        self.bn2 = torch.nn.BatchNorm1d(128)
        self.bn3 = torch.nn.BatchNorm1d(nlatent)
        self.bn4 = torch.nn.BatchNorm1d(nlatent)

        self.npoint = npoint
        self.nlatent = nlatent

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x,_ = torch.max(x, 2)
        x = x.view(-1, self.nlatent)
        x = F.relu(self.bn4(self.lin(x).unsqueeze(-1)))
        return x[...,0]

class AtlasNet(nn.Module):

    def __init__(self, options):

        super(AtlasNet, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.patchDim = options.patchDim

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.decoder = nn.ModuleList([mlpAdj(nlatent = 2 +self.nlatent) for i in range(0,self.npatch)])

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []
        for i in range(0,self.npatch):

            rand_grid = torch.FloatTensor(x.size(0),self.patchDim,self.npoint//self.npatch).cuda()
            rand_grid.data.uniform_(0,1)
            rand_grid[:,2:,:] = 0
            patches.append(rand_grid[0].transpose(1,0))

            y = x.unsqueeze(2).expand(x.size(0),x.size(1), rand_grid.size(2)).contiguous()
            y = torch.cat( (rand_grid, y), 1).contiguous()
            outs.append(self.decoder[i](y))

        return torch.cat(outs,2).transpose(2,1).contiguous(), patches


class AtlasNetLinAdj(nn.Module):

    def __init__(self, options):

        super(AtlasNetLinAdj, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.patchDim = options.patchDim

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.linearTransformMatrix = nn.ModuleList(linearAdj(dim=self.patchDim,nlatent=self.nlatent) for i in range(0,self.npatch))

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []
        for i in range(0,self.npatch):

            rand_grid = torch.FloatTensor(x.size(0),self.patchDim,self.npoint//self.npatch).cuda()
            rand_grid.data.uniform_(0,1)
            rand_grid[:,2:,:] = 0
            patches.append(rand_grid[0].transpose(1,0))

            R,T = self.linearTransformMatrix[i](x.unsqueeze(2))
            rand_grid = torch.bmm(rand_grid.transpose(2,1),R) + T
            outs.append(rand_grid)
        return torch.cat(outs,2).transpose(2,1).contiguous(), patches


class PointTransMLPAdj(nn.Module):

    def __init__(self, options):

        super(PointTransMLPAdj, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.nbatch = options.nbatch
        self.dim = options.patchDim

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.decoder = nn.ModuleList([mlpAdj(nlatent = self.dim + self.nlatent) for i in range(0,self.npatch)])

        self.grid = []
        for patchIndex in range(self.npatch):
            patch = torch.nn.Parameter(torch.FloatTensor(1,self.dim,self.npoint//self.npatch))
            patch.data.uniform_(0,1)
            patch.data[:,2:,:]=0
            self.register_parameter("patch%d"%patchIndex,patch)
            self.grid.append(patch)

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []

        for i in range(0,self.npatch):

            rand_grid = self.grid[i].expand(x.size(0),-1,-1)
            patches.append(rand_grid[0].transpose(1,0))

            y = x.unsqueeze(2).expand(x.size(0),x.size(1), rand_grid.size(2)).contiguous()
            y = torch.cat( (rand_grid, y), 1).contiguous()
            outs.append(self.decoder[i](y))

        return torch.cat(outs,2).transpose(2,1).contiguous(), patches


class PointTransLinAdj(nn.Module):

    def __init__(self, options):

        super(PointTransLinAdj, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.patchDim = options.patchDim
        self.patchDeformDim = options.patchDeformDim
        self.nbatch = options.nbatch

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.linearTransformMatrix = nn.ModuleList(linearAdj(dim=self.patchDim,nlatent=self.nlatent) for i in range(0,self.npatch))
        self.patchDeformation = nn.ModuleList(patchDeformationMLP(patchDim = self.patchDim, patchDeformDim = self.patchDeformDim) for i in range(0,self.npatch))

        self.grid = []
        for patchIndex in range(self.npatch):
            patch = torch.nn.Parameter(torch.FloatTensor(1,self.patchDim,self.npoint//self.npatch))
            patch.data.uniform_(0,1)
            patch.data[:,2:,:]=0
            self.register_parameter("patch%d"%patchIndex,patch)
            self.grid.append(patch)

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []
        for i in range(0,self.npatch):

            rand_grid =self.grid[i].expand(x.size(0),-1,-1).transpose(2,1)
            patches.append(rand_grid[0])

            R,T = self.linearTransformMatrix[i](x.unsqueeze(2))
            rand_grid = torch.bmm(rand_grid,R) + T
            outs.append(rand_grid)

        return torch.cat(outs,1).contiguous().contiguous(), patches


class PatchDeformMLPAdj(nn.Module):

    def __init__(self, options):

        super(PatchDeformMLPAdj, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.nbatch = options.nbatch
        self.patchDim = options.patchDim
        self.patchDeformDim = options.patchDeformDim

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.decoder = nn.ModuleList([mlpAdj(nlatent = self.patchDeformDim + self.nlatent) for i in range(0,self.npatch)])
        self.patchDeformation = nn.ModuleList(patchDeformationMLP(patchDim = self.patchDim, patchDeformDim = self.patchDeformDim) for i in range(0,self.npatch))

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []
        for i in range(0,self.npatch):

            rand_grid = torch.FloatTensor(x.size(0),self.patchDim,self.npoint//self.npatch).cuda()
            rand_grid.data.uniform_(0,1)
            rand_grid[:,2:,:] = 0
            rand_grid = self.patchDeformation[i](rand_grid.contiguous())
            patches.append(rand_grid[0].transpose(1,0))

            y = x.unsqueeze(2).expand(x.size(0),x.size(1), rand_grid.size(2)).contiguous()
            y = torch.cat( (rand_grid, y), 1).contiguous()
            outs.append(self.decoder[i](y))

        return torch.cat(outs,2).transpose(2,1).contiguous(), patches


class PatchDeformLinAdj(nn.Module):

    def __init__(self, options):

        super(PatchDeformLinAdj, self).__init__()

        self.npoint = options.npoint
        self.npatch = options.npatch
        self.nlatent = options.nlatent
        self.patchDim = options.patchDim
        self.patchDeformDim = options.patchDeformDim

        self.encoder = PointNetfeat(self.npoint,self.nlatent)
        self.linearTransformMatrix = nn.ModuleList(linearAdj(dim = self.patchDeformDim,nlatent=self.nlatent) for i in range(0,self.npatch))
        self.patchDeformation = nn.ModuleList(patchDeformationMLP(patchDim = self.patchDim, patchDeformDim = self.patchDeformDim) for i in range(0,self.npatch))

    def forward(self, x):

        x = self.encoder(x.transpose(2,1).contiguous())

        outs = []
        patches = []

        for i in range(0,self.npatch):

            rand_grid = torch.FloatTensor(x.size(0),self.patchDim,self.npoint//self.npatch).cuda()
            rand_grid.data.uniform_(0,1)
            rand_grid[:,2:,:] = 0

            rand_grid = self.patchDeformation[i](rand_grid.contiguous()).transpose(2,1)
            patches.append(rand_grid[0])

            R,T = self.linearTransformMatrix[i](x.unsqueeze(2))
            rand_grid = torch.bmm(rand_grid,R) + T
            outs.append(rand_grid)

        return torch.cat(outs,1).contiguous().contiguous(), patches

class MODEL_LIST:
    def __init__(self, options):
        if options.adjust == 'mlp':
             self.models = {'AtlasNet':AtlasNet,'PointTranslation':PointTransMLPAdj,'PatchDeformation':PatchDeformMLPAdj}
        elif options.adjust == 'linear':
             self.models = {'AtlasNet':AtlasNetLinAdj,'PointTranslation':PointTransLinAdj,'PatchDeformation':PatchDeformLinAdj}
        else:
            print(colors.FAIL,"ERROR please select the model from : ",colors.ENDC)
            print("   > mlp")
            print("   > linear")
            exit()

        self.type = self.models.keys()

    def load(self,options):

        return self.models[options.model_atlas](options).cuda()
