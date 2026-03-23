from modelx4 import create_model
from modely3 import densenet121_3d
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFusion(nn.Module):
    def __init__(self, dim1, dim2):
        super(WeightedFusion, self).__init__()

        # 两个可学习的权重参数
        self.weight1 = nn.Parameter(torch.FloatTensor([1.0]))  # 初始化权重1
        self.weight2 = nn.Parameter(torch.FloatTensor([1.0]))  # 初始化权重2

    def forward(self, x1, x2):
        # 拼接两个特征
        x = torch.cat([x1, x2], dim=1)  # 在特征维度上拼接
        # 使用Softmax对权重进行归一化，确保权重和为1
        weights = F.softmax(torch.stack([self.weight1, self.weight2]), dim=0)
        # 对拼接后的特征进行加权
        # 这里我们将权重应用到拼接后的特征上
        # 例如，weights[0] 用于 x1 的部分，weights[1] 用于 x2 的部分
        split_size = x1.size(1)  # 获取 x1 的特征维度
        x_weighted = torch.cat([
            weights[0] * x[:, :split_size],  # 对 x1 的部分加权
            weights[1] * x[:, split_size:]   # 对 x2 的部分加权
        ], dim=1)

        return x_weighted


class fusionModel(nn.Module):
    def __init__(self, num_classes=2,
                 num_snp = 47, mlp_hidden_dim = 256, embedding_dim = 256 , gcn_input_dim = 1, gcn_hidden_dim = 128, gcn_output_dim = 64):
        super(fusionModel, self).__init__()
        self.branch_cnn = densenet121_3d(num_classes=num_classes)
        self.branch_gnn = create_model(num_snp, embedding_dim, gcn_input_dim, mlp_hidden_dim, gcn_hidden_dim, gcn_output_dim, num_classes)
        self.temperature = nn.Parameter(torch.tensor([0.07]))
        # 分类层
        self.fusion = WeightedFusion(dim1=376, dim2=256)
        concat_dim = 368 + 256
        self.fc_class = nn.Sequential(
            nn.Linear(concat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
        # self.fc_class = nn.Sequential(
        #     nn.Linear(256, 128),
        #     nn.BatchNorm1d(128),
        #     nn.ReLU(),
        #     nn.Dropout(0.5),
        #     nn.Linear(128, num_classes)
        # )

    def forward(self, smri_feature, gene_feature, data_list):
        # cnn branch
        y = self.branch_cnn(smri_feature)
        gene_embeddings, brain_embeddings , x ,f1 , f2= self.branch_gnn(gene_feature,data_list)
        #z = torch.cat([y, x], dim=1)
        z = self.fusion(y , x)
        cls = self.fc_class(z)
        return gene_embeddings, brain_embeddings, cls, f1 ,f2
