from modelx4 import create_model
from modely3 import densenet121_3d
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFusion(nn.Module):
    def __init__(self, dim1, dim2):
        super(WeightedFusion, self).__init__()

        self.weight1 = nn.Parameter(torch.FloatTensor([1.0]))  
        self.weight2 = nn.Parameter(torch.FloatTensor([1.0]))  

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)  

        weights = F.softmax(torch.stack([self.weight1, self.weight2]), dim=0)
        split_size = x1.size(1)  
        x_weighted = torch.cat([
            weights[0] * x[:, :split_size],  
            weights[1] * x[:, split_size:]  
        ], dim=1)

        return x_weighted


class fusionModel(nn.Module):
    def __init__(self, num_classes=2,
                 num_snp = 47, mlp_hidden_dim = 256, embedding_dim = 256 , gcn_input_dim = 1, gcn_hidden_dim = 128, gcn_output_dim = 64):
        super(fusionModel, self).__init__()
        self.branch_cnn = densenet121_3d(num_classes=num_classes)
        self.branch_gnn = create_model(num_snp, embedding_dim, gcn_input_dim, mlp_hidden_dim, gcn_hidden_dim, gcn_output_dim, num_classes)
        self.temperature = nn.Parameter(torch.tensor([0.07]))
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


    def forward(self, smri_feature, gene_feature, data_list):
        # cnn branch
        y = self.branch_cnn(smri_feature)
        gene_embeddings, brain_embeddings , x ,f1 , f2= self.branch_gnn(gene_feature,data_list)
        #z = torch.cat([y, x], dim=1)
        z = self.fusion(y , x)
        cls = self.fc_class(z)
        return gene_embeddings, brain_embeddings, cls, f1 ,f2
