import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,GATConv ,global_mean_pool
from torch_geometric.data import Data, Batch


class GCNNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_gcn_layers=3, num_gat_layers=4):
        super(GCNNet, self).__init__()
        # 多层 GCN
        self.gcn_layers = nn.ModuleList()
        self.batch_norm_gcn = nn.ModuleList()
        for _ in range(num_gcn_layers):
            self.gcn_layers.append(GCNConv(input_dim, hidden_dim))
            self.batch_norm_gcn.append(nn.BatchNorm1d(hidden_dim))  
            input_dim = hidden_dim  
        self.gcn_intermediate_gradients = []
        self.gat_intermediate_gradients = []
        self.gat_layers = nn.ModuleList()
        self.batch_norm_gat = nn.ModuleList()
        for _ in range(num_gat_layers):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim))
            self.batch_norm_gat.append(nn.BatchNorm1d(hidden_dim))  
        self.relu = nn.ReLU()
    def forward(self, x, edge_index, batch=None):
        self.gcn_intermediate_gradients = [None] * len(self.gcn_layers)
        self.gat_intermediate_gradients = [None] * len(self.gat_layers)
        # GCN 层
        for i, gcn in enumerate(self.gcn_layers):
            x = gcn(x, edge_index)
            x = self.batch_norm_gcn[i](x)  
            x = self.relu(x)

            def hook_gcn_grad(grad, layer_idx=i):
                self.gcn_intermediate_gradients[layer_idx] = grad
            self.gcn_intermediate_gradients.append(None)  
   
        return x


class SimpleMLPx(nn.Module):
    def __init__(self, num_snp, embedding_dim, hidden_dim, dropout_prob=0.3):
        super(SimpleMLPx, self).__init__()
        self.fc1 = nn.Linear(num_snp * 128, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout = nn.Dropout(dropout_prob)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)  
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x 



class SimpleMLP(nn.Module):
    def __init__(self, num_snp, embedding_dim, hidden_dim, dropout_prob=0.0):
        super(SimpleMLP, self).__init__()
        self.embedding = nn.Embedding(3, embedding_dim)  
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout = nn.Dropout(dropout_prob)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.embedding(x)  # (batch_size, num_snp, embedding_dim)
        x = self.fc1(x)  # (batch_size, num_snp, hidden_dim)
        x = x.permute(0, 2, 1)  # (batch_size, hidden_dim, num_snp)
        x = self.bn1(x)  
        x = x.permute(0, 2, 1)  # (batch_size, num_snp, hidden_dim)
        x = self.relu(x)
        #x = self.dropout(x)
        x = self.fc2(x)  # (batch_size, num_snp, hidden_dim // 2)
        x = x.permute(0, 2, 1)  # (batch_size, hidden_dim // 2, num_snp)
        x = self.bn2(x)  
        x = x.permute(0, 2, 1)  # (batch_size, num_snp, hidden_dim // 2)
        x = self.relu(x)
        #x = self.dropout(x)
        return x  # (batch_size, num_snp, hidden_dim // 2)

class ContrastiveLearningModel(nn.Module):
    def __init__(self, gcn, mlp, mlpx, embedding_dim, num_classes=2):
        super(ContrastiveLearningModel, self).__init__()
        self.temperature = nn.Parameter(torch.tensor([0.07]))  
        self.gcn = gcn
        self.mlp = mlp
        self.mlpx = mlpx
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)

        #self.fc_gene = nn.Linear(mlp.fc2.out_features, embedding_dim)  
        self.fc_brain = nn.Linear(gcn.gat_layers[-1].out_channels, embedding_dim)  
        self.pooling = nn.AdaptiveAvgPool1d(1)
 
        self.fc_class = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            #nn.Dropout(0),
            nn.Linear(128, num_classes)
        )
        self.brain_features = None
        self.gene_features = None
        self.brain_gradients = None

    def restructure_brain_features(self, brain_features, batch):

        batch_size = batch.max().item() + 1  
        num_nodes = brain_features.size(0)
        hidden_dim = brain_features.size(1)
        nodes_per_graph = num_nodes // batch_size  
        restructured_features = torch.zeros(batch_size, nodes_per_graph, hidden_dim, device=brain_features.device)
        for i in range(batch_size):
            mask = (batch == i)
            graph_nodes = brain_features[mask]
            restructured_features[i, :graph_nodes.size(0)] = graph_nodes
        return restructured_features

    def brain_features_hook(self, grad):
        self.brain_gradients = grad

    def forward(self, gene_features, data_list):
        gene_encoded = self.mlp(gene_features)  # [batch_size, hidden_dim]
        gene_pooled = self.mlpx(gene_encoded)
        batch = Batch.from_data_list(data_list)
        brain_features = self.gcn(batch.x, batch.edge_index, batch.batch)  # [num_nodes, hidden_dim]
        self.brain_features = brain_features  
        restructured_brain_features = self.restructure_brain_features(brain_features, batch.batch)

        gcn_out_pooled = global_mean_pool(brain_features, batch.batch)  # [batch_size, hidden_dim]
        combined_embedding = torch.cat([ gene_pooled, gcn_out_pooled], dim=1)

        return  gene_pooled, gcn_out_pooled, combined_embedding, gene_encoded, restructured_brain_features


def contrastive_loss(gene_embeddings, brain_embeddings,  labels, temperature):
    batch_size = gene_embeddings.size(0)
    gene_embeddings = F.normalize(gene_embeddings, p=2, dim=1)
    brain_embeddings = F.normalize(brain_embeddings, p=2, dim=1)
    similarity_matrix = torch.matmul(gene_embeddings, brain_embeddings.T) / temperature
    labels_expanded = labels.unsqueeze(1)
    mask = torch.eq(labels_expanded, labels_expanded.T).float()  
    positive_similarity = torch.sum(torch.exp(similarity_matrix) * mask, dim=1) + 1e-8
    all_similarity = torch.sum(torch.exp(similarity_matrix), dim=1)
    contrastive_loss = -torch.log(positive_similarity / all_similarity).mean()
    return  contrastive_loss

def init_kaiming(layer):
    if isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, (GCNConv, GATConv)):
        nn.init.kaiming_normal_(layer.lin.weight, mode='fan_in', nonlinearity='relu')
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

def initialize_weights(model, init_method='kaiming'):
    for layer in model.modules():
        if init_method == 'kaiming':
            init_kaiming(layer)

def create_model(num_snp, embedding_dim, gcn_input_dim, mlp_hidden_dim, gcn_hidden_dim, gcn_output_dim ,num_classes=2):
    gcn = GCNNet(input_dim=gcn_input_dim, hidden_dim=gcn_hidden_dim, output_dim=gcn_output_dim)
    mlp = SimpleMLP(num_snp=num_snp, embedding_dim=embedding_dim,hidden_dim=mlp_hidden_dim)
    mlpx = SimpleMLPx(num_snp=num_snp, embedding_dim=embedding_dim,hidden_dim=mlp_hidden_dim)
    model = ContrastiveLearningModel(gcn=gcn, mlp=mlp, mlpx=mlpx, embedding_dim=embedding_dim, num_classes=num_classes)
    initialize_weights(model, init_method='kaiming')  # 使用 Kaiming 初始化
    model.mlp.embedding.weight.requires_grad = True
    return model

