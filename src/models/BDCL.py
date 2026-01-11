import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def choose_check(n):
    for i in range(2, int(math.sqrt(n)) + 1):
        if n % i == 0:
            return i
    return n


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


## 添加矩阵稀疏化

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight, gain=1.414)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x, adj):
        output = torch.matmul(x, self.weight)
        if self.bias is not None:
            output += self.bias
        output = F.relu(torch.matmul(adj, output))
        return output


class DynamicGraphConvolution(GraphConvolution):
    def __init__(self, in_features, out_features, bias=True):
        super(DynamicGraphConvolution, self).__init__(in_features, out_features, bias)

    def forward(self, x, adj=None):
        if adj is None:
            adj = self.normalize_adjacency_matrix(x)
        output = torch.matmul(x, self.weight)
        if self.bias is not None:
            output += self.bias
        output = F.relu(torch.matmul(adj, output))
        return output

    def compute_similarity(self, x):
        x_norm = torch.norm(x, p=2, dim=-1, keepdim=True)  # 计算范数
        x_norm = torch.clamp(x_norm, min=1e-8)  # 防止除以零
        x_normalized = x / x_norm  # 归一化特征矩阵
        similarity = torch.bmm(x_normalized, x_normalized.permute(0, 2, 1))  # 计算余弦相似度
        return similarity

    def normalize_adjacency_matrix(self, x):
        adj = self.compute_similarity(x)
        rowsum = torch.sum(adj, dim=-1)
        mask = torch.zeros_like(rowsum)
        mask[rowsum == 0] = 1
        rowsum += mask
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)
        # 归一化邻接矩阵
        adj = torch.bmm(torch.bmm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        return adj


class GRUFusion(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.gru = nn.GRU(feat_dim, feat_dim, batch_first=True)

    def forward(self, features):
        # 沿层维度堆叠 [batch, nodes, layers, feat]
        stacked = torch.stack(features, dim=2)
        batch, nodes, layers, feat = stacked.shape
        # 展平节点维度
        gru_in = stacked.view(batch * nodes, layers, feat)
        # GRU处理
        _, hidden = self.gru(gru_in)
        # 取最终隐藏状态
        return hidden[-1].view(batch, nodes, feat)


class OverlayDynamicGraphConvolution(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, num_layers=3, bias=True):
        super(OverlayDynamicGraphConvolution, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(DynamicGraphConvolution(in_features, hidden_features, bias=bias))
        for _ in range(num_layers - 2):
            self.layers.append(DynamicGraphConvolution(hidden_features, hidden_features, bias=bias))
        self.layers.append(DynamicGraphConvolution(hidden_features, out_features, bias=bias))
        self.fusion = GRUFusion(hidden_features)

    def forward(self, x, adj=None):
        G_feature = []
        for layer in self.layers:
            x = layer(x, adj)
            G_feature.append(x)
        fused = self.fusion(G_feature)
        return x, G_feature, fused


class BDCL(nn.Module):
    def __init__(self, num_classes, Features, channels, ffd, lay_num, Glay_num, dropout_rate):
        super(BDCL, self).__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.numt = Features
        self.model_dim = channels
        self.token_num = channels*2
        self.num_heads = choose_check(Features)
        self.dim_feedforward = ffd
        self.num_encoder_layers = lay_num

        self.to_patch_embedding = nn.Sequential(
            nn.Conv1d(self.model_dim, self.token_num, 1, padding=1 // 2, groups=1),
            nn.LayerNorm (self.numt),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        self.trans = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.numt,
                nhead=self.num_heads,
                dim_feedforward=self.dim_feedforward,
                dropout=dropout_rate,
                activation='relu',
                batch_first=True,
            ),
            self.num_encoder_layers,
            norm=nn.LayerNorm(self.numt),
        )
        self.dynamic_gcn = OverlayDynamicGraphConvolution(self.numt, self.model_dim, self.model_dim,
                                                          num_layers=Glay_num)
        self.bn = nn.BatchNorm1d(self.token_num )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, self.model_dim)),
            nn.Flatten(),
            nn.Dropout(dropout_rate)
        )
        self.fc1 = nn.Linear(self.model_dim * self.model_dim, self.num_classes)  # 初始化为 None，待模型通过前向传播获取正确尺寸
        self.fc2 = nn.Linear(self.model_dim, self.num_classes)
        self.fc3 = nn.Linear(self.model_dim, self.model_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.to_patch_embedding(x.transpose(1, 2))  # 转置为 (batch_size, channels, numt)
        trans_out_a = self.trans(x)
        trans_out = self.relu(self.bn(trans_out_a))
        DG_out, G_feature, fused = self.dynamic_gcn(trans_out)
        P_out = self.pool(fused)
        c_out = self.fc3(P_out)
        # out = DG_out.contiguous().view(P_out.size()[0], -1)
        out = self.fc2(P_out)
        return out, G_feature, trans_out_a, P_out, c_out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    x = torch.rand(64, 128, 64).to(DEVICE)
    model = BDCL(2, 128, 64, 32, 2, 3, 0.2).to(DEVICE)
    print(count_parameters(model))
    y, _, _, _, _ = model(x)
    print(model)
    print(y)