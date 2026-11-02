
import torch
import torch.nn as nn

class CTRMLP(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=8):
        super().__init__()
        # TODO: 定义 Embedding 和 MLP

    def forward(self, user_ids, item_ids, dense_features):
        # TODO: 返回 raw logits, shape [B]
        pass


# 测试数据
B = 32
user_ids = torch.randint(0, 1000, (B,))
item_ids = torch.randint(0, 10000, (B,))
dense_features = torch.randn(B, 3)
labels = torch.randint(0, 2, (B,)).float()

model = CTRMLP(1000, 10000)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.BCEWithLogitsLoss()

# TODO: 实现一次训练
# 包括 forward、loss、backward、optimizer.step()

