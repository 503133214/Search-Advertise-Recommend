
import torch
import torch.nn as nn

class CTRMLP(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=8):
        super().__init__()

        # 1. Embedding
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)

        # 2. MLP
        input_dim = emb_dim * 2 + 3

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, user_ids, item_ids, dense_features):
        # [B] -> [B, 8]
        user_vec = self.user_emb(user_ids)
        item_vec = self.item_emb(item_ids)

        # [B, 8] + [B, 8] + [B, 3] -> [B, 19]
        x = torch.cat(
            [user_vec, item_vec, dense_features],
            dim=1
        )

        # [B, 19] -> [B, 1] -> [B]
        logits = self.mlp(x).squeeze(-1)
        
        return logits


# 3. 构造测试数据
B = 32

user_ids = torch.randint(0, 1000, (B,))
item_ids = torch.randint(0, 10000, (B,))
dense_features = torch.randn(B, 3)

labels = torch.randint(0, 2, (B,)).float()


# 4. 初始化模型
model = CTRMLP(1000, 10000)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


# 5. 一次完整训练
model.train()

optimizer.zero_grad()

logits = model(user_ids, item_ids, dense_features)

loss = criterion(logits, labels)

loss.backward()

optimizer.step()


# 6. 检查结果
print("Logits shape:", logits.shape)
print("Loss:", loss.item())

# 7. 推理时才转换成概率
model.eval()

with torch.no_grad():
    logits = model(user_ids, item_ids, dense_features)
    probs = torch.sigmoid(logits)

print("Predictions shape:", probs.shape)
