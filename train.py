import json
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score
from model import Network, split

torch.manual_seed(42)
x, test, y, targets = split()
baseline = LogisticRegression(max_iter=1000).fit(x.flatten(1), y)
net = Network()
optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
loss_fn = torch.nn.CrossEntropyLoss()
for epoch in range(25):
    for idx in torch.randperm(len(y)).split(64):
        optimizer.zero_grad()
        loss = loss_fn(net(x[idx]), y[idx])
        loss.backward()
        optimizer.step()

net.eval()
with torch.no_grad():
    pred = net(test).argmax(1)
metrics = dict(train=len(y), test=len(targets), correct=int((targets == pred).sum()),
               baseline=accuracy_score(targets, baseline.predict(test.flatten(1))),
               matrix=confusion_matrix(targets, pred).tolist())
print(metrics)
torch.save(net.state_dict(), "digits.pt")
with open("metrics.json", "w") as f:
    json.dump(metrics, f)

