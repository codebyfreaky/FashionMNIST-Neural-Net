import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5),(0.5))
])
t_set = datasets.FashionMNIST(root="./data",train=True,download=True,transform=transform)
te_set = datasets.FashionMNIST(root="./data",train=False,download=True,transform=transform)
t_loder = DataLoader(t_set,batch_size=64,shuffle=True)
te_loder = DataLoader(te_set,batch_size=64,shuffle=False)

class FASION_NET(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.leyer1 = nn.Linear(784,256)
        self.relu = nn.ReLU()
        self.leyer2 = nn.Linear(256,128)
        self.relu2 = nn.ReLU()
        self.leyer3 = nn.Linear(128,10)
    
        
    def forward(self,x):
        x = self.flatten(x)
        x = self.relu(self.leyer1(x))
        x = self.relu2(self.leyer2(x))
        x = self.leyer3(x)   
        return x
    
model = FASION_NET()
critertion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

for epoch in range(5):
    model.train
    train_loss = 0
    correct = 0
    total = 0
    for images ,labels in t_loder :
        outputs = model(images)
        loss = critertion(outputs,labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        
        _, predict = torch.max(outputs,1)
        total += labels.size(0)
        correct += (predict == labels).sum().item()
    avg_loss = train_loss / len(t_loder)      
    accuracy = 100 * correct / total
    print(f"EPOCH : {epoch +1}  |  AVG_LOSS : {avg_loss:.2f}  |  ACCURACY : {accuracy:.2f}")
    model.eval()
    te_loss = 0
    correct = 0 
    total = 0
    with torch.no_grad():
        for images , labels in te_loder :
            outputs = model(images)
            loss = critertion(outputs,labels)
            
            _,predict = torch.max(outputs,1)
            total += labels.size(0)
            correct += (predict==labels).sum().item()
        test_acc = 100 * correct/total
        print(f"FINAL_TEST_ACCURACY : {test_acc:.2f}")     
