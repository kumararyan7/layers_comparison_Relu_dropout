import torch
import torch.nn as nn 
# import torch.nn.functional as F 
import torch.optim as optim

def train_model(model,trainloader, testloader,epochs=5,lr=0.01):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(),lr=lr,momentum =0.9)

    for epoch in range(epochs):
        running_loss =0.0
        for images, labels in trainloader:
            images,labels = images.to(device),labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()


            running_loss += loss.item()
        print(f"Epoch {epoch+1},Loss : {running_loss/len(trainloader):.4f}")

    #Evaluation
    correct,total = 0,0
    with torch.no_grad():
        for imagess,labels in testloader:
            images,labels = images.to(device),labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs,1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Test Accuracy:{100* correct/total:.2f}%")
