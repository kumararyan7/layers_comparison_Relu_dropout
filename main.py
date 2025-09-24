from dataset import get_loaders
from Training_func import train_model
from ReLU_network import ReLUNet, DropoutNet

#load data
trainloader, testlaoder = get_loaders()

print("Training ReLU Network:")
train_model(ReLUNet(),testlaoder,trainloader)

print ("\nTraining ReLU + Dropout Network:")
train_model(DropoutNet(),testlaoder,trainloader)