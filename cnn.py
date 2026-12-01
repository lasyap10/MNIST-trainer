import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Model architecture for train.py and app.py
"""

#Net is a type of nn.Module --> inheriting from it gives access to things like tracking weights, train, etc.
class Net(nn.Module):
    #Defining model architecture
    def __init__(self):
        super().__init__()
        #order does not matter here because it is just a blueprint
        self.conv1 = nn.Conv2d(1, 32, 3, 1)  
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.50)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    #Creating function for forward pass
    def forward(self, x):
        #feature extractor
        x = self.conv1(x) #outputs in 64 images (batch), 32 kernels(different patterns the model is looking for), 26 by 26
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        #classifier
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim = 1)
        return output

class SiameseNeuralNetwork(nn.Module):
    def __init__(self):
        super(SiameseNeuralNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.50)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward_once(self, x):
        x = self.conv1(x)
        x = F.relu(x) #learning more complex patterns, max(0, x) --> if x is negative, it will be 0, if positive, it will be x
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2) #does not change the number of channels, but reduces the size of the image by half (26x26 to 13x13)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x) #it
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.softmax(x, dim=1)
        return output

    def forward(self, input1, input2):
        embedding1 = self.forward_once(input1)
        embedding2 = self.forward_once(input2)
        distance = torch.linalg.norm(embedding1 - embedding2, dim=1)  # Calculate the Euclidean distance between embeddings
        return embedding1, embedding2, distance


if __name__ == "__main__":
    """
    model = Net()
    #randn for passing in the shape
    x = torch.randn([64, 1, 28, 28])
    output = model(x)
    print(x.shape)
    print(x)
    print(output)
    print(output.shape)
    """
    siamese_model = SiameseNeuralNetwork()
    x1 = torch.randn([64, 1, 28, 28])
    x2 = torch.randn([64, 1, 28, 28])
    siamese_output1, siamese_output2, distance = siamese_model(x1, x2)
    print(siamese_output1.shape)
    print(siamese_output2.shape)
    print(distance.shape)
    print(distance[:5]) # Print the first 5 distances