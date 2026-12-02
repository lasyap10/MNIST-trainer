import torch
import torch.nn as nn
from dataloader import building_dataloaders_siamese
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from cnn import SiameseNeuralNetwork
torch.manual_seed(1) #reduces randomness

def loss_function(distance, diff):
    # Define a margin for dissimilar pairs
    margin = 1.0
    
    # Calculate the contrastive loss
    loss = torch.mean((1 - diff) * torch.pow(distance, 2) + 
                      diff * torch.pow(torch.clamp(margin - distance, min=0.0), 2))
    return loss

def train(model, training_loader, optimizer, device, epoch):
    model.train()
    correct = 0
    train_loss = 0
    threshold = 0.5  # Define a threshold for classification
    for batch_idx, (img1, img2, diff) in enumerate(training_loader):
        img1, img2, diff = img1.to(device), img2.to(device), diff.to(device) #moving batch with labels to the GPU
        optimizer.zero_grad() #clears the gradients each time for a fresh, accurate start
        output = model(img1, img2) #send batch through forward pass
        loss = loss_function(output, diff) #returns one number for how wrong the model is
        loss.backward() #computes the gradients for every weight in batch
        optimizer.step() #uses gradients to nudge weights towards bottom
        train_loss += loss.item() #this is the loss total from training a batch
        prediction = (output > threshold).float()  #Classify as similar (0) if distance is below threshold, else dissimilar (1)
        track_correct_pred = prediction == diff
        correct += track_correct_pred.sum().item() #gives count of truth values
        if batch_idx % 100 == 0:
            print(f"epoch: {epoch} \nbatch number: {batch_idx} \nloss: {loss.item()}")

    average_loss = train_loss / len(training_loader)
    train_accuracy = (correct / len(training_loader.dataset)) * 100
    
    print(f"average loss: {average_loss} \ntraining accuracy: {train_accuracy} \ntrain loss: {train_loss}")
        

def test(model, device, test_loader):
    #starts off one forward pass per test batch (10 test batches of 1000 images each)
    model.eval() #dropout is turned off - evalutated on every image without random zeroing out
    test_loss = 0
    correct = 0
    threshold = 0.5  # Define a threshold for classification
    with torch.no_grad():
        for img1, img2, diff in test_loader:
            img1, img2, diff = img1.to(device), img2.to(device), diff.to(device)
            output = model(img1, img2) #Output is the distance between the two embeddings
            loss = loss_function(output, diff)
            test_loss += loss.item()
            prediction = (output > threshold).float()  #Classify as similar (0) if distance is below threshold, else dissimilar (1)
            track_correct_pred = prediction == diff
            correct += track_correct_pred.sum().item() #how many pairs the model got right
    average_loss = test_loss / len(test_loader) #getting the average loss across all batches
    test_accuracy = (correct / len(test_loader.dataset)) * 100 #calculates the test accuracy as a percentage

    print(f"average loss: {average_loss} \ntesting accuracy: {test_accuracy} \ntest loss: {test_loss}")


def main():
    #take contents of train and test and run it in the right order
    EPOCH = 5
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    else:
        device = torch.device("cpu")
    training_loader, test_loader = building_dataloaders_siamese()
    #creating model and moving it to the device
    model = SiameseNeuralNetwork().to(device)
    #creating optimizer
    optimizer = optim.Adadelta(model.parameters(), lr = 1)
    #creating scheduler
    scheduler = StepLR(optimizer, step_size=1, gamma=0.7)
    
    for epoch in range(1, EPOCH + 1):
        train(model, training_loader, optimizer, device, epoch)
        test(model, device, test_loader)
        scheduler.step() #fixes the learning rate, turns down the step size for the next epoch for the optimizer to use
        #stabilizes the model as lr decreases little by little, allowing for optimizer to move the loss to a lower and lower point, eventually stabilizing
    torch.save(model.state_dict(), "mnist_siamese.pt")
    print("model saved")

if __name__ == "__main__":
    loss = loss_function(torch.tensor([0.0, 0.5, 0.3, 1.2]), torch.tensor([0., 0., 1., 1.]))
    print(loss)
    main()















        

