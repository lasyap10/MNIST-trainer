from dataset import data
from dataset import SiameseMNIST, transformation
from torch.utils.data import DataLoader

"""
1. Build dataloader function
2. In the function, bring in the datasets from dataset.py and unpack them into variables
3. Create two loader variables in a new function and return them
4. set batch size and shuffle for training and testing loaders
"""

def building_dataloaders():
    training, testing = data()
    training_loader = DataLoader(training, batch_size = 64, shuffle = True)
    testing_loader = DataLoader(testing, batch_size = 1000, shuffle = False)
    return training_loader, testing_loader

def building_dataloaders_siamese():
    transforming = transformation()
    training_siamese = SiameseMNIST("data", train=True, download=True, transform=transforming)
    testing_siamese = SiameseMNIST("data", train=False, download=True, transform=transforming)
    training_loader1 = DataLoader(training_siamese, batch_size=64, shuffle=True)
    testing_loader1 = DataLoader(testing_siamese, batch_size=1000, shuffle=False)
    return training_loader1, testing_loader1

if __name__ == "__main__":
    training_loader, testing_loader = building_dataloaders()
    training_loader1, testing_loader1 = building_dataloaders_siamese()
    #pulling out one batch for checking shape (one input)
    i = iter(training_loader)
    image, label = next(i)
    iterator = iter(testing_loader)
    image2, label2 = next(iterator)

    #printing shape and labels in batch #1
    print(f"Train image dimensions: {image.shape}")
    print(f"Train labels: {label.shape}")
    print(f"Test image dimensions: {image2.shape}")
    print(f"Test labels: {label2.shape}")

    #Siamese dataloader
    img1, img2, diff = next(iter(training_loader1))
    img3, img4, diff2 = next(iter(testing_loader1))

    #printing for batch 1 (training)
    print(f"Train image dimensions (Siamese): {img1.shape}, {img2.shape}")
    print(f"Number of labels in train set (Siamese): {diff.shape}")
    print(f"Train image dimensions (Siamese): {img1.shape}, {img2.shape}")
    print(f"Number of labels in train set (Siamese): {diff.shape}")

    #printing for batch 1 (testing)
    print(f"Train image dimensions (Siamese): {img1.shape}, {img2.shape}")
    print(f"Test image dimensions (Siamese): {img3.shape}, {img4.shape}")
    print(f"Number of labels in test set (Siamese): {diff2.shape}")
    print(f"Mean of the diff values: {diff.mean()}") #should be around 50% according to the lookup logic in dataset.py
    







