import torch
from torchvision import datasets, transforms

"""
psuedocode:
1. start off getting mnist
2. then transform the mnist dataset into tensors
3. then normalize the tensors
"""

# storing transformations that should be done on grayscale image
# first converts image pixels to tensor also adding a channel, then normalizes 
# it for more stabilized training
def transformation():
    transform = transforms.Compose([transforms.ToTensor(), 
                transforms.Normalize((0.1307,),(0.3081,))]) #average brightness and how spread out the values are from that average 
    return transform

# applying the transforms to the testing and training image datasets
def data():
    transforming = transformation()
    training_data = datasets.MNIST("data", train = True, download = True, transform = transforming)
    testing_data = datasets.MNIST("data", train = False, download = True, transform = transforming)
    return training_data, testing_data

class SiameseMNIST(datasets.MNIST):
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super().__init__(root, train=train, transform=transform, target_transform=target_transform, download=download)
        self.indices_by_digit = {}
        for label in range(10):
            self.indices_by_digit[label] = torch.where(self.targets == label)[0]


    def __getitem__(self, index):
        img1, label1 = super().__getitem__(index) #retrieves the image and label from the dataset using the index

        if index % 2 == 0:
            # Choose another image with the same digit
            same_digit_indices = self.indices_by_digit[label1]
            index2 = index
            while index2 == index:
                position = torch.randint(0, len(same_digit_indices), (1,)).item()
                index2 = same_digit_indices[position].item()
        else:
            # Choose a random digit that is different from label1
            label2 = label1
            while label2 == label1:
                label2 = torch.randint(0, 10, (1,)).item()

            different_digit_indices = self.indices_by_digit[label2]
            position = torch.randint(0, len(different_digit_indices), (1,)).item()
            index2 = different_digit_indices[position].item()

        img2, label2 = super().__getitem__(index2)

        diff = torch.tensor(label1 != label2, dtype=torch.float32)  # 1.0 if different, 0.0 if same
        return img1, img2, diff


if __name__ == "__main__":
    train, test = data()
    image, label = train[0]
    model = SiameseMNIST("data", train=True, download=True, transform=transformation())

    # Test that the digit-to-index dictionary was initialized correctly
    print("Digit image counts:")
    for digit in range(10):
        indices = model.indices_by_digit[digit]
        print(f"{digit}: {len(indices)} images")

    img1, img2, diff = model[1]
    print(f"image: {image.shape} \nlabel: {label}")
    print(f"min: {image.min().item()}")
    print(f"max: {image.max().item()}")
    print(f"train length: {len(train)}, test length: {len(test)}")
    print(f"img1 shape: {img1.shape}, img2 shape: {img2.shape}")
    print(f"diff: {diff}")