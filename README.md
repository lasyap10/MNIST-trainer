# MNIST Handwritten Digit Classifier

A convolutional neural network (CNN) built in PyTorch that classifies handwritten digits (0–9) from the MNIST dataset.

## Results
- Trained on 60,000 images, evaluated on a held-out 10,000-image test set
- Reached ~99% test accuracy

## Project Structure
- `dataset.py`: loads MNIST and normalizes the images
- `dataloader.py`: batches the data for training and testing
- `cnn.py`: defines the CNN architecture
- `train.py`: training loop and evaluation
- `app.py`: runs the trained model to make predictions

## Tools
Python, PyTorch, torchvision 
