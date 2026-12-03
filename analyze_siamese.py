import torch
import matplotlib.pyplot as plt
from cnn import SiameseNeuralNetwork
from dataloader import building_dataloaders_siamese


def collect_distances(model, loader, device):
    # run every test pair through the model and keep the distance + diff
    model.eval()
    all_distances = []
    all_diffs = []
    with torch.no_grad():
        for img1, img2, diff in loader:
            img1, img2 = img1.to(device), img2.to(device)
            distance = model(img1, img2)
            all_distances.append(distance.cpu())
            all_diffs.append(diff)
    # join the per-batch lists into one long tensor each
    return torch.cat(all_distances), torch.cat(all_diffs)


def main():
    device = torch.device("cpu")

    # load the trained model instead of retraining
    model = SiameseNeuralNetwork().to(device)
    model.load_state_dict(torch.load("mnist_siamese.pt", map_location=device))

    _, test_loader = building_dataloaders_siamese()
    distances, diffs = collect_distances(model, test_loader, device)

    # split distances by pair type
    same = distances[diffs == 0].numpy()
    different = distances[diffs == 1].numpy()

    # accuracy at each threshold from 0 to 1.4
    thresholds = torch.linspace(0, 1.4, 141)
    accuracies = []
    for t in thresholds:
        prediction = (distances > t).float()
        accuracies.append((prediction == diffs).float().mean().item() * 100)
    best_index = torch.tensor(accuracies).argmax().item()
    best_threshold = thresholds[best_index].item()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # graph 1: distance histograms
    ax1.hist(same, bins=50, alpha=0.6, label="same digit (diff = 0)")
    ax1.hist(different, bins=50, alpha=0.6, label="different digit (diff = 1)")
    ax1.axvline(0.5, color="black", linestyle="--", label="threshold = 0.5")
    ax1.set_xlabel("distance between embeddings")
    ax1.set_ylabel("number of pairs")
    ax1.set_title("Test pair distances")
    ax1.legend()

    # graph 2: accuracy vs threshold
    ax2.plot(thresholds.numpy(), accuracies)
    ax2.axvline(best_threshold, color="red", linestyle="--",
                label=f"best = {best_threshold:.2f} ({accuracies[best_index]:.2f}%)")
    ax2.set_xlabel("threshold")
    ax2.set_ylabel("accuracy (%)")
    ax2.set_title("Accuracy vs threshold")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("siamese_distances.png")
    plt.show()


if __name__ == "__main__":
    main()