import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.io import read_image
from torchvision.utils import save_image
from PIL import Image


class ImageDataset(Dataset):
    
    def __init__(self, folder_path, transform=None):
        self.image_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
        return img, 0

class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 28 * 28, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 28 * 28),
            nn.ReLU(),
            nn.Unflatten(1, (256, 28, 28)),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent
    

def train_autoencoder(model, dataloader, epochs=50, lr=1e-4, device='cuda', save_dir='outputs'):
    os.makedirs(save_dir, exist_ok=True)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for images, _ in dataloader:
            images = images.to(device)
            optimizer.zero_grad()
            recon, _ = model(images)
            loss = criterion(recon, images)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss / len(dataloader):.4f}")

        # Save sample reconstructions
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                sample = next(iter(dataloader))[0][:8].to(device)
                recon_sample, _ = model(sample)
                save_image(recon_sample, os.path.join(save_dir, f"recon_epoch{epoch+1}.png"))
                save_image(sample, os.path.join(save_dir, f"orig_epoch{epoch+1}.png"))

    
    torch.save(model.state_dict(), os.path.join(save_dir, 'autoencoder.pth'))
    print(f"Model saved to {save_dir}/autoencoder.pth")


if __name__ == "__main__":
    data_path = '../../datasets/merged_dataset/image_train/' 
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = ImageDataset(data_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)

    autoencoder = AutoEncoder(latent_dim=256)
    train_autoencoder(autoencoder, dataloader, epochs=200, device=device)
