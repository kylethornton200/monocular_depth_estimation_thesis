"""
Dataset creation and data loading for NYU depth estimation
"""
import pandas as pd
import cv2
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import ToTensor, Compose
from sklearn.model_selection import train_test_split
from skimage.transform import resize


class NYU_Dataset(Dataset):
    """NYU Depth Dataset for loading RGB images and depth maps"""
    
    def __init__(self, data, img_size, transforms=Compose([ToTensor()])):
        self.data = data
        self.img_size = img_size
        self.transforms = transforms
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        im_path = self.data.iloc[idx, 0]
        im_path_label = self.data.iloc[idx, 1]
        
        img = cv2.imread(str(im_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_label = cv2.imread(str(im_path_label))
        img_label = cv2.cvtColor(img_label, cv2.COLOR_BGR2GRAY)
        
        img = resize(img, self.img_size)
        img_label = resize(img_label, self.img_size)
        
        if self.transforms is not None:
            img = self.transforms(img)
            img_label = self.transforms(img_label)
            
        return img.float(), img_label.float()


def load_data(train_csv, base_path, img_size, batch_size, test_size=0.2, val_split=0.5):
    """
    Load and prepare data for training, validation, and testing
    
    Args:
        train_csv: Path to training CSV file
        base_path: Base path for data
        img_size: Image size tuple (height, width)
        batch_size: Batch size for dataloaders
        test_size: Proportion of data for validation+test
        val_split: Proportion of validation+test to use for testing
    
    Returns:
        train_dl, val_dl, test_dl: DataLoaders for train, validation, and test sets
    """
    # Read CSV
    df = pd.read_csv(train_csv, header=None)
    df[0] = df[0].map(lambda x: base_path / x)
    df[1] = df[1].map(lambda x: base_path / x)
    
    # Split data
    train_df, val_df = train_test_split(df, test_size=test_size, shuffle=True)
    val_df, test_df = train_test_split(val_df, test_size=val_split, shuffle=True)
    
    train_df.reset_index(drop=True, inplace=True)
    val_df.reset_index(drop=True, inplace=True)
    test_df.reset_index(drop=True, inplace=True)
    
    print(f"Dataset splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create datasets
    train_ds = NYU_Dataset(train_df, img_size)
    val_ds = NYU_Dataset(val_df, img_size)
    test_ds = NYU_Dataset(test_df, img_size)
    
    # Create dataloaders
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    test_dl = DataLoader(test_ds, batch_size=batch_size)
    
    return train_dl, val_dl, test_dl, df