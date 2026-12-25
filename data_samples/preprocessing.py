import io
import torch
from torch.utils.data import Dataset, DataLoader
import pyarrow.parquet as pq
import numpy as np
from PIL import Image
import torchvision.transforms as T

class Sentinel2ParquetDataset(Dataset):
    """
    Dataset loader for Major-TOM Sentinel-2 Parquet files.
    Extracts 16-bit TIFF bands (B04=Red, B03=Green, B02=Blue),
    normalizes reflectance to 0-255 RGB, and outputs standard 224x224 tensors.
    """
    def __init__(self, parquet_path, transform=None, use_thumbnail=False):
        self.parquet_path = parquet_path
        self.use_thumbnail = use_thumbnail
        
        # Read the parquet table into memory / columnar format
        print(f"Loading parquet metadata from: {parquet_path}")
        self.table = pq.read_table(parquet_path)
        self.num_rows = self.table.num_rows
        print(f"Total rows/tiles available: {self.num_rows}")
        
        # Default PyTorch vision transform for RSV / ResNet / ViT backbones
        if transform is not None:
            self.transform = transform
        else:
            self.transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return self.num_rows

    def _read_band_tiff(self, raw_bytes):
        """Reads 16-bit Sentinel-2 TIFF raw bytes and returns a float32 numpy array."""
        with Image.open(io.BytesIO(raw_bytes)) as img:
            arr = np.array(img, dtype=np.float32)
        return arr

    def _create_rgb_composite(self, b04_bytes, b03_bytes, b02_bytes):
        """
        Combines B04 (Red), B03 (Green), B02 (Blue) 16-bit bands into an RGB PIL Image.
        Sentinel-2 L2A surface reflectance is typically in range 0 - 10000.
        We scale and clip it to 0-255 uint8 for vision backbone processing.
        """
        r = self._read_band_tiff(b04_bytes)
        g = self._read_band_tiff(b03_bytes)
        b = self._read_band_tiff(b02_bytes)
        
        # Stack channels to form H x W x 3
        rgb = np.stack([r, g, b], axis=-1)
        
        # Sentinel-2 reflectance scaling (0 - 4000 is typical ground reflectance range)
        rgb_scaled = np.clip(rgb / 4000.0 * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb_scaled, mode="RGB")

    def __getitem__(self, idx):
        product_id = self.table.column('product_id')[idx].as_py()
        grid_cell = self.table.column('grid_cell')[idx].as_py()
        
        if self.use_thumbnail:
            # Fast option: load the pre-rendered JPEG thumbnail directly
            thumb_bytes = self.table.column('thumbnail')[idx].as_py()
            img = Image.open(io.BytesIO(thumb_bytes)).convert("RGB")
        else:
            # Accurate option: build true RGB composite from original 16-bit Sentinel-2 bands
            b04_bytes = self.table.column('B04')[idx].as_py()
            b03_bytes = self.table.column('B03')[idx].as_py()
            b02_bytes = self.table.column('B02')[idx].as_py()
            img = self._create_rgb_composite(b04_bytes, b03_bytes, b02_bytes)
        
        tensor = self.transform(img)
        
        metadata = {
            "product_id": product_id,
            "grid_cell": grid_cell,
            "index": idx
        }
        return tensor, metadata


if __name__ == "__main__":
    PARQUET_FILE = r"D:\SatSearch - IIITH internship\data_samples\part_00001.parquet"
    
    print("Initializing Sentinel-2 Dataset...")
    dataset = Sentinel2ParquetDataset(PARQUET_FILE, use_thumbnail=False)
    
    # Test batch loading with DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    
    print("\nFetching first batch...")
    for batch_idx, (tensors, metadata) in enumerate(loader):
        print(f"Batch {batch_idx + 1}:")
        print(f" - Tensor Shape : {tensors.shape} (Expected: [batch_size, 3, 224, 224])")
        print(f" - Tensor Type  : {tensors.dtype}")
        print(f" - Min Value    : {tensors.min():.4f}, Max Value: {tensors.max():.4f}")
        print(f" - Sample Product ID: {metadata['product_id'][0]}")
        print(f" - Sample Grid Cell : {metadata['grid_cell'][0]}")
        break
    
    print("\nPreprocessing pipeline verified successfully!")
