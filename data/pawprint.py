import os
from typing import Tuple, Optional, Dict, List
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random
import numpy as np
from collections import defaultdict

class PawprintDataset(Dataset):
    """Pawprint dataset for animal identification"""
    
    def __init__(
        self,
        root_dir: str,
        data_dir: str = "PP", # choice PP and PP+
        split: str = "train",
        transform: Optional[transforms.Compose] = None
    ):
        """
        Args:
            root_dir: Root directory of the dataset
            data_dir: choice PP and PP+
            split: 'train' or 'test'
            transform: Optional transform to be applied on images
        """
        self.root_dir = os.path.join(root_dir, data_dir, split)
        self.transform = transform
        self.samples = []
        self.targets = []  # Will store integer labels
        self.environments = []
        self.class_to_idx = {}
        self.env_to_idx = {}
        
        # Load all samples and create class mapping
        for animal_type in ['cat', 'dog']:
            type_dir = os.path.join(self.root_dir, animal_type)
            if os.path.exists(type_dir):
                for animal_name in os.listdir(type_dir):
                    class_name = f"{animal_type}_{animal_name}"
                    if class_name not in self.class_to_idx:
                        self.class_to_idx[class_name] = len(self.class_to_idx)
                    
                    class_idx = self.class_to_idx[class_name]  # Get integer label
                    
                    animal_dir = os.path.join(type_dir, animal_name)
                    for img_name in os.listdir(animal_dir):
                        img_path = os.path.join(animal_dir, img_name)
                        
                        env_type = img_name.split('_')[-1].split('.')[0]
                        if env_type not in self.env_to_idx:
                            self.env_to_idx[env_type] = len(self.env_to_idx)
                        
                        self.samples.append(img_path)
                        self.targets.append(class_idx)  # Store integer label
                        self.environments.append(self.env_to_idx[env_type])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        """
        Returns:
            tuple: (image, target, environment)
            - image: transformed image tensor
            - target: class index
            - environment: environment type index
        """
        img_path = self.samples[idx]
        target = self.targets[idx]
        env = self.environments[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, target, env
    
    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)
    
    @property
    def num_environments(self) -> int:
        return len(self.env_to_idx)
    
    def get_environment_distribution(self) -> Dict[str, int]:
        """환경별 데이터 분포를 반환"""
        env_counts = {env: 0 for env in self.env_to_idx.keys()}
        for env_idx in self.environments:
            env_name = list(self.env_to_idx.keys())[list(self.env_to_idx.values()).index(env_idx)]
            env_counts[env_name] += 1
        return env_counts
    
    def get_class_environment_distribution(self) -> Dict[str, Dict[str, int]]:
        """클래스별 환경 분포를 반환"""
        distribution = {class_name: {env: 0 for env in self.env_to_idx.keys()} 
                      for class_name in self.class_to_idx.keys()}
        
        for target, env_idx in zip(self.targets, self.environments):
            class_name = list(self.class_to_idx.keys())[list(self.class_to_idx.values()).index(target)]
            env_name = list(self.env_to_idx.keys())[list(self.env_to_idx.values()).index(env_idx)]
            distribution[class_name][env_name] += 1
            
        return distribution 
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get the distribution of samples across classes"""
        class_counts = {}
        for target in self.targets:
            class_name = list(self.class_to_idx.keys())[list(self.class_to_idx.values()).index(target)]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts 

class PawprintTripletDataset(PawprintDataset):
    """Dataset for triplet loss training"""
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        num_triplets: Optional[int] = None,
        mining_strategy: str = "random",
        use_weighted_sampling: bool = False
    ):
        """
        Args:
            root_dir: Root directory of the dataset
            split: 'train' or 'test'
            transform: Optional transform to be applied on images
            num_triplets: Number of triplets to generate (default: len(dataset))
            mining_strategy: Triplet mining strategy ("random", "hard", "semi-hard")
            use_weighted_sampling: Whether to use weighted sampling
        """
        super().__init__(root_dir, split, transform)
        
        # Initialize attributes
        self.mining_strategy = mining_strategy
        self.use_weighted_sampling = use_weighted_sampling
        self.num_triplets = num_triplets or len(self)
        self.triplets = []  # Initialize empty list
        
        # Group samples by class
        self.class_indices = defaultdict(list)
        for idx, target in enumerate(self.targets):
            self.class_indices[target].append(idx)
        
        # Calculate class weights for weighted sampling
        if use_weighted_sampling:
            class_counts = np.bincount(self.targets)
            self.class_weights = 1.0 / class_counts
            self.class_weights = self.class_weights / self.class_weights.sum()
        
        # Generate triplets
        self.triplets = self._generate_triplets(
            self.num_triplets,
            self.mining_strategy
        )
        
        print(f"Generated {len(self.triplets)} triplets using {mining_strategy} strategy")
    
    def _generate_triplets(self, num_triplets: int, mining_strategy: str) -> List[Tuple[int, int, int]]:
        """Generate triplets based on mining strategy"""
        triplets = []
        
        if mining_strategy == "random":
            for _ in range(num_triplets):
                if self.use_weighted_sampling:
                    # Weighted random selection of anchor class
                    anchor_class = np.random.choice(
                        list(self.class_indices.keys()),
                        p=self.class_weights
                    )
                else:
                    anchor_class = random.choice(list(self.class_indices.keys()))
                
                pos_class = anchor_class
                neg_class = random.choice([c for c in self.class_indices.keys() if c != anchor_class])
                
                anchor_idx = random.choice(self.class_indices[anchor_class])
                pos_idx = random.choice([i for i in self.class_indices[pos_class] if i != anchor_idx])
                neg_idx = random.choice(self.class_indices[neg_class])
                
                triplets.append((anchor_idx, pos_idx, neg_idx))
        
        elif mining_strategy in ["hard", "semi-hard"]:
            # Pre-compute features for mining (if needed)
            if not hasattr(self, 'precomputed_features'):
                self.precomputed_features = self._precompute_features()
            
            for anchor_class in self.class_indices.keys():
                anchor_indices = self.class_indices[anchor_class]
                
                for anchor_idx in anchor_indices:
                    # Get positive pairs (same class)
                    pos_indices = [i for i in anchor_indices if i != anchor_idx]
                    if not pos_indices:
                        continue
                    
                    # Get negative pairs (different class)
                    neg_indices = []
                    for c in self.class_indices.keys():
                        if c != anchor_class:
                            neg_indices.extend(self.class_indices[c])
                    
                    # Compute distances
                    anchor_feat = self.precomputed_features[anchor_idx]
                    pos_dists = [np.linalg.norm(anchor_feat - self.precomputed_features[i]) 
                                for i in pos_indices]
                    neg_dists = [np.linalg.norm(anchor_feat - self.precomputed_features[i]) 
                                for i in neg_indices]
                    
                    # Select positive sample (closest to anchor)
                    pos_idx = pos_indices[np.argmin(pos_dists)]
                    pos_dist = min(pos_dists)
                    
                    # Select negative sample based on strategy
                    if mining_strategy == "hard":
                        # Hard negative: closest negative
                        neg_idx = neg_indices[np.argmin(neg_dists)]
                    else:  # semi-hard
                        # Semi-hard negative: closest negative that's farther than positive
                        valid_neg = [(d, i) for d, i in zip(neg_dists, neg_indices) 
                                   if d > pos_dist]
                        if valid_neg:
                            neg_idx = min(valid_neg, key=lambda x: x[0])[1]
                        else:
                            neg_idx = neg_indices[np.argmin(neg_dists)]
                    
                    triplets.append((anchor_idx, pos_idx, neg_idx))
        
        return triplets
    
    def _precompute_features(self) -> np.ndarray:
        """Precompute features for mining (using a simple CNN or loaded model)"""
        # This is a placeholder - in practice, you might want to:
        # 1. Load a pretrained model
        # 2. Extract features for all images
        # 3. Return features as numpy array
        # For now, we'll just return random features
        return np.random.randn(len(self), 128)
    
    def __len__(self) -> int:
        return len(self.triplets)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
        """
        Returns:
            tuple: (anchor, positive, negative, labels)
            - anchor: anchor image
            - positive: positive image (same class as anchor)
            - negative: negative image (different class)
            - labels: (anchor_label, pos_label, neg_label)
        """
        anchor_idx, pos_idx, neg_idx = self.triplets[idx]
        
        # Load images
        anchor_img = Image.open(self.samples[anchor_idx]).convert('RGB')
        pos_img = Image.open(self.samples[pos_idx]).convert('RGB')
        neg_img = Image.open(self.samples[neg_idx]).convert('RGB')
        
        # Apply transforms
        if self.transform:
            anchor_img = self.transform(anchor_img)
            pos_img = self.transform(pos_img)
            neg_img = self.transform(neg_img)
        
        # Get labels
        anchor_label = self.targets[anchor_idx]
        pos_label = self.targets[pos_idx]
        neg_label = self.targets[neg_idx]
        
        return anchor_img, pos_img, neg_img, (anchor_label, pos_label, neg_label)

if __name__ == "__main__":
    # Test dataset
    dataset = PawprintDataset(root_dir="./data/PawPrint", split="train")
    
    # Print dataset info
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Number of environments: {dataset.num_environments}")
    
    # Print class mapping
    print("\nClass mapping:")
    for class_name, idx in dataset.class_to_idx.items():
        print(f"{class_name}: {idx}")
    
    # Print environment mapping
    print("\nEnvironment mapping:")
    for env_name, idx in dataset.env_to_idx.items():
        print(f"{env_name}: {idx}")
    
    # Print class distribution
    print("\nClass distribution:")
    class_dist = dataset.get_class_distribution()
    for class_name, count in class_dist.items():
        print(f"{class_name}: {count}")
    
    # Print environment distribution
    print("\nEnvironment distribution:")
    env_dist = dataset.get_environment_distribution()
    for env_name, count in env_dist.items():
        print(f"{env_name}: {count}")
    
    # Print class-environment distribution
    print("\nClass-Environment distribution:")
    class_env_dist = dataset.get_class_environment_distribution()
    for class_name, env_dist in class_env_dist.items():
        print(f"\n{class_name}:")
        for env_name, count in env_dist.items():
            print(f"  {env_name}: {count}")
    
    # Check a few samples
    print("\nChecking first few samples:")
    for i in range(min(5, len(dataset))):
        image, target, env = dataset[i]
        img_path = dataset.samples[i]
        class_name = list(dataset.class_to_idx.keys())[list(dataset.class_to_idx.values()).index(target)]
        env_name = list(dataset.env_to_idx.keys())[list(dataset.env_to_idx.values()).index(env)]
        print(f"\nSample {i}:")
        print(f"Path: {img_path}")
        print(f"Class: {class_name} (id: {target})")
        print(f"Environment: {env_name} (id: {env})")
        print(f"Image shape: {image.size if isinstance(image, Image.Image) else image.shape}") 
    
    # Test triplet dataset
    print("\nTesting Triplet Dataset:")
    triplet_dataset = PawprintTripletDataset(
        root_dir="./data/PawPrint",
        split="train",
        mining_strategy="random",
        num_triplets=1000
    )
    
    print(f"Number of triplets: {len(triplet_dataset)}")
    
    # Test a few triplets
    print("\nChecking first few triplets:")
    for i in range(min(3, len(triplet_dataset))):
        anchor, positive, negative, (a_label, p_label, n_label) = triplet_dataset[i]
        print(f"\nTriplet {i}:")
        print(f"Anchor label: {a_label}")
        print(f"Positive label: {p_label}")
        print(f"Negative label: {n_label}")
        assert a_label == p_label, "Anchor and positive should have same label"
        assert a_label != n_label, "Anchor and negative should have different labels" 
        
        
    