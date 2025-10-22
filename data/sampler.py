import torch
from torch.utils.data import WeightedRandomSampler
import numpy as np
from typing import List

def get_balanced_sampler(dataset) -> WeightedRandomSampler:
    """
    Create a weighted sampler to handle class imbalance
    
    Args:
        dataset: Dataset object with targets attribute
        
    Returns:
        WeightedRandomSampler that samples from all classes with equal probability
    """
    targets = np.array(dataset.targets)
    
    # Calculate class counts
    class_counts = np.bincount(targets)
    
    # Calculate weights for each sample
    weights = 1. / class_counts[targets]
    weights = torch.FloatTensor(weights)
    
    # Create sampler
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(targets),
        replacement=True
    )
    
    return sampler 