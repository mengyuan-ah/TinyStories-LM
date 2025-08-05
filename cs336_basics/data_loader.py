import numpy as np
import torch
import random

def data_loading(input_array: np.ndarray, batch_size: int, context_length: int, device: torch.device, ):
    """
    A function takes a numpy array (integer array with token IDs), a batch_size, a context_length and a PyTorch device string (e.g., 'cpu' or 'cuda:0'), 
    and returns a pair of tensors: the sampled input sequences and the corresponding next-token targets.
    """

    input_length = len(input_array)
    # Range: 0 to (input_length-context_length-1), which is the range of valid starting positions, so that we can ensure each sampled seq has enough tokens.
    # batch_size: number of samples to select
    # replace=False: don't allow duplicate selections.
    sample_indices = np.random.choice(input_length-context_length, batch_size, replace=False)

    in_token_indices = np.array([np.arange(i,i+context_length) for i in sample_indices])
    out_token_indices = np.array([np.arange(i+1,i+1+context_length) for i in sample_indices])

    # returns input seq and corresponding next token target.
    return torch.tensor(input_array[in_token_indices], device=device), torch.tensor(input_array[out_token_indices], device=device)
