import os
import re
from collections import Counter
from typing import Dict, List, Tuple


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: List[str],
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """
    Train a BPE tokenizer on the given input corpus.
    
    Args:
        input_path: Path to the training corpus file
        vocab_size: Total vocabulary size (including special tokens)
        special_tokens: List of special tokens to add to vocabulary
        
    Returns:
        Tuple of (vocabulary, merges) where:
        - vocabulary: dict mapping token_id to bytes
        - merges: list of (token1, token2) pairs representing merges
    """
    # Read the corpus
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Initialize vocabulary with byte-level tokens (0-255)
    vocab = {i: bytes([i]) for i in range(256)}
    
    # Add special tokens to vocabulary
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode('utf-8')
    
    # Pre-tokenize the text using regex (split on whitespace and punctuation)
    # This regex pattern matches the GPT-2 style pre-tokenization
    pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    words = re.findall(pattern, text, re.UNICODE)
    
    # Convert words to byte sequences
    word_byte_sequences = [word.encode('utf-8') for word in words]
    
    # Initialize merges list
    merges = []
    
    # Perform BPE training
    while len(vocab) < vocab_size:
        # Count byte pairs
        pair_counts = Counter()
        for word_bytes in word_byte_sequences:
            if len(word_bytes) < 2:
                continue
            for i in range(len(word_bytes) - 1):
                pair = (word_bytes[i], word_bytes[i + 1])
                pair_counts[pair] += 1
        
        if not pair_counts:
            break
            
        # Find the most frequent pair
        most_frequent_pair = max(pair_counts.items(), key=lambda x: (x[1], x[0]))[0]
        
        # Add the merge to our list
        merges.append(most_frequent_pair)
        
        # Create new token from the merge
        new_token = most_frequent_pair[0] + most_frequent_pair[1]
        vocab[len(vocab)] = new_token
        
        # Apply the merge to all words
        new_word_byte_sequences = []
        for word_bytes in word_byte_sequences:
            new_word = apply_merge(word_bytes, most_frequent_pair, new_token)
            new_word_byte_sequences.append(new_word)
        word_byte_sequences = new_word_byte_sequences
    
    return vocab, merges


def apply_merge(word_bytes: bytes, pair: Tuple[int, int], new_token: bytes) -> bytes:
    """
    Apply a merge to a word by replacing all occurrences of the pair with the new token.
    """
    result = bytearray()
    i = 0
    while i < len(word_bytes):
        if i < len(word_bytes) - 1 and word_bytes[i] == pair[0] and word_bytes[i + 1] == pair[1]:
            result.extend(new_token)
            i += 2
        else:
            result.append(word_bytes[i])
            i += 1
    return bytes(result)
