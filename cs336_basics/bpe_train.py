import collections

import regex as re
import time
import os
from typing import BinaryIO
import multiprocessing
import json

def find_chunk_boundaries(
    file: BinaryIO, 
    desired_num_chunks: int, 
    split_special_token: bytes
    ) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))
def pretokenize_chunk(start, end, input_path, special_tokens):
    freq = {}
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

        # Run pre-tokenization on your chunk and store the counts for each pre-token
        text_splits = re.split("|".join([token.replace("|", "\\|") for token in special_tokens]), chunk)
        for text_i in text_splits:
            for s in re.finditer(PAT, text_i):
                s = s.group(0)
                s = tuple([bytes([i]) for i in s.encode("utf-8")])
                freq[s] = freq.get(s, 0) + 1
    return freq

def train_bpe_tokenizer(
    input_path: str, 
    vocab_size: int,
    special_tokens: list[str], 
    num_processes: int=8
    ):    

    ### initialize vocabulary
    vocab = {i: x.encode("utf-8") for i, x in enumerate(special_tokens)}
    vocab.update({i+len(special_tokens): bytes([i]) for i in range(256)})
    next_id = len(vocab)
    print("Initial vocabulary size", next_id)

    ### pre tokenization
    #### multiprocessing
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f, num_processes*100, "<|endoftext|>".encode("utf-8"))

    pool = multiprocessing.Pool(num_processes)
    # async_apply enable concurrent execution.
    tasks = [pool.apply_async(pretokenize_chunk, args=(start, end, input_path, special_tokens)) for start, end in zip(boundaries[:-1], boundaries[1:])]
    cnt_freq = collections.defaultdict(int)
    for p in tasks:
        freq_chunk = p.get()
        for s in freq_chunk:
            cnt_freq[s] += freq_chunk[s]
    print("Pre-tokenization finished.")

    ### count frequency of every successive pair of bytes
    # relationship between pair -> word -> [index in word]
    # and store byte_pair cnt
    cnt_bytes_pairs = collections.defaultdict(int)
    appear_bytes_pairs = {}
    for s, freq in cnt_freq.items():
        if len(s) == 1:
            continue # nothing to merge
        bytes_pair_to_index = collections.defaultdict(list)
        for i in range(len(s)-1):
            bytes_pair = (s[i], s[i+1])
            bytes_pair_to_index[bytes_pair] += [i]
        for bytes_pair in bytes_pair_to_index:
            cnt_bytes_pairs[bytes_pair] += freq*len(bytes_pair_to_index[bytes_pair])
            # it doesn't really necessary to have the bytes_pair_to_index[bytes_pair] dict. Just bytes_pair -> list of words is enough.
            appear_bytes_pairs[bytes_pair] = {**appear_bytes_pairs.get(bytes_pair, {}), **{s: bytes_pair_to_index[bytes_pair]}}

    ### merge
    merges = []

    while next_id < vocab_size:

        if len(cnt_bytes_pairs) == 0:
            break

        ### find the pair with largest frequency
        merged_pair = max(cnt_bytes_pairs, key=lambda k: (cnt_bytes_pairs[k], k))
        if cnt_bytes_pairs[merged_pair] <= 0:
            break
        merges.append(merged_pair)
        vocab[next_id] = merged_pair[0]+merged_pair[1]
        next_id += 1

        bytes_to_be_merged = appear_bytes_pairs[merged_pair].copy()
        for s in bytes_to_be_merged:
            ### update word-cnt_freq dict
            i = 0
            s_new = []
            while i < len(s) - 1:
                if (s[i], s[i+1]) == merged_pair: ## merge!
                    s_new.append(s[i]+s[i+1])
                    i += 2
                else:
                    s_new.append(s[i])
                    i += 1
            if i == len(s)-1:
                s_new.append(s[i])
            s_new = tuple(s_new)

            cnt_freq[s_new] += cnt_freq[s]
            
            ### update pair-appearance/cnt_freq dict
            # delete all pairs in `s`
            for i in range(len(s)-1):
                bytes_pair = (s[i], s[i+1])
                if s in appear_bytes_pairs[bytes_pair]:
                    # delete the {word: [idx, idx...]} for pair.
                    del appear_bytes_pairs[bytes_pair][s]
                cnt_bytes_pairs[bytes_pair] -= cnt_freq[s]

            # add all pairs in `s_new`
            bytes_pair_to_index = collections.defaultdict(list)
            for i in range(len(s_new)-1):
                bytes_pair = (s_new[i], s_new[i+1])
                bytes_pair_to_index[bytes_pair] += [i]
            for bytes_pair in bytes_pair_to_index:
                cnt_bytes_pairs[bytes_pair] += cnt_freq[s_new]*len(bytes_pair_to_index[bytes_pair])
                appear_bytes_pairs[bytes_pair] = {**appear_bytes_pairs.get(bytes_pair, {}), **{s_new: bytes_pair_to_index[bytes_pair]}}

            del cnt_freq[s]

        del cnt_bytes_pairs[merged_pair]

    print("Final vocabulary size", next_id)
    return vocab, merges

if __name__ == "__main__":
    vocab, merges = train_bpe_tokenizer("data/TinyStoriesV2-GPT4-valid.txt", 10000,  ["<|endoftext|>"])
