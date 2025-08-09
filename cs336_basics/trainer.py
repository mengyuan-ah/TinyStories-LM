import torch.nn as nn
import torch
import numpy as np
import random
import os
import json
import shutil
import time

from cs336_basics.model import TransformerLM
from cs336_basics.optimizer import AdamW, learning_rate_cosine_schedule
from cs336_basics.loss import cross_entropy_loss
from cs336_basics.checkpoint import save_checkpoint
from cs336_basics.data_loader import data_loading
from cs336_basics.bpe_train import train_bpe_tokenizer
from cs336_basics.tokenizer import tokenizer as Tokenizer
from datasets import load_dataset

class trainer():
    """
    training pipeline
    """
    def __init__(self, model: nn.Module, train_data_path: str, valid_data_path: str, training_args: dict, 
                 result_path: str, device: torch.device, seed: int = 101):

        self.model = model.to(device)
        self.train_data_path = train_data_path
        self.valid_data_path = valid_data_path
        self.training_args = training_args
        self.result_path = result_path
        self.seed = seed
        self.device = device

        ## set random seed for PyTorch, np, and Python built-in.
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self._parse_training_args()
        self._create_local_result_dir()

    
    def _parse_training_args(self):
        """
        function to parse training args dict.
        A sample training_args dict: 
        {
            "n_steps": 100, 
            "batch_size": 2048,
            "gradient_accumulation_steps": 4, 
            "n_eval_batches": 4, 
            "eval_every_steps": 5, 
            "context_length": 500, 
            "optimizer": {
                "betas": [0.9, 0.999],
                "weight_decay": 0.1,
                "eps": 1e-8, 
            }, 
            "lr_scheduler": {
                "lr_max": 5e-4,
                "lr_min": 1e-5,
                "warmup_iters": 10,
                "cosine_cycle_iters": 50,
            }, 
            "grad_clip": {
                "max_l2_norm": 1.0,
            }
        }
        """
        # optimizer
        # self.optim_lr = self.training_args["optimizer"]["lr"]
        self.optim_betas = self.training_args["optimizer"]["betas"]
        self.optim_weight_decay = self.training_args["optimizer"]["weight_decay"]
        self.optim_eps = self.training_args["optimizer"]["eps"]
        
        # lr scheduler
        self.lr_scheduler_max = self.training_args["lr_scheduler"]["lr_max"]
        self.lr_scheduler_min = self.training_args["lr_scheduler"]["lr_min"]
        self.lr_scheduler_warmup_iters = self.training_args["lr_scheduler"]["warmup_iters"]
        self.lr_scheduler_cosine_cycle_iters = self.training_args["lr_scheduler"]["cosine_cycle_iters"]

        # gradient clipping
        self.grad_clip_max_l2_norm = self.training_args["grad_clip"]["max_l2_norm"]

        self.n_steps = self.training_args["n_steps"]
        self.batch_size = self.training_args["batch_size"]
        self.gradient_accumulation_steps = self.training_args["gradient_accumulation_steps"]
        self.n_eval_batches = self.training_args["n_eval_batches"]
        self.eval_every_steps = self.training_args["eval_every_steps"]
        self.context_length = self.training_args["context_length"]

    def _create_local_result_dir(self):

        # if os.is_dir(self.result_path):
        #     raise ValueError(f"{self.result_path} already trained.")
        os.makedirs(self.result_path, exist_ok=True)
        self.ckpt_dir = os.path.join(self.result_path, "model_checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.log_txt_path = os.path.join(self.result_path, "training_log.txt")

        print(self.ckpt_dir)
        print(self.log_txt_path)
    
    def _get_learning_rate(self, curr_iter):

        return learning_rate_cosine_schedule(curr_iter, 
                                             lr_max=self.lr_scheduler_max, 
                                             lr_min=self.lr_scheduler_min, 
                                             warmup_iters=self.lr_scheduler_warmup_iters, 
                                             cosine_cycle_iters=self.lr_scheduler_cosine_cycle_iters)
    
    def _get_train_batch(self):

        return data_loading(self.train_data, batch_size=self.batch_size, context_length=self.context_length, device=self.device)
    
    def _get_valid_batch(self):

        return data_loading(self.valid_data, batch_size=self.batch_size, context_length=self.context_length, device=self.device)
    
    def _log_metrics(self, log_dict):

        log_str = f"\nIteration {log_dict['iter']}, train loss {log_dict['train_loss']}"
        if "valid_loss" in log_dict:
            log_str += f", valid loss {log_dict['valid_loss']}"
        log_str += f", learning rate {log_dict['lr']}"
        log_str += f", time taken {log_dict['time_taken']}"
        print(log_str)
        with open(self.log_txt_path, "a") as file:
            file.write(log_str+"\n")

    def train(self):
        
        model = self.model
        self.train_data = np.load(self.train_data_path, mmap_mode='r')
        self.valid_data = np.load(self.valid_data_path, mmap_mode='r')

        # Initialize optimizer ONCE before the loop
        optimizer = AdamW(model.parameters(), 
                  lr=self.lr_scheduler_max, # Start with max LR
                  betas=self.optim_betas, 
                  weight_decay=self.optim_weight_decay, 
                  eps=self.optim_eps)

        for i in range(self.n_steps):
            
            start = time.time()
            model.train()
            # Update learning rate for the existing optimizer
            lr_i = self._get_learning_rate(i+1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_i

            optimizer.zero_grad()
            loss_step_i = 0.
            for _ in range(self.gradient_accumulation_steps):
                train_x, train_y = self._get_train_batch()
                train_x = train_x.to(torch.long)
                train_y = train_y.to(torch.long)
                # print(train_x)
                # print(train_y)
                pred_y = model(train_x)
                loss = cross_entropy_loss(preds=pred_y, targets=train_y)
                loss.backward()
                loss_step_i += loss.item()
            
            # Clip gradients before the optimizer step
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_max_l2_norm)
            
            optimizer.step()
            loss_step_i /= self.gradient_accumulation_steps # average loss per training batch

            if i % self.eval_every_steps == 0 or i == (self.n_steps-1):
                model.eval()
                with torch.no_grad():
                    eval_loss_step_i = 0.
                    factor = 10 if i==(self.n_steps-1) else 1
                    tot_eval_batches = self.n_eval_batches*factor
                    for _ in range(tot_eval_batches):
                        valid_x, valid_y = self._get_valid_batch()
                        valid_x = valid_x.to(torch.long)
                        valid_y = valid_y.to(torch.long)
                        valid_pred_y = model(valid_x)
                        vloss = cross_entropy_loss(preds=valid_pred_y, targets=valid_y)
                        eval_loss_step_i += vloss
                    eval_loss_step_i /= tot_eval_batches # average loss per validation batch
            
            end = time.time()
            log_dict = {
                "iter": i, 
                "lr": lr_i, 
                "train_loss": loss_step_i, 
                **({"valid_loss": eval_loss_step_i} if i % self.eval_every_steps == 0 or i == (self.n_steps-1) else {}), 
                "time_taken": round(end-start, 2)
            }
            self._log_metrics(log_dict)
            save_checkpoint(model=model, optimizer=optimizer, iteration=i, out=os.path.join(self.ckpt_dir, f"checkpoint_{i}.ckpt"))

        print("Training finished.")
        # commonly used for DL checkpoint file type
        model_path = os.path.join(self.result_path, f"model_weights.ckpt")
        torch.save(model.state_dict(), model_path)



def parse_config(config_path):

    with open(config_path) as f:
        config_dict = json.load(f)
    model_params = config_dict["model_architecture"]
    training_params = config_dict["model_training"]
    training_params["context_length"] = model_params["context_length"]

    return model_params, training_params

    
def check_params_count(torch_model):
    ### check parameter count
    total_params_cnt = 0
    trainable_params_cnt = 0
    for p in torch_model.parameters():
        total_params_cnt += p.numel()
        if p.requires_grad:
            trainable_params_cnt += p.numel()
    r = trainable_params_cnt/total_params_cnt*100
    print("Count of all parameters:", total_params_cnt)
    print("Count of trainable parameters:", trainable_params_cnt)
    print(f"Percentage of trainable parameters: {r:.2f}%")


def train_model(config_path, train_data_path, valid_data_path, result_path, overwrite, seed):
    
    model_args, training_args = parse_config(config_path)
    print("Training model with:")
    print(model_args)
    print(training_args)

    if os.path.isdir(result_path):
        if not overwrite:
            raise ValueError(f"{result_path} already trained.")
        else:
            shutil.rmtree(result_path)
    os.makedirs(result_path, exist_ok=True)
    with open(f"{result_path}/model_args.json", 'w') as fp:
        json.dump(model_args, fp)
    with open(f"{result_path}/training_args.json", 'w') as fp:
        json.dump(training_args, fp)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device", device)
    model_lm = TransformerLM(
        vocab_size = model_args["vocab_size"], 
        context_length = model_args["context_length"], 
        num_layers = model_args["num_layers"], 
        d_model = model_args["d_model"], 
        num_heads = model_args["num_heads"], 
        d_ff = model_args["d_ff"], 
        rope_theta = model_args["rope_theta"], 
    ).to(device)
    # model_lm.compile()

    check_params_count(model_lm)

    trainer_lm = trainer(
        model=model_lm, 
        train_data_path=train_data_path, 
        valid_data_path=valid_data_path, 
        training_args=training_args, 
        result_path=result_path, 
        device=device, 
        seed=seed
    )
    trainer_lm.train()

# --- 4. Define the processing function ---
def process_and_save_dataset(dataset, filename, tokenizer_instance):
    """
    Tokenizes and saves a dataset to a .npy file in a memory-efficient, streaming manner.
    """
    print(f"Processing and saving dataset to '{filename}'...")

    # The assignment recommends using uint16 for the token IDs, which is appropriate
    # [cite_start]for vocabularies up to 65,535 and saves disk space[cite: 329, 330].
    dtype = np.uint16

    total_tokens = 0

    # Open the target file in binary write mode ('wb').
    with open(filename, 'wb') as f:
        # The Hugging Face dataset object is an iterable. This loop processes
        # [cite_start]one document at a time, keeping memory usage low[cite: 992, 1005].
        for example in dataset:
            text = example['text']
            # Encode the text from a single document.
            token_ids = tokenizer_instance.encode(text)

            # Convert the list of token IDs to a NumPy array and append it directly
            # to the binary file. .tofile() is highly efficient for this.
            np.array(token_ids, dtype=dtype).tofile(f)

            total_tokens += len(token_ids)

    print(f"Save complete. Total tokens written: {total_tokens}")

def save_tokenizer_data(vocab, merges, vocab_path, merges_path):
    """Saves the vocabulary and merges to disk as JSON files."""
    
    # Prepare vocab for JSON (convert bytes to list of ints)
    serializable_vocab = {int(k): list(v) for k, v in vocab.items()}
    with open(vocab_path, 'w') as f:
        json.dump(serializable_vocab, f, indent=2)
    print(f"Vocabulary saved to {vocab_path}")

    # Prepare merges for JSON
    serializable_merges = [[list(p1), list(p2)] for p1, p2 in merges]
    with open(merges_path, 'w') as f:
        json.dump(serializable_merges, f, indent=2)
    print(f"Merges saved to {merges_path}")

def load_tokenizer_data(vocab_path, merges_path):
    """Loads the vocabulary and merges from JSON files."""

    # Load and convert vocab back to {int: bytes}
    with open(vocab_path, 'r') as f:
        serializable_vocab = json.load(f)
    vocab = {int(k): bytes(v) for k, v in serializable_vocab.items()}
    print(f"Vocabulary loaded from {vocab_path}")

    # Load and convert merges back to list[tuple[bytes, bytes]]
    with open(merges_path, 'r') as f:
        serializable_merges = json.load(f)
    merges = [tuple(map(bytes, pair)) for pair in serializable_merges]
    print(f"Merges loaded from {merges_path}")

    return vocab, merges

if __name__ == "__main__":

    # --- 1. load dataset from huggingface
    repo_id = "roneneldan/TinyStories"
    data_files = {
        "train": "TinyStoriesV2-GPT4-train.txt",
        "validation": "TinyStoriesV2-GPT4-valid.txt",
    }
    all_datasets = load_dataset(repo_id, data_files=data_files)
    # The training function needs the raw text file, which datasets caches.
    train_text_path = all_datasets['train'].cache_files[0]['filename']

    # --- 2. setting config
    VOCAB_SIZE = 10000
    SPECIAL_TOKENS = ["<|endoftext|>"]

    # --- 3. trian and get the vocab
    VOCAB_PATH = "tinystories_vocab.json"
    MERGES_PATH = "tinystories_merges.json"

    # --- 3.1. Train or Load the Tokenizer ---
    if not (os.path.exists(VOCAB_PATH) and os.path.exists(MERGES_PATH)):
        print("Tokenizer files not found. Starting BPE training...")
        # Path to the raw text file for training
        train_text_path = all_datasets['train'].cache_files[0]['filename']
        
        vocab, merges = train_bpe_tokenizer(
            input_path=train_text_path, 
            vocab_size=VOCAB_SIZE,
            special_tokens=SPECIAL_TOKENS,
            num_processes = 16,
        )
        save_tokenizer_data(vocab, merges, VOCAB_PATH, MERGES_PATH)
    else:
        print("Loading existing tokenizer files...")
        vocab, merges = load_tokenizer_data(VOCAB_PATH, MERGES_PATH)

    tokenizer = Tokenizer(vocab, merges, SPECIAL_TOKENS)

    # --- 5. Run the processing for both splits ---
    train_npy_file = "tinystories_train.npy"
    process_and_save_dataset(all_datasets['train'], train_npy_file, tokenizer)

    valid_npy_file = "tinystories_valid.npy"
    process_and_save_dataset(all_datasets['validation'], valid_npy_file, tokenizer)

    ## model training happens here 
    run_version = "test_run_20250807"
    local_result_path = f"/workspace/train/{run_version}"
    train_model(
        config_path = "model_base_config.json", 
        train_data_path = train_npy_file, 
        valid_data_path = valid_npy_file, 
        result_path = local_result_path, 
        overwrite = True, 
        seed=101
    )

    # print("--- RUNNING COMPILE TEST ---")
    # run_version = "compile_test"
    # # local_result_path = f"/workspace/train/{run_version}" # Use a workspace path
    # local_result_path = f"./train/{run_version}"
    # train_model(
    #     config_path = "compile_test_config.json", # Use the new test config
    #     train_data_path = "compile_test_train.npy",  # Use the generated test file
    #     valid_data_path = "compile_test_valid.npy",  # Use the generated test file
    #     result_path = local_result_path,
    #     overwrite = True,
    #     seed=101
    # )

# model:
# vocab_size: int, context_length: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, rope_theta: float

# optimizer:
# lr, betas, weight_decay, eps

# lr scheduler:
# lr_max: float, lr_min: float, warmup_iters: int, cosine_cycle_iters: int

# gradient clipping:
# max_l2_norm

# n_steps
# gradient_accumulation_steps
# n_eval_batches
# eval_every_steps
# batch_size