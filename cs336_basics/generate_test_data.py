import numpy as np

# --- Configuration ---
TRAIN_FILE = "compile_test_train.npy"
VALID_FILE = "compile_test_valid.npy"
TRAIN_TOKENS = 2048
VALID_TOKENS = 512
VOCAB_SIZE = 512

# --- Generate and save data ---
print(f"Generating test data with vocab size {VOCAB_SIZE}...")

train_ids = np.random.randint(0, VOCAB_SIZE, size=TRAIN_TOKENS, dtype=np.uint16)
valid_ids = np.random.randint(0, VOCAB_SIZE, size=VALID_TOKENS, dtype=np.uint16)

np.save(TRAIN_FILE, train_ids)
np.save(VALID_FILE, valid_ids)

print(f"Successfully created '{TRAIN_FILE}' and '{VALID_FILE}'.")