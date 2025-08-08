import numpy as np

# --- Configuration ---
# You can adjust these values if needed
TRAIN_FILE = "compile_test_train.npy"
VALID_FILE = "compile_test_valid.npy"
TRAIN_TOKENS = 2048  # A few batches worth
VALID_TOKENS = 512
VOCAB_SIZE = 512   # A reasonable size for a test

# --- Generate and Save Data ---
print(f"Generating test data with vocab size {VOCAB_SIZE}...")

# Create random integer arrays to simulate tokenized text
# Using uint16 is recommended by the assignment for memory efficiency [cite: 329, 330]
train_ids = np.random.randint(0, VOCAB_SIZE, size=TRAIN_TOKENS, dtype=np.uint16)
valid_ids = np.random.randint(0, VOCAB_SIZE, size=VALID_TOKENS, dtype=np.uint16)

# Save the arrays to .npy files
np.save(TRAIN_FILE, train_ids)
np.save(VALID_FILE, valid_ids)

print(f"Successfully created '{TRAIN_FILE}' and '{VALID_FILE}'.")