from tokenizer import BPE

BPE.generate_encoded_file(
    "train_data/TinyStories-train.txt",
    retrain_tokenizer=False,  # use your saved bpe.json
    vocab_size=5000,
    special_tokens=["<|endoftext|>"],
)
