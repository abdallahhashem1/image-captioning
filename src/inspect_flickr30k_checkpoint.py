import torch
from configuration.config_loader import load_config, get_project_path

config = load_config("config_flickr30k.yaml")

checkpoint_path = get_project_path(
    config["checkpoint"]["path"]
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint Keys:")
for key in checkpoint.keys():
    print(f"- {key}")

print("\nVocabulary Information:")

word_to_idx = checkpoint["word_to_idx"]
idx_to_word = checkpoint["idx_to_word"]

print("Vocabulary size:", len(word_to_idx))
print("Index to word size:", len(idx_to_word))
print("Maximum caption length:", checkpoint["max_caption_length"])

print("\nSpecial Tokens:")
for token in ["<pad>", "<start>", "<end>", "<unk>"]:
    print(token, ":", word_to_idx.get(token))