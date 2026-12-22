
import re
from collections import Counter


class CaptionProcessor:

    def __init__(self):

        # Special tokens
        self.word_to_idx = {
            "<pad>": 0,
            "<start>": 1,
            "<end>": 2,
            "<unk>": 3
        }

        self.idx_to_word = {
            0: "<pad>",
            1: "<start>",
            2: "<end>",
            3: "<unk>"
        }

        self.word_counts = Counter()
        self.max_caption_length = 0

    def tokenize(self, caption):

        caption = caption.lower()
        caption = re.sub(r"[^a-z0-9\s]", "", caption)

        tokens = caption.split()

        return tokens

    def build_vocabulary(self, captions):

        self.word_counts = Counter()
        self.max_caption_length = 0

        for caption in captions:

            tokens = self.tokenize(caption)

            self.word_counts.update(tokens)

            # Include start and end tokens
            sequence_length = len(tokens) + 2

            self.max_caption_length = max(
                self.max_caption_length,
                sequence_length
            )

        # Add every unique word
        for word in self.word_counts:

            if word not in self.word_to_idx:

                idx = len(self.word_to_idx)

                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word

        print("Vocabulary built successfully!")
        print("Vocabulary size:", len(self.word_to_idx))
        print("Unique words:", len(self.word_counts))
        print("Maximum caption length:", self.max_caption_length)

    def encode_caption(self, caption):

        if self.max_caption_length == 0:
            raise ValueError(
                "Build vocabulary before encoding captions."
            )

        tokens = self.tokenize(caption)

        encoded = [self.word_to_idx["<start>"]]

        for token in tokens:

            encoded.append(
                self.word_to_idx.get(
                    token,
                    self.word_to_idx["<unk>"]
                )
            )

        encoded.append(self.word_to_idx["<end>"])

        # Truncate if caption exceeds maximum length
        encoded = encoded[:self.max_caption_length]

        # Ensure the last token is <end>
        encoded[-1] = self.word_to_idx["<end>"]

        # Apply padding
        padding_length = self.max_caption_length - len(encoded)

        encoded.extend(
            [self.word_to_idx["<pad>"]] * padding_length
        )


        return encoded

    def decode_caption(self, encoded_caption):

        words = []

        for idx in encoded_caption:

            word = self.idx_to_word.get(idx, "<unk>")

            if word == "<start>" or word == "<pad>":
                continue

            if word == "<end>":
                break

            words.append(word)

        return " ".join(words)

    def get_vocabulary_size(self):

        return len(self.word_to_idx)

    def get_max_caption_length(self):

        return self.max_caption_length



