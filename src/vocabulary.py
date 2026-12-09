
from collections import Counter


class Vocabulary:

    def __init__(self, min_freq=1):

        self.min_freq = min_freq

        self.word2idx = {}
        self.idx2word = {}

        self._initialize_special_tokens()

    def _initialize_special_tokens(self):

        special_tokens = [
            "<pad>",
            "<start>",
            "<end>",
            "<unk>"
        ]

        self.word2idx = {
            token: idx
            for idx, token in enumerate(special_tokens)
        }

        self.idx2word = {
            idx: token
            for idx, token in enumerate(special_tokens)
        }

    def __len__(self):
        return len(self.word2idx)

    def build_vocabulary(self, captions):

        # Reset vocabulary before rebuilding
        self._initialize_special_tokens()

        counter = Counter()

        for caption in captions:
            tokens = caption.split()
            counter.update(tokens)

        # Sort by frequency, then alphabetically
        sorted_words = sorted(
            counter.items(),
            key=lambda item: (-item[1], item[0])
        )

        for word, frequency in sorted_words:

            if frequency >= self.min_freq:

                index = len(self.word2idx)

                self.word2idx[word] = index
                self.idx2word[index] = word

    def numericalize(self, tokens):

        numericalized = []

        for token in tokens:

            index = self.word2idx.get(
                token,
                self.word2idx["<unk>"]
            )

            numericalized.append(index)

        return numericalized

    def encode(self, caption):

        tokens = caption.split()

        tokens = ["<start>"] + tokens + ["<end>"]

        return self.numericalize(tokens)

    def pad_sequence(self, sequence, max_length):

        if max_length < 2:
            raise ValueError("max_length must be at least 2")

        if len(sequence) > max_length:

            sequence = (
                sequence[:max_length - 1]
                + [self.word2idx["<end>"]]
            )

        elif len(sequence) < max_length:

            padding_length = max_length - len(sequence)

            sequence = sequence + [
                self.word2idx["<pad>"]
            ] * padding_length

        return sequence

    def decode(self, sequence):

        words = []

        for idx in sequence:

            word = self.idx2word.get(idx, "<unk>")

            if word == "<end>":
                break

            if word not in ["<start>", "<pad>"]:
                words.append(word)

        return " ".join(words)


if __name__ == "__main__":

    captions = [
        "a dog is running",
        "a cat is running",
        "the dog is sleeping",
        "a helicopter is flying"
    ]

    vocab = Vocabulary(min_freq=2)

    vocab.build_vocabulary(captions)

    caption = "a dog is running"

    encoded = vocab.encode(caption)

    padded = vocab.pad_sequence(
        encoded,
        max_length=8
    )

    decoded = vocab.decode(padded)

    print("Vocabulary:", vocab.word2idx)
    print("Vocabulary size:", len(vocab))
    print("Encoded:", encoded)
    print("Padded:", padded)
    print("Decoded:", decoded)
