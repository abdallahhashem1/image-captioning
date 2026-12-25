
import json
import math
from collections import Counter

import torch
from tqdm import tqdm

from configuration.config_loader import load_config, get_project_path
from src.caption_processor import CaptionProcessor
from src.flickr30k_feature_dataset import Flickr30kFeatureDataset
from src.generate_flickr30k import load_caption_model, generate_caption


def _ngrams(tokens, n):
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(hypotheses, list_of_references, max_n=4):
    """Corpus BLEU-1..4 (Papineni et al., 2002) matching NLTK corpus_bleu."""
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    hyp_length = 0
    ref_length = 0

    for hyp, refs in zip(hypotheses, list_of_references):
        c_len = len(hyp)
        hyp_length += c_len
        ref_length += min(
            (len(r) for r in refs), key=lambda rl: (abs(rl - c_len), rl)
        )

        for n in range(1, max_n + 1):
            hyp_ng = _ngrams(hyp, n)
            if not hyp_ng:
                continue

            max_ref_ng = Counter()
            for ref in refs:
                for ng, cnt in _ngrams(ref, n).items():
                    if cnt > max_ref_ng[ng]:
                        max_ref_ng[ng] = cnt

            clipped_counts[n - 1] += sum(
                min(cnt, max_ref_ng[ng]) for ng, cnt in hyp_ng.items()
            )
            total_counts[n - 1] += sum(hyp_ng.values())

    if hyp_length == 0:
        bp = 0.0
    elif hyp_length > ref_length:
        bp = 1.0
    else:
        bp = math.exp(1.0 - (ref_length / hyp_length))

    precisions = [
        (clipped_counts[i] / total_counts[i]) if total_counts[i] > 0 else 0.0
        for i in range(max_n)
    ]

    scores = {}
    for n in range(1, max_n + 1):
        if any(p == 0.0 for p in precisions[:n]):
            scores[f"BLEU-{n}"] = 0.0
        else:
            scores[f"BLEU-{n}"] = bp * math.exp(
                sum(math.log(p) for p in precisions[:n]) / n
            )
    return scores


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config("config_flickr30k.yaml")

    model, word_to_idx, idx_to_word, max_length = load_caption_model(device)
    processor = CaptionProcessor()

    test_dataset = Flickr30kFeatureDataset(
        annotations_file=get_project_path(config["split"]["test_path"]),
        features_file=get_project_path(config["dataset"]["features_path"]),
        processor=processor,
    )

    hypotheses = []
    references = []

    for record in tqdm(test_dataset.records, desc="Evaluating BLEU (test)"):
        feature_idx = test_dataset.image_to_idx[record["filename"]]
        image_feature = test_dataset.features[feature_idx]

        generated = generate_caption(
            model=model,
            image_feature=image_feature,
            word_to_idx=word_to_idx,
            idx_to_word=idx_to_word,
            max_length=max_length,
            device=device,
        )

        hypotheses.append(processor.tokenize(generated))
        references.append([processor.tokenize(c) for c in record["captions"]])

    bleu = compute_corpus_bleu(hypotheses, references, max_n=4)

    results = {
        "images_evaluated": len(hypotheses),
        "BLEU-1": round(bleu["BLEU-1"] * 100.0, 2),
        "BLEU-2": round(bleu["BLEU-2"] * 100.0, 2),
        "BLEU-3": round(bleu["BLEU-3"] * 100.0, 2),
        "BLEU-4": round(bleu["BLEU-4"] * 100.0, 2),
    }

    print("\n" + "=" * 45)
    print("FLICKR30K TEST SET — BLEU SCORES")
    print("=" * 45)
    print(f"Images Evaluated : {results['images_evaluated']}")
    print(f"BLEU-1           : {results['BLEU-1']:6.2f}")
    print(f"BLEU-2           : {results['BLEU-2']:6.2f}")
    print(f"BLEU-3           : {results['BLEU-3']:6.2f}")
    print(f"BLEU-4           : {results['BLEU-4']:6.2f}")
    print("=" * 45)

    output_dir = get_project_path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "flickr30k_bleu_test.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
