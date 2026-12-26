import argparse
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create source sentence pairs from PubMed 200k RCT (writes generated_conclusion_conclusion.tsv).")
    parser.add_argument("--input", required=True, help="Path to a PubMed 200k RCT split file, e.g. PubMed_200k_RCT/test.txt")
    args = parser.parse_args()
    if not os.path.isfile(args.input):
        parser.error(f"PubMed RCT file not found: {args.input}")

    # Imported here so that --help and path errors do not load the model libraries
    from generated_conclusion_conclusion_matcher import Llama_same_abstract_sentence_matching

    matcher = Llama_same_abstract_sentence_matching(args.input)
    matcher.match_sentences()
