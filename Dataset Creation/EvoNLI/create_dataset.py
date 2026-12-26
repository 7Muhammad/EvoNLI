from data_generator import generator
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', dest='start', type=int, required=False, default=-1)
    parser.add_argument('--end', dest='end', type=int, required=False, default=-1)
    parser.add_argument('--input', dest='input', type=str, default="all_sentence_pairs.tsv")
    parser.add_argument('--output', dest='output', type=str, default="output")
    parser.add_argument('--same', action='store_true')
    parser.add_argument('--word-replace-method', dest='word_replace_method', type=str, default='default', help="Method for word replacement (e.g., 'default', 'mlm', 'random')")
    parser.add_argument('--predict-method', dest='predict_method', type=str, default='default', help="Method for prediction (e.g., 'default', 'cross_encoder')")
    parser.add_argument('--check-similarity', dest='check_similarity', action=argparse.BooleanOptionalAction, default=True, help="Enable/disable similarity check")
    parser.add_argument('--check-claim', dest='check_claim', action=argparse.BooleanOptionalAction, default=True, help="Enable/disable claim check")
    parser.add_argument('--cross-encoder-path', dest='cross_encoder_path', type=str, default=None, help="Path to your cross-encoder model (required with --predict-method cross_encoder)")
    args = parser.parse_args()
    if args.predict_method == 'cross_encoder' and not args.cross_encoder_path:
        parser.error("--predict-method cross_encoder requires --cross-encoder-path")
    print(f"Config:")
    print(f"  Start: {args.start}")
    print(f"  End: {args.end}")
    print(f"  Input: {args.input}")
    print(f"  Output: {args.output}")
    print(f"  Same: {args.same}")
    print(f"  Word Replace Method: {args.word_replace_method}")
    print(f"  Predict Method: {args.predict_method}")
    print(f"  Check Similarity: {args.check_similarity}")
    print(f"  Check Claim: {args.check_claim}")
    g = generator(
        args.input, 
        args.output, 
        args.same,
        word_replace_method=args.word_replace_method,
        predict_method=args.predict_method,
        check_similarity=args.check_similarity,
        check_claim=args.check_claim,
        cross_encoder_model_path=args.cross_encoder_path
    )

    g.collect_sentences()
    g.generate_and_write(args.start, args.end)