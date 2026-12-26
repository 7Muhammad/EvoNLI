import logging
import os
import random

import nltk
import numpy as np
import torch
from nltk import word_tokenize
from nltk.corpus import stopwords, words
from sentence_transformers.cross_encoder import CrossEncoder
from transformers import AutoModelForMaskedLM, AutoTokenizer

# Determine the environment (default to 'production')
# env = os.getenv("APP_ENV", "production")
env = os.getenv("APP_ENV", "testing")

if env == "testing":
    # Configure logging for testing
    logging.basicConfig(
        level=logging.DEBUG,  # Log all levels during testing
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
else:
    # Suppress logging in production
    logging.basicConfig(level=logging.CRITICAL)  # Log only CRITICAL errors


# Target labels: 0 = non-contradiction, 1 = contradiction
LABEL_NAMES = {0: "non-contradiction", 1: "contradiction"}


class EntailmentAttack(object):
    """EvoNLI (Algorithm 1 in the paper)."""

    def __init__(self, victim_model, victim_tokenizer, pop_size=4,
                 max_iters=4, num_candidates=5, number_of_words_options=50, word_replace_method='default',
                 predict_method='default', check_similarity=True, check_claim=True,
                 cross_encoder_model_path=None):
        self.victim_model = victim_model
        self.victim_tokenizer = victim_tokenizer
        self.number_of_words_options = number_of_words_options
        self.max_iters = max_iters
        self.pop_size = pop_size
        self.num_candidates = num_candidates

        self.sim_threshold = 0.5
        self.claim_threshold = 0.9
        self.target_label_threshold = 0.4
        self.exclude = stopwords.words('english')
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Set up prediction method
        if predict_method == 'cross_encoder':
            # Path to pre-trained cross-encoder model for biomedical classification
            if not cross_encoder_model_path:
                raise ValueError("predict_method='cross_encoder' requires cross_encoder_model_path")
            self.classification_model = CrossEncoder(cross_encoder_model_path)
            self.prediction_method = self.victim_model_predict_cross_encoder
        else:
            self.prediction_method = self.victim_model_predict
            
        if word_replace_method == 'mlm':
            self.word_replacement_method = self.victim_model_replace_words_mlm
            # Use PubMedBERT instead of BERT base
            model_name = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
            self.mlm_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.mlm_model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.mlm_model.to(self.device)
        elif word_replace_method == 'random':
            self.word_replacement_method = self.victim_model_replace_words_random
        else:
            self.word_replacement_method = self.victim_model_replace_words

        # Add new configuration flags
        self.check_similarity = check_similarity
        self.check_claim = check_claim

    def generate_prompts(self, input_pairs, template, system):
        """
        Fill a prompt template for each input pair and apply the chat template.

        :param input_pairs: List of pairs as [sentence1, sentence2].
        :param template: User prompt with {sentence1} and/or {sentence2}.
        :param system: System prompt.
        :return: List of formatted prompts.
        """
        return [
            self.victim_tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": template.format(sentence1=pair[0], sentence2=pair[1])}],
                tokenize=False,
                add_generation_prompt=True
            )
            for pair in input_pairs
        ]

    def process_predictions(self, generated_tokens, transition_scores):
        """
        Read one yes/no answer per input from the generated tokens.

        The first token that is exactly "yes" or "no" (ignoring case, spaces and punctuation) counts.

        :return: One [no_prob, yes_prob] per input; [0.0, 0.0] if the model gave no yes/no answer.
        """
        preds = []
        for tokens, scores in zip(generated_tokens, transition_scores):
            pred = [0.0, 0.0]
            for tok, score in zip(tokens, scores):
                answer = self.victim_tokenizer.decode(tok).strip(" \t\r\n.,:;!?'\"*").lower()
                if answer in ("yes", "no"):
                    pred[int(answer == "yes")] = float(np.exp(score.float().numpy(force=True)))
                    break
            preds.append(pred)
        return preds

    def ask_yes_no(self, prompts, max_tokens):
        """Ask the model yes/no questions. Returns one [no_prob, yes_prob] per prompt."""
        inputs = self.victim_tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        outputs = self.victim_model.generate(**inputs, return_dict_in_generate=True, output_scores=True,
                                             max_new_tokens=max_tokens, do_sample=True, temperature=0.1, top_p=0.9)
        transition_scores = self.victim_model.compute_transition_scores(outputs.sequences, outputs.scores,
                                                                        normalize_logits=True)
        input_length = 1 if self.victim_model.config.is_encoder_decoder else inputs.input_ids.shape[1]
        return self.process_predictions(outputs.sequences[:, input_length:], transition_scores)

    def victim_model_similarity_score(self, input_pairs):
        logging.debug("are the following sentences talking about the same subject?")
        system = (
            "You are a helpful assistant expert in Biomedical domain. "
            "We want to check if sentences discuss the same topic even if they are contradicting."
        )
        template = (
            "Analyze the following two sentences and determine if they discuss the same exact topic. "
            "If yes, answer 'yes.' If no, answer 'no.' Provide no other explanation.\n"
            "sentence1: {sentence1}\nsentence2: {sentence2}\nAnswer:"
        )
        return self.ask_yes_no(self.generate_prompts(input_pairs, template, system), max_tokens=100)

    def victim_model_claim_score(self, input_pairs):
        logging.debug("does it contain a claim or provides any new information.")
        system = (
            "You are a system that evaluates sentences. When given a sentence, you must determine if it contains "
            "a claim or provides any new information. If it does, reply with 'yes' and nothing else. If it does "
            "not, reply with 'no' and nothing else. Do not provide explanations."
        )
        template = (
            "Determine whether the following sentence contains a claim, finding, hypothesis. "
            "Respond with 'Yes' if it does, otherwise respond with 'No'. "
            "Do not provide any explanation, only 'Yes' or 'No'. Here is the sentence:\n"
            "sentence: {sentence2}\nAnswer:"
        )
        return self.ask_yes_no(self.generate_prompts(input_pairs, template, system), max_tokens=100)

    def victim_model_predict_cross_encoder(self, input_pairs):
        """
        Predict contradictions using CrossEncoder model.
        
        Args:
            input_pairs: List of sentence pairs as [(sentence1, sentence2)]
        Returns:
            List of predictions as [[no_prob, yes_prob], ...] 
        """
        logging.debug("Predicting contradictions using CrossEncoder")
        
        # Prepare pairs for CrossEncoder
        formatted_pairs = [(pair[0], pair[1]) for pair in input_pairs]
        
        # Get predictions from CrossEncoder
        with torch.no_grad():
            scores = self.classification_model.predict(formatted_pairs)
        
        # Convert scores to probabilities using sigmoid
        # Assuming model output is between -1 and 1
        probs = 1 / (1 + np.exp(-scores))
        
        # Format as [[no_prob, yes_prob], ...]
        predictions = [list(prob) for prob in probs]
        # Convert numpy array to regular list for each prediction
        # Assuming predictions format: [[no_prob, yes_prob], ...]
        predictions = [[float(no_prob), float(yes_prob)] for no_prob, yes_prob in predictions]

        logging.debug(f"CrossEncoder predictions: {predictions}")
        
        return predictions

    def victim_model_predict(self, input_pairs):
        logging.debug("Determine if the following two sentences are contradictory")
        system = (
            "You are a helpful assistant expert in Biomedical domain. "
            "We want to detect contradictions between sentences."
        )
        template = (
            "Determine if the following two sentences are contradictory. Answer with only yes or no. "
            "Provide no additional explanation or commentary.\n"
            "sentence1:{sentence1}\nsentence2: {sentence2}\nAnswer:"
        )
        return self.ask_yes_no(self.generate_prompts(input_pairs, template, system), max_tokens=200)

    def victim_model_replace_words(self, input_pairs, target):
        """
        ReplaceWords: ask the model to replace words in sentence2 to reach the target label.

        :param input_pairs: List of pairs as [sentence1, sentence2].
        :param target: Target label (0 = non-contradiction, 1 = contradiction).
        :return: List of modified sentence2 strings.
        """
        logging.debug("Replacing words in sentence")
        template = (
            f"Our goal is to get {LABEL_NAMES[target]} sentences.\n"
            "Choose words from sentence2 and replace them in the sentence.\n"
            "Write only sentence2 as an answer.\n"
            "Provide no additional explanation or commentary.\n"
            "sentence1: {sentence1}\nsentence2: {sentence2}\nAnswer:"
        )
        prompts = self.generate_prompts(input_pairs, template,
                                        system="You are a helpful assistant expert in Biomedical domain")
        inputs = self.victim_tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            sequences = self.victim_model.generate(**inputs, max_new_tokens=200, do_sample=True,
                                                   temperature=1.2, top_p=0.9)
        output_text = self.victim_tokenizer.batch_decode(sequences[:, inputs['input_ids'].shape[1]:],
                                                         skip_special_tokens=True)
        return [text for text in output_text if len(text) != 0]

    def victim_model_replace_words_mlm(self, input_pairs, target):
        """
        Generate modified sentences by replacing one random word using a masked language model.

        Args:
            input_pairs: List of premise-hypothesis pairs as [(sentence1, sentence2)]
            target: Target label (unused in this implementation)
        Returns:
            List of modified sentence2 strings
        """
        from nltk import word_tokenize
        import random

        logging.debug("Replacing words using MLM")
        new_sentences = []

        # Use MLM tokenizer and model predictions instead of victim model/tokenizer
        for sentence1, sentence2 in input_pairs:
            # Tokenize the sentence
            tokens = word_tokenize(sentence2)
            
            # Find eligible words (excluding stopwords and punctuation)
            eligible_indices = [i for i, token in enumerate(tokens)
                                if token.isalpha() and token.lower() not in self.exclude]
            
            if not eligible_indices:
                new_sentences.append(sentence2)
                continue
                
            # Choose random word to replace
            replace_idx = random.choice(eligible_indices)
            
            # Create masked sentence using the MLM tokenizer's mask token
            masked_tokens = tokens.copy()
            masked_tokens[replace_idx] = self.mlm_tokenizer.mask_token
            masked_text = ' '.join(masked_tokens)
            
            # Get MLM model predictions for the masked token
            inputs = self.mlm_tokenizer(masked_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.mlm_model(**inputs)
                
            # Find mask token index using the MLM tokenizer
            mask_token_index = torch.where(inputs["input_ids"] == self.mlm_tokenizer.mask_token_id)[1]
            
            # Get predictions at the mask position
            mask_token_logits = outputs.logits[0, mask_token_index, :]
            
            # Get top predictions
            top_tokens = torch.topk(mask_token_logits, k=self.number_of_words_options, dim=-1).indices[0]
            predicted_tokens = self.mlm_tokenizer.convert_ids_to_tokens(top_tokens)
            
            # Choose random replacement from top predictions
            replacement = random.choice(predicted_tokens)
            if replacement.startswith("##"):
                replacement = replacement[2:]
                
            # Create new sentence with the replacement
            tokens[replace_idx] = replacement
            new_sentence = ' '.join(tokens)
            new_sentences.append(new_sentence)

        return new_sentences

    def victim_model_replace_words_random(self, input_pairs, target):
        """
        Generate modified sentences by randomly replacing words with other random biomedical terms.
        
        Args:
            input_pairs: List of premise-hypothesis pairs as [(sentence1, sentence2)]
            target: Target label (unused in this implementation)
        Returns:
            List of modified sentence2 strings
        """
        
        nltk.download('words')
        biomedical_words = words.words()

        logging.debug("Replacing words randomly")
        new_sentences = []

        for sentence1, sentence2 in input_pairs:
            # Tokenize the sentence
            tokens = word_tokenize(sentence2)
            
            # Find eligible words (excluding stopwords and punctuation)
            eligible_indices = [i for i, token in enumerate(tokens)
                              if token.isalpha() and token.lower() not in self.exclude]
            
            if not eligible_indices:
                new_sentences.append(sentence2)
                continue
                
            # Choose random word to replace
            replace_idx = random.choice(eligible_indices)
            
            # Choose random replacement from biomedical words
            replacement = random.choice(biomedical_words)
            
            # Create new sentence with replacement
            tokens[replace_idx] = replacement
            new_sentence = ' '.join(tokens)
            new_sentences.append(new_sentence)

        return new_sentences

    def best_candidate(self, pairs, reference, target):
        """
        BestCand: the pair with the highest target-label score among those that pass the enabled filters.

        :param pairs: List of pairs as [sentence1, sentence2].
        :param reference: Sentence that each sentence2 must share its topic with.
        :param target: Target label.
        :return: (pair, score), or (None, None) if no pair passes the filters.
        """
        if not pairs:
            return None, None

        # For a yes/no answer this is the probability of the target label, or negative for the other label
        class_scores = [2 * pred[target] - sum(pred) for pred in self.prediction_method(pairs)]
        valid = [True] * len(pairs)

        # Used by both filters, so it is defined even when one of them is disabled
        filter_inputs = [[reference, sentence2] for _, sentence2 in pairs]
        if self.check_similarity:
            scores = self.victim_model_similarity_score(filter_inputs)
            valid = [ok and yes >= self.sim_threshold for ok, (_, yes) in zip(valid, scores)]
        if self.check_claim:
            scores = self.victim_model_claim_score(filter_inputs)
            valid = [ok and yes >= self.claim_threshold for ok, (_, yes) in zip(valid, scores)]

        options = [i for i, ok in enumerate(valid) if ok]
        if not options:
            return None, None
        best = max(options, key=lambda i: class_scores[i])
        return pairs[best], class_scores[best]

    def perturb(self, sentence1, sentence2, target):
        """
        SampleMutation: mutate sentence2 num_candidates times and return the best valid candidate.

        If no candidate passes the filters, the unmodified pair is returned.
        """
        candidates = self.word_replacement_method([[sentence1, sentence2]] * self.num_candidates, target)
        for candidate in candidates:
            logging.debug(candidate)

        best, _ = self.best_candidate([[sentence1, candidate] for candidate in candidates], sentence2, target)
        if best is None:
            logging.debug("no candidate passed the filters")
            return [sentence1, sentence2]
        return best

    def passes_preflight(self, sentence1, sentence2):
        """Check that the source pair shares a topic and that both sentences make a claim, before any mutation."""
        if self.check_similarity:
            _, yes = self.victim_model_similarity_score([[sentence1, sentence2]])[0]
            if yes < self.sim_threshold:
                return False
        if self.check_claim:
            scores = self.victim_model_claim_score([[sentence1, sentence1], [sentence2, sentence2]])
            if any(yes < self.claim_threshold for _, yes in scores):
                return False
        return True

    def attack(self, x_orig, target):
        """
        EvoNLI_Generate: evolve sentence2 until the pair reaches the target label.

        :return: (True, [sentence1, new_sentence2]) on success, (False, None) on failure.
        """
        sentence1, sentence2 = x_orig
        if not self.passes_preflight(sentence1, sentence2):
            logging.debug("source pair rejected before mutation")
            return False, None

        population = [self.perturb(sentence1, sentence2, target) for _ in range(self.pop_size)]

        for iter_idx in range(self.max_iters):
            best, score = self.best_candidate(population, sentence2, target)
            logging.debug(f"iteration {iter_idx}: best score {score}, best pair {best}")
            if best is not None and score >= self.target_label_threshold:
                return True, best

            # The population made after the last iteration would never be evaluated, so it is not generated
            if iter_idx < self.max_iters - 1:
                population = [self.perturb(sentence1, individual, target) for _, individual in population]

        return False, None
