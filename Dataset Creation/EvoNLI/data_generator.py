import csv
import datetime
import logging
import os
import random
import unicodedata

import stopit
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from algorithm import EntailmentAttack

logging.basicConfig(level=logging.NOTSET)


def sanitize(string, forbidden_chars=None):
    if forbidden_chars is None:
        forbidden_chars = ["\r", "\n", ",", ";", "-", "*"]
    s = string
    if s is None:
        return ""
    for c in forbidden_chars:
        s = s.replace(c, " ")
    return s


def clean_text(text: str) -> str:
    text = sanitize(text)
    return (
        sanitize(unicodedata.normalize("NFKD", text).lower())
        .replace("\t", " ")
        .strip()
        .lower()
    )


def randomize_order(sample):
    """Put the two sentences in random order, to prevent positional bias."""
    return tuple(random.sample(list(sample), 2))


class generator:
    def __init__(
        self,
        input,
        output,
        same_sentence=False,
        word_replace_method="default",
        predict_method="default",
        check_similarity=True,
        check_claim=True,
        cross_encoder_model_path=None,
    ):
        print("init generator")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_id = "unsloth/Meta-Llama-3.1-70B-Instruct-bnb-4bit"

        self.victim_tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            load_in_8bit_fp32_cpu_offload=True,
        )
        self.victim_model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.victim_tokenizer.pad_token = self.victim_tokenizer.eos_token

        self.adversary = EntailmentAttack(
            self.victim_model,
            self.victim_tokenizer,
            word_replace_method=word_replace_method,
            predict_method=predict_method,
            check_similarity=check_similarity,
            check_claim=check_claim,
            cross_encoder_model_path=cross_encoder_model_path,
        )
        self.sentences = None
        # self.output_path = 'generated.tsv'
        self.input_path = input
        self.output_path = output
        self.samples = None
        self.timeout = 10 * 60
        self.same_sentence = same_sentence

    # def collect_sentences(self):
    #     """
    #     Collects pairs of sentences from a TSV file with 'sentence1' and 'sentence2' columns.

    #     Returns:
    #         list: List of tuples containing sentence pairs [(sentence1, sentence2), ...]
    #     """
    #     print(f"Collecting sentences from {self.input_path}")
    #     count = 0
    #     sentence_tuples = []

    #     with open(self.input_path, "r") as fIn:
    #         reader = csv.DictReader(fIn, delimiter="\t", quoting=csv.QUOTE_NONE)
    #         for row in reader:
    #             sentence1 = row["sentence1"].strip()
    #             sentence2 = row["sentence2"].strip()
    #             sentence_tuples.append((sentence1, sentence2))
    #             count += 1

    #     print(f"Collected {count} sentence pairs")
    #     self.sentences = sentence_tuples
    #     return sentence_tuples
    def collect_sentences(self):
        """
        Collects pairs of sentences from a TSV file with 'sentence1' and 'sentence2' columns.

        Returns:
            list: List of tuples containing sentence pairs [(sentence1, sentence2), ...]
        """
        print(f"Collecting sentences from {self.input_path}")
        count = 0
        sentence_tuples = []

        with open(self.input_path, "r") as fIn:
            reader = csv.DictReader(fIn, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                # Check for None before calling strip()
                sentence1 = row.get("sentence1", "").strip() if row.get("sentence1") is not None else ""
                sentence2 = row.get("sentence2", "").strip() if row.get("sentence2") is not None else ""
                
                # Only add valid sentence pairs (both non-empty)
                if sentence1 and sentence2:
                    sentence_tuples.append((sentence1, sentence2))
                    count += 1
                else:
                    print(f"Skipping row with missing or empty sentences: {row}")

        print(f"Collected {count} sentence pairs")
        self.sentences = sentence_tuples
        return sentence_tuples

    def save_checkpoint(self, filename, value):
        """
        Save the current checkpoint value to a file.

        Args:
            filename (str): The name of the checkpoint file.
            value (int): The checkpoint value to save.
        """
        with open(filename, "w") as file:
            file.write(str(value))

    def load_checkpoint(self, filename):
        """
        Load the checkpoint value from a file.

        Args:
            filename (str): The name of the checkpoint file.

        Returns:
            int: The last saved checkpoint value, or 0 if the file doesn't exist.
        """
        if os.path.exists(filename):
            with open(filename, "r") as file:
                return int(file.read().strip())
        return 0

    def save_dataset(self):
        """
        saving dataset on tsv file, so we don't have to create it everytime.
        :return:
        """
        # output_file = f"{len(self.samples)}_{self.output_path}"
        output_file = f"{self.output_path}_{self.start}_{self.end}.tsv"
        print(f"saving dataset to {output_file}")
        abstract_count = 0
        with open(output_file, "w") as fw:
            fw.write("\t".join(["sentence1", "sentence2", "label"]) + "\n")
            # print(self.samples)
            for instance1, instance2, label in tqdm(self.samples):
                fw.write(
                    "\t".join([clean_text(instance1), clean_text(instance2), label])
                    + "\n"
                )
                abstract_count += 1
        print(f"number of contradictions {self.contradictions}")
        print(f"number of non-contradictions {self.non_contradictions}")
        print(f"num_abstracts: {abstract_count}")
        print(f"done saving dataset")

    def generate_and_write(self, start, end):
        handle = "debugging creating data"
        logger = logging.getLogger(handle)

        print("generating samples")
        samples_count = 0
        self.contradictions = 0
        self.non_contradictions = 0
        x = datetime.datetime.now()
        self.samples = []
        # Fixed seed, so that a run resumed from a checkpoint sees the same order
        random.Random(42).shuffle(self.sentences)

        output_file = f"{x}_{self.output_path}.tsv"
        print(f"saving dataset to {output_file}")
        self.start = start
        self.end = end
        if start == -1 and end == -1:
            start = 0
            end = len(self.sentences)
        counter = self.load_checkpoint(f"checkpoint_{self.output_path}.tsv")
        if counter == 0:
            counter = start
        start = counter
        with open(output_file, "w") as fw:
            fw.write("\t".join(["sentence1", "sentence2", "label"]) + "\n")
            for results, conclusion in tqdm(self.sentences[start:end]):
                logger.debug(
                    f"current input \n sentence 1 : {results} \n sentence 2 : {conclusion}"
                )
                counter += 1
                self.save_checkpoint(f"checkpoint_{self.output_path}.tsv", counter)
                # Reset, so that a failed attempt never writes the previous result
                res, sample = False, None
                with stopit.ThreadingTimeout(self.timeout) as context_manager:
                    try:
                        res, sample = self.adversary.attack([results, conclusion], 0)
                    except Exception as error:
                        print(f"Attempt failed: {error!r}")

                # Did code finish running in under 5 seconds?
                if context_manager.state == context_manager.EXECUTED:
                    # print("COMPLETE...")
                    pass
                # Did code timeout?
                elif context_manager.state == context_manager.TIMED_OUT:
                    print("DID NOT FINISH...")
                    print(f"{results, conclusion} - non contradiction")

                if res:
                    sample = randomize_order(sample)
                    fw.write(
                        "\t".join(
                            [
                                clean_text(sample[0]),
                                clean_text(sample[1]),
                                "non-contradiction",
                            ]
                        )
                        + "\n"
                    )
                    self.samples.append((*sample, "non-contradiction"))
                    samples_count += 1
                    self.non_contradictions += 1

                # Reset, so that a failed attempt never writes the previous result
                res, sample = False, None
                with stopit.ThreadingTimeout(self.timeout) as context_manager:
                    try:
                        res, sample = self.adversary.attack([results, conclusion], 1)
                    except Exception as error:
                        print(f"Attempt failed: {error!r}")
                # Did code finish running in under 5 seconds?
                if context_manager.state == context_manager.EXECUTED:
                    # print("COMPLETE...")
                    pass
                # Did code timeout?
                elif context_manager.state == context_manager.TIMED_OUT:
                    print("DID NOT FINISH...")
                    print(f"{results, conclusion} - contradiction")

                if res:
                    sample = randomize_order(sample)
                    fw.write(
                        "\t".join(
                            [
                                clean_text(sample[0]),
                                clean_text(sample[1]),
                                "contradiction",
                            ]
                        )
                        + "\n"
                    )
                    self.samples.append((*sample, "contradiction"))
                    samples_count += 1
                    self.contradictions += 1
                print(f"current number of samples is {samples_count}")

        print(f"number of contradictions {self.contradictions}")
        print(f"number of non-contradictions {self.non_contradictions}")
        print(f"num_sentences: {samples_count}")
        self.save_dataset()
        print(f"done saving dataset")
