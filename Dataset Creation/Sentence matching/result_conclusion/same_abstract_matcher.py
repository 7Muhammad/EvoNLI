import difflib

import transformers
import torch
from huggingface_hub import login
from awq import AutoAWQForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import re
from collections import defaultdict
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
from tqdm import tqdm
import unicodedata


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
    return sanitize(unicodedata.normalize('NFKD', text).lower()).replace("\t", " ").strip().lower()


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", text).lower()).strip()


def has_role(sentence, labeled_sentences, role, cutoff=0.9):
    """
    Check that a sentence the model extracted is labeled with the given role in PubMed RCT.

    :param labeled_sentences: List of (role, sentence) from the same abstract.
    """
    target = normalize(sentence)
    scored = [(difflib.SequenceMatcher(None, target, normalize(s)).ratio(), r) for r, s in labeled_sentences]
    best = max((score for score, _ in scored), default=0)
    return best >= cutoff and any(score == best and r == role for score, r in scored)


def one_line(text):
    """The output is a TSV file, so sentences must not contain tabs or line breaks."""
    return " ".join(text.split())


class Llama_same_abstract_sentence_matching:

    def __init__(self, path):
        # PubMed 200k RCT split file, e.g. PubMed_200k_RCT/test.txt
        self.path = path
        self.abstracts = {}
        self.labeled_sentences = defaultdict(list)  # abstract ID -> [(role, sentence)]
        self.samples = []
        self.output_file = "matched_same_abstract_sentences.tsv"

        # init Llama
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # model_id = 'hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4'
        # model_id = 'meta-llama/Llama-3.1-8B-Instruct'
        self.model_id = "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"

        self.victim_tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.victim_model = LlamaForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=device,
        )

        self.victim_tokenizer.pad_token = self.victim_tokenizer.eos_token

    def parse_abstracts(self, file_path):
        abstracts = defaultdict(list)  # Dictionary to store abstracts
        current_id = None  # To track the current abstract ID

        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                # Check for a new abstract identifier
                if line.startswith("###"):
                    current_id = line[3:]  # Extract the abstract ID
                elif current_id and line:  # Ensure we have an ID and non-empty line
                    section, sentence = line.split("\t", 1)  # Split into section and content
                    self.labeled_sentences[current_id].append((section, sentence))
                    abstracts[current_id].append(sentence)  # Add the sentence to the abstract

        # Combine sentences for each abstract
        combined_abstracts = {key: " ".join(sentences) for key, sentences in abstracts.items()}
        self.abstracts = combined_abstracts
        return combined_abstracts

    def ask_llama(self, instruction):
        prompt = [
            {"role": "system", "content": "You are a helpful assistant expert in Biomedical domain"},
            {"role": "user", "content": instruction},
        ]
        inputs = self.victim_tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to("cuda")

        outputs = self.victim_model.generate(**inputs, do_sample=True, max_new_tokens=256)
        answer = \
        self.victim_tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]

        return answer

    def match_sentences(self):
        self.parse_abstracts(self.path)

        for pmid, abstract in tqdm(self.abstracts.items()):
            conclusion = self.ask_llama(f"""
                Extract one sentence from the following abstract that summarize the conclusion of the following biomedical abstract in one sentence without providing any further explanation or additional information\n
                Abstract: {abstract}
                Answer:\n
                """)

            support = self.ask_llama(f"""From the given conclusion, extract a single supporting sentence from the abstract, which is not the provided conclusion, without providing any explanation or additional information:\n
                Abstract: {abstract}\n
                Conclusion: {conclusion}\n
                Answer:\n
                """)

            # Keep the pair only if the PubMed RCT labels confirm a result and a conclusion sentence
            labeled = self.labeled_sentences[pmid]
            if has_role(support, labeled, "RESULTS") and has_role(conclusion, labeled, "CONCLUSIONS"):
                self.samples.append((support, conclusion))
        # TODO suffle the sentences
        print(f"saving dataset to {self.output_file}")
        with open(self.output_file, "w") as fw:
            fw.write("\t".join(["sentence1", "sentence2"]) + "\n")
            for sentence1, sentence2 in tqdm(self.samples):
                fw.write("\t".join([one_line(sentence1), one_line(sentence2)]) + "\n")
        print(f"done saving dataset")
        print(f"current number of samples is {len(self.samples)}")

