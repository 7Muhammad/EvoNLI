# EvoNLI and SciCon

Code and data for the TMLR paper **[Evolutionary Self-Supervised Contradiction Detection for Biomedical NLI](https://openreview.net/forum?id=WVsNnpVse8)** by Muhammad Ghoummaid, Ido Guy and Kira Radinsky.

EvoNLI is an evolutionary algorithm that creates contradiction training data. It starts from a pair of sentences that do not contradict each other and rewrites words in the second one until a frozen language model predicts the target label (contradiction or non-contradiction). Two filters check that each rewrite stays on topic and still makes a claim. The source pair must pass the same checks before it is rewritten. Applied to PubMed abstracts of randomized controlled trials, EvoNLI produced **SciCon**, a dataset of 9,342 labeled sentence pairs.

This repository contains:

- the EvoNLI generation code
- the SciCon dataset
- scripts to fine-tune and evaluate language models on biomedical contradiction detection

Trained model weights are **not** included, and neither are the evaluation benchmarks (see [Cardio and Hard-Cardio](#cardio-and-hard-cardio) and [MedNLI](#mednli)).

## Repository structure

```
.
├── Dataset Creation/
│   ├── EvoNLI/
│   │   ├── algorithm.py                  # The evolutionary algorithm (EntailmentAttack)
│   │   ├── create_dataset.py             # Command-line entry point
│   │   └── data_generator.py             # Loads the model, runs the algorithm, writes TSV files
│   └── Sentence matching/                # Creates the input sentence pairs from PubMed RCT
│       ├── conclusion_conclusion/
│       │   ├── apply_matching.py         # Command-line entry point
│       │   └── generated_conclusion_conclusion_matcher.py
│       └── result_conclusion/
│           ├── apply_matching.py         # Command-line entry point
│           └── same_abstract_matcher.py
├── Example dataset/
│   └── SCICON.tsv                        # The SciCon dataset
├── Finetuning/
│   ├── finetune_seqcls.py                # Fine-tuning and evaluation
│   ├── zero_shot.py                      # Zero-shot evaluation
│   └── yaml_model_configs/               # One file per model
├── Test Datasets/                        # Create this folder for the benchmark files (not included)
├── requirements.txt                      # Generation, fine-tuning and evaluation
└── requirements-sentence-matching.txt    # Sentence matching only
```

## Setup

The pinned versions in `requirements.txt` come from a Python 3.11 environment.

```bash
pip install -r requirements.txt
pip install --no-deps unsloth==2026.5.2 unsloth_zoo==2026.5.1
python -c "import nltk; [nltk.download(p) for p in ('stopwords', 'punkt', 'punkt_tab')]"
```

- **Unsloth** is installed with `--no-deps` because its declared dependencies conflict with the other pinned versions.
- **Sentence matching** needs a separate environment, because `autoawq` requires an older `transformers`: `pip install -r requirements-sentence-matching.txt`.
- **GPU:** generation, sentence matching, fine-tuning and zero-shot evaluation need a CUDA GPU. Generation and sentence matching load a 4-bit Llama 3.1 70B model.
- **Hugging Face:** if a model requires a login, run `huggingface-cli login`. The fine-tuning scripts also read `HF_TOKEN`.
- **Weights & Biases:** `finetune_seqcls.py` always logs to W&B. Set `WANDB_MODE=offline` to run it without an account. For `zero_shot.py`, pass `--no_wandb`.

## Data

All data files are tab-separated, with the columns `sentence1`, `sentence2` and `label`. The label is `contradiction` or `non-contradiction`.

### SciCon

`Example dataset/SCICON.tsv` has 9,342 pairs: 4,507 contradiction and 4,835 non-contradiction. The text is lowercased, and the characters `,` `;` `-` `*` are replaced with spaces.

**Known issue:** in 158 rows (1.7%), the sentence pair is the same as in the previous row but has the opposite label. The file is kept as is, because it is the version used in the paper.

### Cardio and Hard-Cardio

| Files | Train | Dev | Test |
|---|---|---|---|
| `cardio_*.tsv` | 1,347 | 198 | 227 |
| `hard_cardio_*.tsv` | 1,347 | 198 | 227 |

These files are **not** included in this repository. They are derived from [ManConCorpus](http://staffwww.dcs.shef.ac.uk/people/M.Stevenson/resources/bio_contradictions/) by Abdulaziz Alamri and Mark Stevenson ([paper](https://doi.org/10.1186/s13326-016-0083-z)), which is licensed under [CC BY-NC-SA 2.0 UK](http://creativecommons.org/licenses/by-nc-sa/2.0/uk/). The original claims were turned into labeled sentence pairs, following Makhervaks et al. (2023). Hard-Cardio also removes negation words. The script that made our files is not in this repository.

To evaluate on these benchmarks, create a `Test Datasets/` folder and save your files there under the names above, in the format described at the start of this section. The counts are the number of rows in the files we used.

### MedNLI

MedNLI cannot be redistributed. To use it:

1. Request access at <https://physionet.org/content/mednli/>. You need a credentialed PhysioNet account and must sign the data use agreement.
2. Convert the files to the format above. Label `entailment` and `neutral` pairs as `non-contradiction`.
3. Save them in `Test Datasets/` under these names:

| Files | Train | Dev | Test |
|---|---|---|---|
| `MedNLI_{train,dev,test}.tsv` | not counted | 1,395 | 1,422 |
| `MedNLI_Cardio_{train,dev,test}.tsv` | 2,387 | 241 | 336 |
| `MedNLI_Endocrinology_{train,dev,test}.tsv` | 438 | 73 | 65 |
| `MedNLI_Gynecology_{train,dev,test}.tsv` | 289 | 35 | 23 |
| `MedNLI_Obstetrics_{train,dev,test}.tsv` | 802 | 144 | 108 |
| `MedNLI_Surgery_{train,dev,test}.tsv` | 728 | 93 | 77 |

The counts are the number of rows in the files we used. The scripts skip rows without a valid label.

Training on SciCon and testing on the benchmarks only needs the test files.

**Specialty subsets:** the script that made our specialty files is not in this repository. The subsets follow Makhervaks et al. (2023), whose repository has the [keyword lists and filtering script](https://github.com/dmakhervaks/medical-contradictions/tree/main/snomed/mednli_subspecialties). We have not checked that this script reproduces our files exactly.

`.gitignore` excludes `MedNLI_*.tsv`, so these files are not committed by accident. It does the same for the Cardio and Hard-Cardio files.

## Usage

### 1. Create the input sentence pairs

In the sentence-matching environment, download [PubMed 200k RCT](https://github.com/Franck-Dernoncourt/pubmed-rct), then run both matching scripts on a split file:

```bash
git clone https://github.com/Franck-Dernoncourt/pubmed-rct.git
RCT="$PWD/pubmed-rct/PubMed_200k_RCT/test.txt"

(cd "Dataset Creation/Sentence matching/result_conclusion" && python apply_matching.py --input "$RCT")
(cd "Dataset Creation/Sentence matching/conclusion_conclusion" && python apply_matching.py --input "$RCT")
```

| Script folder | Output file, written in the same folder | `sentence1` | `sentence2` |
|---|---|---|---|
| `result_conclusion` | `matched_same_abstract_sentences.tsv` | Supporting sentence from the abstract | Conclusion |
| `conclusion_conclusion` | `generated_conclusion_conclusion.tsv` | Conclusion written by the model | Conclusion extracted from the abstract |

The scripts check the sentences that the model extracts against the PubMed RCT labels. A pair is kept only if its supporting sentence is labeled RESULTS and its conclusion is labeled CONCLUSIONS.

### 2. Generate a dataset with EvoNLI

Switch back to the main environment and use one of those two files as the input. The default options are the paper's main method: the language model replaces words and classifies pairs, and both filters are on.

```bash
cd "Dataset Creation/EvoNLI"
python create_dataset.py \
  --input "../Sentence matching/result_conclusion/matched_same_abstract_sentences.tsv" \
  --output generated_result_conclusion
```

| Option | Meaning |
|---|---|
| `--input` | TSV file with `sentence1` and `sentence2` columns |
| `--output` | Name used in the output files. Use a plain name, not a path |
| `--start`, `--end` | Range of pairs to process, after shuffling. Default: all pairs |
| `--word-replace-method` | `default` (language model), `mlm` (PubMedBERT) or `random` |
| `--predict-method` | `default` (language model) or `cross_encoder` |
| `--cross-encoder-path` | Your cross-encoder model. Required with `cross_encoder`; we do not provide one |
| `--no-check-similarity`, `--no-check-claim` | Turn off a filter |

Each run writes to the current folder:

- `<date and time>_<output>.tsv`, filled in as pairs are generated
- `<output>_<start>_<end>.tsv`, written at the end
- `checkpoint_<output>.tsv`, which stores the position. A new run with the same `--output` continues from there, so delete it to start over

**Settings:** the defaults follow the paper's hyperparameter table: population 4, 5 candidates per mutation, at most 4 iterations, and thresholds of 0.4 (target label), 0.5 (similarity) and 0.9 (claim).

**Code version:** the code was updated for this release to match the published algorithm and settings. It is not the exact code that produced SciCon or the paper's results, and neither was regenerated with it.

### 3. Fine-tune and evaluate

Train on SciCon and test on Cardio (needs the Cardio files, see [Data](#data)):

```bash
cd Finetuning
python finetune_seqcls.py \
  --yaml mistral-7b-instruct-v0.3-bnb-4bit.yaml \
  --method \
  --method_data "../Example dataset/SCICON.tsv" \
  --data_dir "../Test Datasets" \
  --field_dataset cardio
```

Add `--test_all` to evaluate on the test files of all eight benchmarks after training. This needs the Cardio, Hard-Cardio and MedNLI files.

| Option | Meaning |
|---|---|
| `--yaml` | A file name from `yaml_model_configs/` |
| `--method` | Train on the file given in `--method_data` |
| `--field` | Train on the benchmark given in `--field_dataset` |
| `--all` | Train on both |
| `--num_epochs` | Default 15. Ignored by the bio profile below |
| `--training_profile` | `paper` (default) or `bio`, see below |
| `--pool_splits` | With `--method --test_all`, evaluate on the train, dev and test files together |
| `--random_seed` | Default 42 |
| `--keep_model` | Keep the best LoRA adapter. By default, checkpoints are deleted after evaluation |

The default settings are those in the paper's fine-tuning table:

| Setting | Value |
|---|---|
| Optimizer | 8-bit AdamW |
| Learning rate | 2e-5 |
| Batch size | 4, with 8 gradient accumulation steps (effective 32) |
| Epochs | 15, with early stopping after 4 evaluations without improvement |
| Schedule | Cosine, warmup ratio 0.05 |
| Weight decay | 0.01 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | All attention and MLP projections |

`--training_profile bio` selects a lighter alternative: learning rate 5e-5, 3 epochs, LoRA 4 / 8 / 0.20 on `q_proj` and `v_proj`. If a 70B or 72B model runs out of memory, lower `--train_batch_size`.

### 4. Zero-shot evaluation

This example needs the Cardio test file (see [Data](#data)):

```bash
cd Finetuning
python zero_shot.py \
  --yaml mistral-7b-instruct-v0.3-bnb-4bit.yaml \
  --test_data "../Test Datasets/cardio_test.tsv" \
  --no_wandb
```

To run the test files of all eight benchmarks, replace `--test_data ...` with `--test_all --data_dir "../Test Datasets"`. This needs the Cardio, Hard-Cardio and MedNLI files.

Both scripts save their predictions in `Finetuning/prediction_results/`. The main metric is ROC-AUC. With MedNLI, these files contain MedNLI sentences, so do not share them.

## Citation

```bibtex
@article{ghoummaid2026evolutionary,
  title   = {Evolutionary Self-Supervised Contradiction Detection for Biomedical {NLI}},
  author  = {Ghoummaid, Muhammad and Guy, Ido and Radinsky, Kira},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=WVsNnpVse8}
}
```

If you use Cardio or Hard-Cardio, please also cite ManConCorpus (Alamri and Stevenson, 2016).
