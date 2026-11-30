# Hungarian Loanword Detection

Machine-learning pipeline for detecting loanwords in Hungarian, built for my master's thesis
*Detecting Loanwords in Hungarian: A Machine Learning Approach*
(MSc in Informatics: Language Technology, University of Oslo, 2026).

The project turns a scanned etymological dictionary (ÚESz, *Új magyar etimológiai szótár*) into a
structured lexical database of 9,860 dictionary articles, which expand to 13,191 subentries because
word-family articles contain several headwords each. The database is then enriched with
phonological, morphological and semantic features, and logistic-regression classifiers are trained
to predict whether a Hungarian word is a loanword, and if so, from which donor-language family.

## What the pipeline does

```
ÚESz PDF ──► marked text ──► structured JSON entries ──► etymology CSV
                                                              │
              feature enrichment ◄────────────────────────────┘
              • IPA transcription (phonemizer / eSpeak NG)
              • phoneme n-grams + vowel-pattern features
              • articulatory features
              • POS tagging (emMorph via HFST)
              • semantic fields (OdeNet / Princeton WordNet)
                                                              │
              logistic-regression experiments ◄───────────────┘
              • binary: loanword vs. native
              • multinomial: donor-language family (9 classes)
              • feature ablation, error analysis, surface-form stress tests
```

Everything is plain Python (pandas, scikit-learn) organized as importable helper modules
(`helpers/`, ~12,000 lines) plus three notebooks that run extraction, morphology audit and
classification end to end via `run_pipeline.py`.

## Results

**Binary loanword detection** (11,241 lemmas, stratified 5-fold CV):

| Feature set              | Accuracy | Macro F1 |
|--------------------------|---------:|---------:|
| Majority baseline        |    0.556 |    0.358 |
| Phoneme n-grams          |    0.828 |    0.827 |
| + vowel patterns         |    0.830 |    0.829 |
| + articulatory features  |    0.831 |    0.830 |
| + part of speech         |    0.849 |    0.847 |
| + semantic fields (full) |**0.854** |**0.852** |

**Multinomial donor-family classification** (9 classes, 11,241 lemmas, 5-fold CV):

| Feature set              | Accuracy | Macro F1 |
|--------------------------|---------:|---------:|
| Majority baseline        |    0.444 |    0.068 |
| Phoneme n-grams          |    0.577 |    0.380 |
| Full feature set         |**0.604** |**0.404** |

The phonological signal alone carries most of the binary decision, since loanwords tend to sound
different. By contrast, donor-family attribution is much harder and benefits more from POS and
semantic features.

All figures on this page come from a run of `python run_pipeline.py` on 30 November 2026, in an
empty clone of this repository and a new Python 3.10 environment built from `requirements.txt`,
using nothing but the 42 PDFs downloaded from ÚESzWeb. The extraction produced 9,860 dictionary
articles and the three notebooks completed in about eight minutes. The thesis reported 0.851 and
0.399 on a dataset of 11,211 lemmas, because the etymology parser was developed further after the
thesis experiments were run and now recovers a slightly different set of entries.

Aggregate statistics from the extracted database:

| | |
|---|---|
| ![Loanword origins by attestation period](docs/figures/origin_by_period.jpeg) | ![Verb endings by origin](docs/figures/verb_endings_by_origin.jpeg) |

### Why these donor groups and periods

The period boundaries are historical rather than linguistic. They mark events
that changed the political and social environment in which borrowing happened.

**Up to 1300** covers the earliest written period and roughly corresponds to
the age of the Árpád dynasty, which ended with the death of Andrew III in 1301.
**1526** is the Battle of Mohács and the end of the medieval Kingdom of Hungary
as a unified independent state. **1700** reflects the end of Ottoman rule over
most of historical Hungary after the Treaty of Karlowitz in 1699, and the
beginning of stronger Habsburg consolidation. **1867** is the Austro-Hungarian
Compromise, which created the Dual Monarchy.

The donor groups follow the same history. Indo-Iranian and Turkic contact
predates the Hungarian settlement of the Carpathian Basin around 895 to 900.
Slavic influence grows after the settlement, especially in vocabulary connected
with agriculture and settled life. Latin is a special case, since it was the
written language of church, law and administration and remained official in
Hungary until 1844. German enters first through settlement, towns, trade and
mining, then dominates again under Habsburg administration between 1700 and
1867. Romance influence is tied to Italian and Latin cultural contact, and
English borrowing is largely a twentieth-century layer.

This matters for classification because older borrowings are usually more
integrated. Early Turkic, Slavic and Indo-Iranian loans often behave like
inherited vocabulary, which is exactly what the recall figures below show.

One caveat applies throughout. The periods refer to the year of **first
attestation in ÚESz**, not necessarily to the year a word actually entered
Hungarian.

### Where the classifier struggles

The full model was broken down by part of speech, donor family and first
attestation period. Values are means across the five folds, with standard
deviations after the plus-minus sign, and n is the average number of true
target-class items per fold.

**By part of speech** (+art, the strongest configuration without explicit POS features):

| POS | Non-loan F1 | Loan F1 |
|---|---|---|
| verb | 0.93 ±0.01 (n=458) | 0.76 ±0.04 (n=120) |
| noun | 0.66 ±0.03 (n=345) | 0.86 ±0.02 (n=974) |
| adj_adv | 0.83 ±0.02 (n=132) | 0.82 ±0.02 (n=116) |

Nouns dominate the loanword class and verbs the non-loan class, so the
classifier is strongest exactly where phonology and class distribution agree.

**Loanword recall by donor family** (full model):

| Donor family | Recall |
|---|---|
| international | 0.96 ±0.01 (n=214) |
| Latin | 0.95 ±0.01 (n=289) |
| English | 0.89 ±0.07 (n=28) |
| wanderword | 0.88 ±0.05 (n=49) |
| German | 0.86 ±0.02 (n=283) |
| Romance | 0.84 ±0.02 (n=90) |
| Slavic | 0.79 ±0.04 (n=191) |
| Indo-Iranian | 0.60 ±0.00 (n=12) |
| Turkic | 0.56 ±0.04 (n=81) |

Turkic and Slavic loans are the hardest to recover. They entered Hungarian
early and adapted to its phonology, which leaves little for an IPA-based
classifier to detect.

Age alone does not explain the pattern, though. Wanderwords are early too, yet
reach 0.88. Several of them are cultural or material terms that travelled
through a number of European languages, such as *topáz* (1208), *kristály*
(1416) and *rubin* (1478). Words like these may have circulated in literate,
commercial or otherwise multilingual settings, which could have preserved more
of their donor-language shape. That is an interpretation rather than something
the data here can demonstrate.

**By first attestation period** (full model):

| Period | Non-loan F1 | Loan F1 |
|---|---|---|
| up to 1300 | 0.79 ±0.02 (n=145) | 0.73 ±0.01 (n=123) |
| 1301-1526 | 0.85 ±0.02 (n=263) | 0.80 ±0.02 (n=207) |
| 1527-1700 | 0.86 ±0.01 (n=240) | 0.89 ±0.01 (n=314) |
| 1701-1867 | 0.85 ±0.01 (n=327) | 0.90 ±0.01 (n=468) |
| 1868 and after | 0.65 ±0.03 (n=22) | 0.93 ±0.01 (n=124) |

Loanword detection improves steadily over time. The non-loan score drops
sharply after 1868, but that group has only 22 items per fold, and several of
them are modern coinages with loan-like shapes.

**Which donor families get confused** (row-normalised, full multinomial model,
diagonal is recall in percent):

| True class | Recall | Most common confusion |
|---|---|---|
| non-loan | 76.4 | Turkic 5.9, Slavic 5.8 |
| Latin | 63.7 | international/wanderword 14.1 |
| German | 51.7 | international/wanderword 11.8 |
| Slavic | 49.4 | non-loan 13.4 |
| international/wanderword | 43.7 | Latin 16.9 |
| Turkic | 35.9 | non-loan 25.2 |
| English | 26.8 | German 25.4, international 21.1 |
| Romance | 20.4 | international 19.1, German 16.4 |
| Other loan | 10.9 | non-loan 27.9, Slavic 15.5 |

The confusions are linguistically sensible rather than random. English is
pulled toward German and the international class, Turkic toward non-loan
because those borrowings are old and fully integrated, and Latin toward the
international group it historically fed.

## A note on data availability

The source dictionary (ÚESz) is copyrighted. **This public repository therefore contains the
complete code but none of the dictionary-derived data**. This means no PDFs, no extracted JSON
entries, no enriched CSVs, and the notebooks are published with their outputs cleared. With
authorized access to the ÚESz PDFs, the entire database can be rebuilt from scratch with
`python run_pipeline.py`.

The one dataset included, `input_files/wiktionary_hu_borrowed_from_english_manually_grouped.csv`,
is derived from [Wiktionary](https://www.wiktionary.org/) (CC BY-SA) and manually grouped by me.

### Getting the dictionary PDFs

The ÚESz PDFs are freely downloadable from **ÚESzWeb**
(<https://uesz.nytud.hu/downloads.html>). The page is in Hungarian and has
two columns, and you need every file from both.

![The ÚESzWeb downloads page, with the Szótár column on the left and Segédletek on the right](docs/figures/ueszweb_downloads.png)

Under **Szótár** you will find the 33 per-letter volumes, from *ÚESz - A, Á*
through *ÚESz - Zs*. Under **Segédletek** you will find the nine front-matter
files, starting with *Előszó* and ending with *Bibliográfia*. Click the
**PDF Letöltése** button on every row in both columns. *Letöltések* means
downloads and *PDF Letöltése* means download PDF, so the grey button on the
right of each row is the one to click.

Screenshot of <https://uesz.nytud.hu/downloads.html>, reproduced here only to
show where the download buttons are. The dictionary and the site belong to the
Hungarian Research Centre for Linguistics.

Place all 42 files, **with their original filenames unchanged**, into the
folder below. Create it if it does not exist.

```
uesz_extract/uesz_pdf/
```

The pipeline picks up every `*.pdf` in that folder, so the front matter and the per-letter volumes
are all processed together:

```
uesz_extract/uesz_pdf/
├── 1_uesz_eloszo.pdf          9 front-matter PDFs
├── ...                        (preface, guide, abbreviations, symbols, …)
├── 9_uesz_bibliografia.pdf
├── uesz-A.pdf                 33 per-letter volumes
├── uesz-B.pdf
├── ...
└── uesz-ZS.pdf
```

Then run `python run_pipeline.py`. The marked text, the 9,860 structured JSON entries and the
enriched CSVs are regenerated into `uesz_extract/uesz_output/`, which is git-ignored. Nothing
derived from the dictionary is ever committed.

The dictionary text remains the property of the Hungarian Research Centre for Linguistics
(Nyelvtudományi Kutatóközpont); this repository only provides the code that processes it.

## Repository structure

Three notebooks drive the work, and `run_pipeline.py` executes them in order.

- `uesz_extract/01_pdf_to_txt_to_json_to_csv.ipynb`: extraction and enrichment pipeline.
- `emmorph_audit/02_emmorph_test.ipynb`: audit of emMorph's ability to recover dictionary base
  lemmas from derivational forms.
- `classification/03_log_reg_classification.ipynb`: all classification experiments, ablations
  and error analyses.
- `docs/figures/`: selected aggregate figures from the thesis.

All real work lives in `helpers/` as importable modules, so the notebooks stay thin.

**From PDF to structured entries**

- `pdf_to_txt.py`: converts the original PDFs into marked text files.
- `process_uesz_txt_files.py`: splits marked text into dictionary entries and writes structured JSON.
- `block_extraction.py`, `head_extraction.py`, `entry_builder.py`, `entry_predicates.py`: article
  segmentation, headline parsing and the rules that decide what counts as an entry or subentry.
- `regexes.py`, `normalization.py`, `summary_normalization.py`, `ueszweb_abbreviations.py`:
  character normalisation, abbreviation expansion and the shared pattern library.

**Etymology parsing**

- `etymology_parser.py`: 3,300 lines that turn natural-language etymology descriptions into
  structured fields for origin, donor family, formation type and derivational base.
- `etymology_filters.py`, `etymology_analysis_tables.py`: filtering and aggregate tables over the
  parsed etymologies.
- `export_etymology_csv.py`: exports the structured JSON entries into a CSV table.

**Feature enrichment**

- `ipa_enrichment.py`: IPA transcription through `phonemizer`.
- `emmorph_pos.py`: part-of-speech tagging through emMorph and HFST.
- `semantic_features.py`: approximate semantic labels from OdeNet and Princeton WordNet.
- `suffix_variants.py`: suffix handling used by the morphological steps.
- `append_wiktionary_english_loans.py`: merges the Wiktionary-derived English loan list.

**Modelling**

- `phonology.py`: builds the phonological representation, including phoneme n-grams and
  vowel-pattern features, and applies the filters that decide which lemmas enter the binary dataset.
- `classification.py`: trains and evaluates the binary and multinomial classifiers.
- `emmorph_test.py`: the emMorph audit logic used by the second notebook.

## Usage

### 1. Install the Python dependencies

```bash
conda create -n uesz python=3.10
conda activate uesz
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or with a virtual environment, if Python 3.10 is already installed:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Check the external tools

```bash
hfst-lookup --version
espeak-ng --version
```

On Windows, use `hfst-lookup.exe -V`. If HFST is installed but not on `PATH`, set `HFST_LOOKUP`
as shown under External dependencies below.

### 3. Add the dictionary PDFs and the transducer

Place the 42 ÚESz PDFs in `uesz_extract/uesz_pdf/` and the compiled emMorph transducer at
`input_files/hu.hfstol`. Neither is distributed with this repository.

### 4. Run the pipeline

```bash
python run_pipeline.py
```

This executes the three notebooks in order, exactly as if they were run by hand. Executed copies
land in `pipeline_runs/<timestamp>/` as run logs, and are not tracked by Git.

Outputs are written to:

- `uesz_extract/uesz_output/`: marked text, structured JSON and the current CSV output.
- `input_files/`: the enriched CSV used by the classification notebook.
- `emmorph_audit/emmorph_output/`: emMorph audit tables.
- `classification/`: classification figures and notebook-level outputs.

### Reproducing only the classification results

If the enriched CSV already exists, the extraction pipeline can be skipped and
`classification/03_log_reg_classification.ipynb` run on its own. It covers the binary experiments,
the multinomial experiments, the feature ablations, the error analyses and the surface-form tests.

The figures reported above come from a fresh extraction, so running the pipeline yourself should
reproduce them. They differ slightly from the numbers printed in the thesis, because the etymology
parser was developed further afterwards. Those differences are concentrated in the parser-derived
fields for derivational base and formation type, while IPA transcriptions, attestation years,
definitions and semantic labels are unaffected.

## External dependencies

The pinned package versions were tested with Python 3.10. A much newer Python may cause packages
such as SciPy to build from source instead of installing from pre-built wheels.

```bash
pip install -r requirements.txt
```

Three further components are not installed by pip.

### HFST and emMorph

The POS enrichment step uses emMorph through HFST lookup. The Python wrapper is part of the helper
code, and it calls the HFST command-line executable with `subprocess` and parses the tab-separated
output. It does not use the Python `hfst` package.

Two things are needed. The HFST lookup tool, called `hfst-lookup.exe` on Windows and `hfst-lookup`
elsewhere, and the compiled Hungarian transducer `hu.hfstol` from the
[emMorph project](https://github.com/nytud/emMorph). The transducer is not redistributed here, so
obtain it separately and place it at `input_files/hu.hfstol`, which is the path the notebooks and
`run_pipeline.py` read automatically.

**Windows.** Precompiled HFST binaries are distributed through Apertium at
<https://apertium.projectjj.com/win32/nightly/>. Download `hfst-latest.x86_64.7z`, extract it with
7-Zip, and locate `hfst-lookup.exe` under the `bin` directory. If extraction reports errors for
`.symlink` files, those can be skipped as long as `hfst-lookup.exe` is present. Then either add the
`bin` directory to `PATH`, or set the variable directly:

```powershell
$env:HFST_LOOKUP = "C:\Users\<USER>\hfst\bin\hfst-lookup.exe"
```

**Debian and Ubuntu.**

```bash
sudo apt update
sudo apt install hfst
hfst-lookup --version
```

**macOS.**

```bash
brew install hfst
hfst-lookup --version
```

If the tool is installed but not on `PATH`, point `HFST_LOOKUP` at it:

```bash
export HFST_LOOKUP="/path/to/hfst-lookup"
```

### eSpeak NG

The IPA enrichment step uses `phonemizer` with the eSpeak NG backend, which must be available on
the machine running the pipeline.

```bash
espeak-ng --version
```

### OdeNet and WordNet

The semantic-field step uses the Python `wn` package with OdeNet and the English OMW WordNet 3.1
resource. These are not installed by `pip install -r requirements.txt`. To reproduce the thesis
labels, download the pinned versions:

```bash
python -m wn download odenet:1.3 omw-en31:1.4
```

The emMorph analyzer is documented at <https://e-magyar.hu/en/textmodules/emmorph>, and its source
repository is at <https://github.com/nytud/emMorph>.

## License

Code is MIT-licensed (see `LICENSE`). The Wiktionary-derived CSV is CC BY-SA.
