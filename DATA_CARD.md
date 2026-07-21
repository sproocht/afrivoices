# Data Card — AfriVoices East Africa ASR

# Part A: Competition Dataset (organisers' data card)

**Dataset:** AfriVoices-KE (*African Next Voices — Pilot Data Collection in
Kenya*), released by the **KenCorpus Consortium** (Maseno University,
USIU-Africa, Kabarak University, DeKUT, LDRI) and **Digital Umuganda**,
funded by the Gates Foundation. **License: CC BY 4.0.**

## Dataset Description 
The **AfriVoices East Africa** dataset consists of both scripted (Read) and unscripted (Spontaneous) speech samples recorded across multiple dialects and regions. It is explicitly curated to support the development of robust Automatic Speech Recognition (ASR) models capable of handling diverse linguistic variations, regional accents, and environmental conditions.

## Dataset Breakdown &amp; Statistics

The dataset spans six major languages, encompassing specific regional dialects and varying amounts of audio hours split by collection methodology:

| Language         | Dialects Included                                                                          | ISO Code | Read Method (Hrs) | Spontaneous Method (Hrs) | Total Hours |
|------------------|--------------------------------------------------------------------------------------------|----------|-------------------|--------------------------|-------------|
| **Swahili**      | Swahili-English (Nairobi, Kisii, Wajir, Mombasa, Nakuru), Swahili Tanzania (Dar-es-Salaam) | `swa`    | 0                 | 2,979                    | 2,979       |
| **Kikuyu**       | Gĩ-Kabete, Ki-Mathira, Ki-Muranga, Ki-Ndia &amp; Gĩ-Gichugu                                | `kik`    | 183               | 571                      | 754         |
| **Luo (Dholuo)** | Nyandwat, Milambo                                                                          | `luo`    | 195               | 528                      | 723         |
| **Somali**       | Maxatire, Mogadishu                                                                        | `som`    | 118               | 884                      | 1,002       |
| **Kalenjin**     | Nandi &amp; Kipsigis                                                                       | `kln`    | 122               | 399                      | 521         |
| **Maasai**       | Kimasaai &amp; Kisamburu                                                                   | `mas`    | 51                | 454                      | 505         |

## Data Repositories &amp; Download Instructions

The competition data is hosted across separate foundational repositories on Hugging Face. You can access and explore the source datasets using the following references:

### 1. Training Dataset Links

- **Swahili:** [DigitalUmuganda/Afrivoice\_Swahili](https://huggingface.co/datasets/DigitalUmuganda/Afrivoice_Swahili)
- **Kikuyu, Luo, Somali (Maxatire), Maasai, and Kalenjin:** [Anv-Ke](https://huggingface.co/Anv-ke)
- **Somali (Mogadishu):** [DigitalUmuganda/Afrivoice](https://huggingface.co/datasets/DigitalUmuganda/Afrivoice) *(Note: Filtered under the `Somali/*` path within this repository)*

### 2. Test Dataset Link

- **Evaluation Test Set:** [DigitalUmuganda/anv\_test\_data\_nt](https://www.kaggle.com/datasets/digitalumuganda/anv-test-data-nt)

Splits are speaker-disjoint (train 85 % / dev 5 % / dev_test 5 % / test 5 %).
Sources used: [`Anv-ke`](https://huggingface.co/Anv-ke) (kik/luo/kln/mas/som),
[`DigitalUmuganda/Afrivoice_Swahili`](https://huggingface.co/datasets/DigitalUmuganda/Afrivoice_Swahili),
`DigitalUmuganda/Afrivoice` (Somali Mogadishu); test set
`digitalumuganda/anv-test-data-nt`.

**Citation:** Wanzare et al., 2026 — *AfriVoices-KE: A Multilingual Speech
Dataset for Kenyan Languages* (LREC SIGUL 2026), arXiv:2604.08448.

# Part B: Additional training data (this solution)

All additions are public, free, and reasonably available per the competition
rules; every source passed the same intake pipeline (text screening with
dev-transcript excision → two-instrument agreement gate: MMS forced-alignment
score × independent model-CER judge, thresholds set per-source from fresh
percentiles, ten-clip ear audits → ECAPA-TDNN speaker verification →
6 h/speaker caps → cross-origin dedupe → 30s ceiling). Full exclusion
ledgers ship in this repository under **"ledgers"**.

### Audio

| Language | Source | License | Raw | Admitted | Notes |
|---|---|---|---:|---:|---|
| Dholuo | Common Voice 26.0 | CC0 | 110.4 h | 87.4 h | validated + `other` tiers (measured near-equal quality) |
| Dholuo | OpenBible (audio Bible) | CC BY-SA | 87 h | 6.0 h | single narrator (ECAPA-verified), 6 h cap, book-stratified |
| Dholuo | Thiomi-5k | CC-BY | 10.8 h | 10.8 h | |
| Dholuo | WaxalNLP | CC-BY-SA | 8.3 h | 3.9 h | truncated export band excluded |
| Kikuyu | OpenBible | CC BY-SA | 86.1 h | 11.5 h | two narrators (ECAPA-verified), 6 h each |
| Kikuyu | Thiomi-5k | CC-BY | 10.8 h | 10.8 h | |
| Kikuyu | WaxalNLP | CC-BY-SA | 8.9 h | 3.8 h | one defective voice (KIKF1) dropped wholesale |

### Language-model text (KenLM shallow fusion; not acoustic training)

| Language | Corpus | License | Use |
|---|---|---|---|
| all six | training-split transcripts of Part A | CC BY 4.0 | 5-gram corpora (som/luo/kik: transcripts only) |
| Kalenjin | Mbogho et al. Kalenjin corpus | CC-BY-4.0 | added to LM corpus; **all sentences overlapping the competition dev set were excised from the shipped LM** (see TRANSPARENCY_NOTE.md) |
| Maasai | MADLAD-400 (mas, clean split) | CC-BY-4.0 | added to LM corpus |

### Explicitly NOT used

Kencorpus audio/text beyond the organisers' release, DhoNam, Mbogho Dholuo
field audio (downloaded but not gated in time), any scraped or non-public
data, any test-derived material. Provenance checks (prompt-text overlap
between every external source and the competition train/dev sets) returned
zero hits; the scripts and outputs are in **ledges**.
