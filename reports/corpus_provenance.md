# A-01: Kaggle datasets visited in 2024

The author's Kaggle history shows these pages were visited in 2024, before
`data/raw/cyberbullying.csv` was committed (9a83cbe, 2024-08-08).

- https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
- https://www.kaggle.com/datasets/gbiamgaurav/cyberbullying-detection
- https://www.kaggle.com/datasets/soorajtomar/cyberbullying-tweets
- https://www.kaggle.com/datasets/shauryapanpalia/cyberbullying-classification

## Findings (2026-11-24)

Method: every row of `data/raw/cyberbullying.csv` (81,417 rows) was matched by
whitespace-collapsed text against the downloaded source files.

| Source file | Rows in source | Raw rows matched |
|---|---|---|
| andrewmvd `cyberbullying_tweets.csv` | 47,692 | 49,671 (33,186 only there, 13 shared with soorajtomar) |
| soorajtomar `CyberBullying Comments Dataset.csv` | 11,100 | 17,207 not in andrewmvd (of the 17,201 only there: 13,795 same label, 3,406 different label) |
| gbiamgaurav `twitter_*_parsed_dataset.csv` (Waseem) | 16,851 | 2,787 not already in andrewmvd |
| shauryapanpalia `cyberbullying_tweets.csv` | 18,148 | 8 (6 shared with soorajtomar, 2 only there) |

Disjoint attribution: 49,671 + 17,207 + 2,787 + 2 + 11,750 = 81,417.
| gbiamgaurav `kaggle_parsed_dataset.csv`, `youtube_parsed_dataset.csv` | 8,799 / 3,464 | 0 |
| No source found | | 11,750 (0 = 9,274, 1 = 2,476) |

- Rows explained by these sources: 69,667 of 81,417 (85.6%).
- The unmatched rows look like Formspring questions and answers and tweets from 2017 onward.
- soorajtomar contributes more raw rows than it has, and 3,406 of them carry a different label. This suggests the real source is a larger corpus that contains the soorajtomar texts.

Notebooks reviewed (Code tab):

- shauryapanpalia: 0 notebooks of its own. It only appears in `vinayakpatkar/notebookdef06e0e9c`.
- `vinayakpatkar/notebookdef06e0e9c` (2024) merges 7 datasets, but its run failed and it has no output.
- gbiamgaurav: 2 notebooks from 2023, each using a single dataset.
- andrewmvd: 168 notebooks, 14 of them from 2024 combining datasets.
  - `diepreyecd/bullying-bert-classifier` outputs only BERT logs.
  - Others not reviewed yet: `ishanmangotra25/ml-practicals`, `mohammadahmadi66/nlp-notebook-bully-detection-in-tweets`, `vipinresearch/cyberbullying-vipin`, `hamedbamba/cyberbulling-detection-with-bert`.

Inputs of the vinayakpatkar notebook, downloaded and checked against the 11,750 unmatched rows (8,936 unique texts):

| Source file | Unmatched rows found | All raw rows found |
|---|---|---|
| `momo12341234/cyberbully-detection-dataset` `cb_multi_labeled_balanced.csv` (99,990 rows) | 0 | 8,778, all already explained |
| `moneyshot495/siber-zorbalk` (Turkish corpus) | 0 | 0 |
| `saniyatlamim007/cyber-bulling-large-dataset` `Cyber_Bullying.csv` | 17 | 65 |

The 11,750 unmatched rows still have no identified source.

## Second search: versions, notebooks and archive.org (2026-11-24)

Earliest repo evidence: the first notebook (commit e0e3184, 2024-04-30) already reads `data/cyberbullying.csv`. The download therefore happened on or before 2024-04-30.

Version history of the four datasets visited in 2024 (Kaggle public API):

| Dataset | Versions | Content available in April 2024 |
|---|---|---|
| andrewmvd/cyberbullying-classification | 1 (2022-01-17) | same as today |
| gbiamgaurav/cyberbullying-detection | 1 (2023-07-12) | same as today |
| soorajtomar/cyberbullying-tweets | 1 (2023-08-22) | same as today |
| shauryapanpalia/cyberbullying-classification | 3 (v3 2023-02-20) | v3, same as today. v1 and v2 return 404. |

None of the four matched the raw CSV in April 2024 either.

Notebooks reviewed that combine several datasets, created or updated in 2023 or early 2024:

- `stpeteishii/cyberbullying-tweets-torch-deberta`: inputs are Python packages, and the output is model weights.
- `phillie/detecting-hatespeech`: inputs are andrewmvd, saurabhshahane and `phillie/all-files`. The file `output_all_data.csv` (v4, 2024-01-12) has 14,490 rows. It is a small sample of the Elsafoury and andrewmvd corpora and matches 0 of the 11,750 unmatched rows.
- `diepreyecd/bullying-bert-classifier` and `vinayakpatkar/notebookdef06e0e9c`: no CSV output.

archive.org CDX scan of every `kaggle.com/datasets/` URL containing "cyberbull":

- The scan covered 44 index pages and found 82 distinct URLs.
- The only real dataset that no longer exists is `vpacheco/cyberbullying-classification`. It returns 403 today, and archive.org already recorded a 404 on 2024-11-22, so its content cannot be recovered.
- The other 404 entries are truncated links to datasets that still exist.

Conclusion so far: the 11,750 unmatched rows are mostly Formspring-style questions and answers (62% start with a space). soorajtomar uses the same format and appears to be a balanced subset of a larger Formspring-based corpus. That corpus has not been located.

## Third search: Formspring candidates (2026-11-24)

| Source file | Unmatched rows found | All raw rows found |
|---|---|---|
| `syedabbasraza/suspicious-communication-on-social-platforms` (20,001 rows, columns `comments`, `tagging`, 2021) | 7,543 | 24,763 |
| `ppujari/formspring-csv` (12,901 rows) | 4,156 | 6,042, all also present in syedabbasraza |
| `saifulislam7/cyberbullying-and-harassment-detection-using-ml` | 1 | 47 |

75.01% of the soorajtomar texts are contained in syedabbasraza, so soorajtomar is a balanced subset of it.

Disjoint attribution with sources applied in order (andrewmvd, syedabbasraza, Waseem, Formspring, soorajtomar, shauryapanpalia):

| Source | Raw rows |
|---|---|
| andrewmvd | 49,671 |
| syedabbasraza | 24,750 |
| Waseem via gbiamgaurav | 2,787 |
| soorajtomar only | 2 |
| No source found | 4,207 |
| Total | 81,417 |

Rows explained: 77,210 of 81,417 (94.8%).

Of the 24,750 rows attributed to syedabbasraza, 21,371 carry the same label as the source and 3,379 carry a different one.

The 4,207 rows still unmatched are tweets, some from 2017 or later.

## Evidence that the corpus is a compilation (2026-11-24)

- Sources appear in contiguous blocks. Rows 0 to about 44,600 are andrewmvd. After them come a block of 2,055 unmatched tweets, a mixed region of syedabbasraza, soorajtomar and Waseem (rows about 46,700 to 80,000), and a final block of 1,305 unmatched tweets.
- 11,309 rows are exact duplicates. 6,020 of them are texts present in both soorajtomar and syedabbasraza, which is consistent with concatenating two overlapping datasets.
- Labels from sources with different schemes (six text categories, `tagging`, `oh_label`) were mapped to 0/1 under andrewmvd's column names, and 3,379 of them were flipped.
- No merge code exists in the repository history. The commit that added the file (9a83cbe, 2024-08-08) reads "Data scrapped from Internet (not mine)".

## References the author consulted in 2024 (checked 2026-11-24)

None of them identifies the corpus:

- TFM Racca (Universidad Europea): uses andrewmvd with 6 classes.
- TFM UPV: Formspring and Kaggle in general.
- AGRANDA-08 (49 JAIIO): YouTube comments in Spanish.
- Hugging Face model JonatanGk/roberta-base-bne-finetuned-cyberbullying-spanish: no dataset declared.
- somosnlp/nlp-de-cero-a-cien, IntelLabs/nlp-architect, info-lab.org.ar, bullyingsinfronteras blog, argentina.gob.ar datasets: no dataset links.

## A-01 closure

Agreed wording for the thesis (APA 7, no percentage, no claim that the author merged the sources):

> Se utilizó un corpus de 81.417 mensajes en inglés, compilado a partir de conjuntos de datos públicos de Kaggle y descargado antes del 30 de abril de 2024 (SHA-256 a32acca3bd959c69ab93d3e15d0eda78280f04c285d234965ac27cd9ec905940). Su origen se verificó por coincidencia textual con cuatro fuentes públicas, a partir de las cuales se reconstruyó su composición. La primera es el conjunto de Larxel (2022), basado en el corpus de Wang et al. (2020). Las otras son los conjuntos de Zaidi (2021) y Tomar (2023) y los tweets anotados por Waseem y Hovy (2016) en la versión distribuida por Elsafoury (2020) y Bhattacharya (2023).

References (APA 7). Authors and dates come from the Kaggle API, articles from Crossref and the Mendeley record from DataCite. Order them alphabetically in the reference list during the APA pass:

- Bhattacharya, G. (2023). *Cyberbullying detection* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/gbiamgaurav/cyberbullying-detection
- Elsafoury, F. (2020). *Cyberbullying datasets* [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/jf4pzyvnpj.1
- Larxel. (2022). *Cyberbullying classification* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
- Tomar, S. (2023). *Cyberbullying tweets* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/soorajtomar/cyberbullying-tweets
- Wang, J., Fu, K., & Lu, C.-T. (2020). SOSNet: A graph convolutional network approach to fine-grained cyberbullying detection. En *2020 IEEE International Conference on Big Data (Big Data)* (pp. 1699–1708). IEEE. https://doi.org/10.1109/BigData50022.2020.9378065
- Waseem, Z., & Hovy, D. (2016). Hateful symbols or hateful people? Predictive features for hate speech detection on Twitter. En *Proceedings of the NAACL Student Research Workshop* (pp. 88–93). Association for Computational Linguistics. https://doi.org/10.18653/v1/N16-2013
- Zaidi, S. A. R. (2021). *Suspicious communication on social platforms* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/syedabbasraza/suspicious-communication-on-social-platforms

Corrections to existing entries in the thesis:

- "andrewmvd. (2020)" becomes "Larxel. (2022)". Kaggle lists version 1 on 2022-01-17 and the author as Larxel. The resource type goes in brackets.
- The Wang et al. (2020) entry gains its DOI.
- Paragraph 242 calls andrewmvd a binarized re-upload. It has six classes, and the A-01 wording above replaces that claim.

The exact attribution (94.8%, 4,207 rows without source) stays in this report as supporting evidence.

## P-01: labeling criteria and label consistency (2026-11-25)

How each source was labeled, as stated by its authors:

- Larxel (2022), from Wang et al. (2020): six classes (age, ethnicity, gender, religion, other_cyberbullying, not_cyberbullying). The SOSNet abstract says the balanced data came from a semi-supervised Dynamic Query Expansion process over Twitter. It reports no annotators or agreement.
- Zaidi (2021): tweets and Facebook group comments, tagged by hand after scraping based on suspicious words. "Suspicious" covers racism, discrimination, abusive language and threats. Source: the Kaggle data card, which gives no annotator count or agreement.
- Tomar (2023): a balanced mix of "mean" and normal tweets merged from other Kaggle datasets. 75% of its texts are in Zaidi.
- Waseem and Hovy (2016): the authors annotated 16,914 tweets as racist, sexist or neither, and an outside annotator reviewed the labels. Agreement is κ = 0.84 (p. 89).

`scripts/audit_label_consistency.py` attributes each raw row to one source and checks its label against the binarized labels of its text there. Output in `audit_label_consistency.json`:

| Source | Rows attributed | Label differs from source |
|---|---|---|
| Larxel | 49,671 | 1,026 |
| Zaidi | 24,750 | 3,379 |
| Waseem | 2,787 | 21 |

The thesis states this without numbers, in line with the A-01 decision not to quantify provenance.
