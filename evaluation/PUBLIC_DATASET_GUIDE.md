# Public dataset evaluation

## Run (on your laptop, on the major-development branch)
1. Copy this `evaluation` folder into the project root. Keep your existing 207-case files in it.
2. Activate your virtual environment.
3. `python evaluation/public_dataset_eval.py --method minilm`
4. `python evaluation/public_dataset_eval.py --method tfidf`

## Baseline already run (TF-IDF keyword matching, NOT your system)
336 unique cases, 7 diseases, 8 candidate documents
Top-1 36.31% | Top-3 67.86% | MRR 0.568 | keyword rules flagged 30 cases as EMERGENCY

## Text for the paper (use after step 3; fill the blanks)

### Evaluation datasets
Two datasets were used. First, a custom synthetic set of 207 test cases, generated in Python
from symptom templates, was used to evaluate symptom extraction across typical, overlapping,
vague, Hinglish, noisy, emergency and out-of-scope inputs. Second, the publicly available
Symptom2Disease dataset (Barman, Kaggle) was used to evaluate disease-level retrieval.
It contains 1,200 English symptom descriptions covering 24 diseases. Seven of these diseases
are in our knowledge base (asthma, common cold, dengue, malaria, migraine, pneumonia and
typhoid); influenza is absent. After selecting these seven and removing duplicate texts,
336 cases remained. Each description was used as a query against the knowledge base using
all-MiniLM-L6-v2 embeddings and ChromaDB, without specialty filtering. Chunks were ranked by
similarity and collapsed to one rank per disease.

### Results
| Method | Top-1 | Top-3 | MRR |
|---|---|---|---|
| TF-IDF baseline | 36.31% | 67.86% | 0.568 |
| all-MiniLM-L6-v2 + ChromaDB | ____ | ____ | ____ |

### Limitations
The collection procedure of the public dataset is not documented, so it should not be regarded
as clinical patient data. It has no symptom-level or urgency labels, so symptom extraction and
triage could not be scored on it. The evaluation measures retrieval only, not the LLM-generated
answer, and does not establish clinical accuracy.

### Reference
N. R. Barman, "Symptom2Disease," Kaggle dataset.
https://www.kaggle.com/datasets/niyarrbarman/symptom2disease (check year and licence on the page).

## Message for your guide
Ma'am, along with my 207 synthetic test cases, I have added an evaluation on the publicly
available Symptom2Disease dataset from Kaggle. It covers 7 of my 8 diseases (336 unique cases
after removing duplicates). I use it to test disease retrieval, and I keep the synthetic set for
testing symptom extraction and special cases such as Hinglish and emergencies.
