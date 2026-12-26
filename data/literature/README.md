# Literature for the explanations

Texts in this folder are what the language models may cite when they explain a predicted
interaction (`python -m moeddi.explain`, `scripts/run_explain.sh`; code:
`src/moeddi/explain/literature.py`).

| File | How it is read |
|---|---|
| `*.txt`, `*.md` | plain text; the file name is the source; split into passages of about 120 words |
| `*.jsonl` | one JSON object per line: `{"text": "...", "source": "...", "title": "..."}` (only `text` is needed) |

PDF files are not read: save them as text first. Sub-folders are fine. Passages are found by
shared words (BM25) with the two drug names and the predicted interaction, so a text helps
when it names the drugs or the effect in the same words (English).

Only this README is kept in git: the texts themselves stay on your machines (they may be
under copyright). With `MOEDDI_DATA_DIR` set, the folder is `$MOEDDI_DATA_DIR/literature`.
