# Mated-DS821-News-and-market-sentiment-analytics-exam-
DS821 exam: distilling LLM sentiment labels into small models for financial news headlines
# Distilling LLM Sentiment into Small Models for Financial News Headlines

DS821 exam project (SDU, December 2026), Mariami Tedoshvili.

Can an LLM (Claude Haiku 5.5) label financial news headlines well enough to train a small, fast model? I compare Claude, FinBERT, Qwen2.5-1.5B-Instruct, Naive Bayes and DistilBERT on 281 hand-labelled headlines, on speed and cost, and on how well each predicts next-day abnormal returns.

## Notebooks (run in this order)
1. 01_cleaning.ipynb: cleans the news, keeps the top 50 companies 2014 to 2020 (54,276 headlines) and draws the hand-labelled test set (281).
2. 02_finbert.ipynb: FinBERT on the test set and on all headlines.
3. 03_llm.ipynb: Qwen and Claude label the test set; Claude labels 5,000 training headlines.
4. 04_naive_bayes.ipynb: Naive Bayes trained on the Claude labels.
5. 05_returns.ipynb: next-day abnormal returns, IC per quarter, COVID 2019 vs 2020.
6. 06_distilbert.ipynb: DistilBERT fine-tuned on the Claude labels.

## Data
Not included in this repo. Download FNSPID (Dong, Fan and Peng 2024): Stock_news/All_external.csv and Stock_price/full_history. Put them in a folder called Data/. The data is licensed CC BY-NC 4.0 (non-commercial use).

## Packages
Python 3.13, pandas, numpy, scikit-learn, scipy, transformers, torch, anthropic, matplotlib.

The Claude notebook needs your own Anthropic API key (it asks for it when run; no key is stored here).
