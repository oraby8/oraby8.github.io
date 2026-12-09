---
layout: post
title: "Which Open Base LLM Compresses Arabic Best? A Fair Test of 44 Models on MSA, Egyptian, Gulf and Levantine"
date: 2026-12-09T12:00:00+00:00
author: Ahmed Samir Oraby
categories:
  - llm
  - nlp
tags: [ArabicNLP, NLP, LLM, Benchmark, Dialects, Tokenization, Research]
excerpt: "Which open base model compresses Arabic best? I scored 44 base models from 270M to 70B on MSA, Egyptian, Gulf and Levantine with bits per byte, holding content fixed to measure the real dialect penalty."
---

In my [last post](https://oraby8.github.io/llm/nlp/2026/11/13/which-open-llm-speaks-egyptian-saudi-gulf-arabic.html) I tested 21 open models on Egyptian, Saudi and Gulf Arabic, and Gemma-4-31B came out on top. That test mixed base and chat models, and most of its dialect text (web and speech transcripts) had no MSA counterpart, so it couldn't say how much of each score came from the dialect and how much from the text itself.

This time I wanted a stricter version of the same question: **if you hold the content fixed, how many extra bits does a model pay for dialect instead of MSA, and which open base models pay the least?**

So I built **Arabic BPBench**: 44 open-weight base models, four varieties (MSA, Egyptian, Gulf, Levantine), and bits per byte as the only score.

## TL;DR

- **Three models tie for first place:** Jais-family 30B, Gemma 4 31B and Jais-3 32B. They are 0.013 bits per byte apart, inside the confidence intervals. Gemma 4 31B is at the top again, this time sharing the spot with two Arabic-centric models.
- **Arabic data beats parameters.** Jais-3 3.7B beats K2 Horizon 32B, AceGPT-v2 70B and every Qwen model up to 36B on dialect text.
- **Dialects always cost extra bits.** Every one of the 44 models compresses each dialect worse than the MSA translation of the same text, by 0.06 to 0.38 bits per byte.
- **FLORES+ "Gulf" is nearly MSA.** 31% of its Najdi sentences are identical to the MSA ones.
- **Natural MSA is suspiciously easy** for every model, which points to training-data overlap.

## What "fair" means here

**One metric: bits per byte (BPB).** Give a model a document, sum its negative log-likelihood over every token, and divide by the number of UTF-8 bytes. Lower is better. Dividing by bytes, not tokens, means a model with a large Arabic vocabulary and one that splits Arabic into byte fragments are scored on the same scale. There's no prompt, no answer extraction and no few-shot format, just text.

**Base models only.** Instruction tuning changes what a model's probabilities mean, so chat models are out. That rules out ALLaM, Fanar-2, Jais 2, Kimi K3, GLM-5.2 and Qwen3.5-397B, which have no released base checkpoint. Every model is pinned to an exact Hugging Face commit and scored at its released precision, never quantized.

**The same first-token rule for everyone.** In my last post I found that the start token can double a model's score. Here, models with a BOS token get it; models without one get a fixed `"\n"` prefix that is never scored.

**Two test sets, about 9 MB of text:**

| subset | contents | why |
|---|---|---|
| A: parallel (5,791 docs) | FLORES+, Dial2MSA and UFAL: the same content in MSA and in a dialect | compare varieties on identical meaning |
| B: natural (3,016 docs) | MSA: Wikipedia, SANAD news, FineWeb-2. Dialects: Arabic Online Commentary, DART, Shami | real text as people write it |

The text is only NFC-normalized: diacritics, tatweel and alef variants stay as written. Long documents use a sliding window that scores every token exactly once. Each score has a 95% bootstrap confidence interval over documents.

**Two implementations.** Scoring runs on vLLM. A plain transformers implementation serves as the reference, and the two agree within 0.06% BPB.

The models: Jais-3 and its parent K2 Horizon at five matched sizes, the 2023–24 Jais models, AceGPT (v1, v1.5, v2), Fanar-1, Qwen3, Qwen3.5, Gemma 3 and Gemma 4, from 270M to 70B parameters.

## 1. Three models tie at the top

![Leaderboard: bits per byte on natural Egyptian, Gulf and Levantine text](/assets/arabic-bpbench/1_leaderboard.png)

Two of the top three are Arabic-centric (Jais-3 and the 2024 Jais-family model), and one is a general multilingual model (Gemma 4). Gemma 4 31B also has the smallest dialect penalty of all 44 models (section 3), which fits the last post, where it won all three dialects.

The more telling result is further down. Jais-3 3.7B, with 5B parameters, beats K2 Horizon 32B and AceGPT-v2 70B. The largest Qwen models land behind Jais-3 0.9B.

**Lesson:** for Arabic dialects, the training data matters more than the parameter count.

## 2. What Arabic continued pretraining buys: Jais-3 vs K2 Horizon

Jais-3 is K2 Horizon with further pretraining on Arabic, released at the same sizes. That makes it a rare controlled experiment: same architecture, same tokenizer, one extra training stage. Jais-3 wins all 40 size × variety × subset comparisons, and no confidence interval overlaps.

![Jais-3 gain over K2 Horizon by model size](/assets/arabic-bpbench/2_jais3_vs_k2.png)

Two patterns hold at every size:

- **The gain shrinks as models grow,** from about 0.23 bits per byte at 0.9B to about 0.08 at 32B. Larger base models already handle Arabic better.
- **The gain is always larger on dialects than on MSA:** 1.1–1.3× at 0.9B and 1.7–2.1× at 32B.

At the small end the effect is dramatic: Jais-3 0.9B is about as good as K2 Horizon 7B, an 8× size saving. The MoE version (MoVA 36B-A4B) activates about 4B parameters per token, comes within 0.02 bits per byte of the dense 32B, and scored text 2.2× faster.

**Lesson:** Arabic continued pretraining helps most where the base model is weakest: at small sizes and on dialects.

## 3. Dialects always cost extra bits

To measure a dialect penalty, hold the content fixed. Subset A has the same sentence in a dialect and in MSA, so I compare each dialect document with its own MSA translation.

![Pair-matched dialect gap per model](/assets/arabic-bpbench/3_dialect_gap.png)

The gap is positive for every model and every dialect, from +0.06 to +0.38 bits per byte. It shrinks with size in every family, but even the best models pay about 0.07 for Egyptian and 0.16 for Levantine. Egyptian is the cheapest dialect for almost every model above 1B. My guess is that it's the most written dialect online.

**A trap I fell into first.** My first version compared each variety's *pooled* score across subset A. It suggested that some large models compressed Egyptian *better* than MSA. That was an artifact: the MSA side of subset A comes 61% from Dial2MSA, while Egyptian is half FLORES. The pooled numbers compared different text, not different varieties. Matching documents pair by pair made the effect disappear.

**Lesson:** if you compare varieties, match the content. Pooled scores over mixed sources can show a gap that isn't there, or hide one that is.

## 4. FLORES+ "Gulf" is nearly MSA

In the last post I noted that translated FLORES benchmarks hide the dialect gap. This time I found a concrete reason for Gulf.

FLORES+ `ars_Arab` (Najdi) is the usual stand-in for Gulf Arabic. In my results, every model, from 270M to 70B, paid the same tiny Gulf penalty on FLORES: +0.010 to +0.015. A number that doesn't move with model quality is a red flag, so I compared the texts directly:

| FLORES+ split | identical to the MSA sentence | mean character similarity to MSA |
|---|---:|---:|
| `ars_Arab` (Najdi / Gulf) | **31%** | **0.98** |
| `arz_Arab` (Egyptian) | 0% | 0.74 |
| `apc_Arab` (Levantine, north and south) | 0% | 0.70 |

The same sentence in three splits. The Najdi version swaps a couple of words; the Egyptian one is rewritten:

> **MSA:** لا يؤكد الأمر فحسب أن بعض من الديناصورات على أقل تقدير كانت ذات ريش
>
> **Najdi:** ما يؤكد هذا الشيء فحسب أن بعض من الديناصورات على أقل تقدير كانت ذات ريش
>
> **Egyptian:** الأمر مبيأكدش بس أن بعض الديناصورات على أقل تقدير كانت عندها ريش

So in this benchmark, Gulf conclusions rest on the Dial2MSA pairs and on natural Gulf text, not on FLORES.

**Lesson:** if you use FLORES `ars_Arab` as your Gulf test set, you are mostly measuring MSA.

## 5. Natural MSA is suspiciously easy

On subset B, every model scores MSA (Wikipedia, SANAD news, FineWeb-2) at 0.39–0.78 bits per byte, roughly half its score on dialect text. Document length doesn't explain it: at matched lengths, MSA is still about 2.5× cheaper than the dialects, and much cheaper than the translated MSA in subset A.

The likely explanation is training-data overlap. Wikipedia and public news are almost certainly in these models' pretraining data, and FineWeb-2 is itself a pretraining corpus. Encyclopedic and news writing is also formulaic, and I can't separate the two effects.

**Lesson:** treat scores on Wikipedia-like MSA as an upper bound, not as a fair comparison with dialect text.

## 6. Size, MoE and tokenizers

**Arabic data beats parameters.** On natural dialect text, Jais-3 3.7B needs 8–12B parameters of Gemma to match, and about 35B of its own K2 Horizon parent. No Qwen model up to 36B gets there. Within each family, BPB falls roughly in a straight line with log size, but the gaps between families are larger than anything size buys inside a family.

**MoE models land in between.** Gemma 4 26B-A4B activates about 4B parameters per token and scores 1.067, much better than the dense Gemma 4 E4B (1.140) and close to the dense 31B (1.043).

**Tokenizers change the cost, not the score.** I covered this in detail in [How Much Does Arabic Cost?](https://oraby8.github.io/llm/nlp/2026/11/10/how-much-does-arabic-cost-llm-tokenizers.html). Here is the same picture for these 44 models:

![Tokens per byte by tokenizer](/assets/arabic-bpbench/4_tokens_per_byte.png)

AceGPT v1 inherits Llama-2's vocabulary, which has few Arabic tokens, and uses 3.4× as many tokens as Jais-3 for the same text, with no BPB advantage in return. Token efficiency also doesn't predict quality: Gemma and Qwen3.5 have almost identical tokens per byte, yet at equal size Gemma is 0.25 bits per byte better on dialect text.

**Lesson:** a good Arabic tokenizer makes a model cheaper to run, but it doesn't make the model better at Arabic. The training data does that.

## What We Learned

1. Three open base models tie for the best Arabic compression: Jais-family 30B, Gemma 4 31B and Jais-3 32B.
2. Arabic continued pretraining gives the biggest gains at small sizes and on dialects. Jais-3 0.9B matches K2 Horizon 7B.
3. Every model pays a dialect penalty when the content is held fixed. For most models Egyptian is the cheapest and Levantine the most expensive.
4. Pooled comparisons across varieties mislead when the sources differ. Match the content.
5. FLORES+ Najdi is nearly MSA and shouldn't be used as a Gulf test set on its own.
6. Natural MSA from Wikipedia, news and web crawls is too easy to compare fairly with dialects.

## Open Questions

- How much of the dialect penalty is spelling (alef, yaa, taa marbuta, diacritics) rather than vocabulary and grammar? A normalized-text run would answer that. My [DialectNorm](https://oraby8.github.io/nlp/2026/10/21/dialectnorm-spelling-normalization-12-arabic-dialects.html) model might help build it.
- Where do the frontier MoE models land? Jais-3 375B, K2 Horizon 375B and DeepSeek-V4-Flash need more than 290 GB of GPU memory, more than my 4× L40S, and I don't quantize.
- Nine older Jais checkpoints are gated on Hugging Face and aren't scored yet.
- Does low BPB on dialects translate into better dialect generation? Compression measures prediction, not instruction following.

<!-- TODO: add the repo link once it is public, e.g. 👉 Code and results: https://github.com/oraby8/<repo> -->

If you work on Arabic dialects or have dialect data with MSA translations, I'd love to hear from you.

**Tags:** #ArabicNLP #NLP #LLM #Benchmark #Dialects #Tokenization #Research
