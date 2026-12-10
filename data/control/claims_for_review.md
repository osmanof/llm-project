# Контрольная статья №50 — ручная разметка

Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs

Полный JSON — paper.json. PDF — paper.pdf. page в JSON — страница PDF; печатная страница равна page + 19888. Статья №50 из списка преподавателя.

Выбери verdict, supporting_eids и rationale самостоятельно, затем передай независимому проверяющему. Укажи реальные ID и время. Предсказания моделей не включены в этот документ.

## control50_01

On ARC-Challenge, Gemma-2.0 has a standard deviation of 0.28 under heuristic evaluation versus 0.005 with LLM-as-a-Judge.

Section 3.2, PDF page 4 / printed page 19892; Figure 2 and accompanying text

## control50_02

On ARC-Challenge, average Spearman rank correlation among the four open-source models rises from 0.30 under heuristic evaluation to 0.92 with LLM-as-a-Judge.

Section 3.2, PDF page 4 / printed page 19892; Table 1, PDF page 3 / printed page 19891

## control50_03

On NarrativeQA, the correlation rises from 0.40 under heuristic evaluation to 0.87 with LLM-as-a-Judge.

Section 3.2, PDF page 4 / printed page 19892; Table 1, PDF page 3 / printed page 19891

## control50_04

On ARC-Challenge, the standard deviation across prompts and ranking correlation remain consistent regardless of whether GPT or Gemini is used as the judge.

Section 3.3, PDF pages 4–5 / printed pages 19892–19893; Table 2

## control50_05

Human-annotated answer correctness shows consistently high agreement, with Fleiss’ kappa over 0.6 across the six benchmarks.

Section 4 Observation 1, PDF page 5 / printed page 19893; Table 3

## control50_06

On the combined human-annotated set, 73% of questions have identical answer-correctness judgments across all 12 prompt templates.

Section 4, PDF page 5 / printed page 19893; Table 3 Combined row and definition of Perfect Agreement

## Оригинальные фрагменты и все численные таблицы

### b016 — Table 1 (PDF 3)

```text
Dataset  ̄ρHeuristic  ̄ρLLM
ARC-Challenge* 0.3036 0.9546 (0.9187)
OpenbookQA* 0.4212 0.9386 (0.7360)
GPQA Diamond* 0.1542 0.8960 (0.5048)
NarrativeQA† 0.5927 0.8662
MATH 0.9593 0.9647
SimpleQA – 0.8121
```

### b017 — Table 1 caption (PDF 3)

```text
Table 1: Average Spearman rank correlation ( ̄ρ) across
prompt templates using heuristic vs. LLM-as-a-Judge.
Results use all 7 models unless noted: * heuristic uses
only 4 open-source models (parentheses show LLM-as-
a-Judge restricted to the same 4 models); † NarrativeQA
uses LLaMA-3.1 and 3 proprietary models due to con-
text limits; “–” indicates heuristic not applicable.
```

### b018 — 3.2 Heuristic Evaluation Exaggerates Prompt Sensitivity of LLMs (PDF 3)

```text
3.2 Heuristic Evaluation Exaggerates Prompt
Sensitivity of LLMs
When comparing the performance of the model un-
der heuristic evaluation and LLM-as-a-Judge, we
find that the heuristic methods exhibit significantly
greater sensitivity to prompt variation (Figure 2).
On ARC-Challenge, all open-source models except
```

### b020 — Figure 2 (PDF 4)

```text
Figure 2: The mean and standard deviation of performance across different prompt templates. For all 6 datasets, we
show the statistics for all pairs of evaluation methods and models, excluding the cases when the model’s context
length is not enough for the task or when the heuristic evaluation method is not available. The standard deviation
of the LLM-as-a-Judge method is always low. For NarrativeQA, the absence of results for Mistral and Qwen is
primarily due to the long-context requirement of this dataset.
```

### b021 — 3.2 Heuristic Evaluation Exaggerates Prompt Sensitivity of LLMs (PDF 4)

```text
Qwen-2 show much higher standard deviations un-
der heuristics. For instance, Gemma-2.0 yields a
deviation of 0.28, versus just 0.005 with LLM-as-
a-Judge. Its accuracy range spans 0.25–0.90 under
heuristics, compared to only 0.17 with LLM-as-
a-Judge. Additionally, mean accuracy improves
under LLM-as-a-Judge, suggesting heuristic meth-
ods often miss valid answers due to overly rigid
extraction rules.
```

### b022 — 3.2 Ranking consistency (PDF 4)

```text
Beyond variance in accuracy, we also assess
ranking consistency across prompts (Section 2.3).
On ARC-Challenge, the average Spearman rank
correlation across prompts among open-source
models increases from 0.30 (heuristics) to 0.92
(LLM-as-a-Judge), and further to 0.95 when pro-
prietary models are included. On NarrativeQA,
the correlation rises from 0.40 (heuristics) to 0.87
(LLM-as-a-Judge). These findings suggest that
prompt sensitivity observed in prior work is largely
an artifact of heuristic evaluation, not an inherent
flaw of LLMs.
```

### b025 — 3.3 Consistency across LLM judges (PDF 4)

```text
3.3 Consistency of LLM-as-a-Judge
Evaluation Across LLM Judges
To further examine whether evaluation outcomes
vary significantly when using different LLMs as
judges, we conducted an additional analysis on the
ARC-Challenge dataset with GPT-4o-mini as the
judge. As shown in Table 2, both the standard de-
viation across different prompts and the ranking
correlation remain consistent regardless of whether
GPT or Gemini is used as the judge. This suggests
that LLM-as-a-Judge evaluations are robust across
different LLMs, reinforcing our main argument that
```

### b026 — Table 2 (PDF 5)

```text
Model GPT Judge Gemini Judge
Llama-3.1 0.8276 ± 0.0094 0.8257 ± 0.0102
Mistral 0.8349 ± 0.0105 0.8349 ± 0.0107
Qwen2 0.8590 ± 0.0063 0.8592 ± 0.0059
Gemma-2 0.9027 ± 0.0048 0.9027 ± 0.0046
Gemini 0.9590 ± 0.0050 0.9512 ± 0.0200
GPT-4.1 0.9617 ± 0.0037 0.9626 ± 0.0054
GPT-4o 0.9371 ± 0.0050 0.9360 ± 0.0069
Rank Correlation 0.9621 0.9546
```

### b027 — Table 2 caption (PDF 5)

```text
Table 2: Accuracy scores (Mean ± Std) across prompts
in ARC-Challenge with different LLM judges. Re-
sults show high consistency between GPT and Gemini
judges.
```

### b028 — 3.3 Consistency across LLM judges continued (PDF 5)

```text
prompt sensitivity is largely a byproduct of heuris-
tic evaluation rather than true model instability.
```

### b030 — 4 Observation 1 (PDF 5)

```text
Observation 1 Human-annotated results show
consistently high agreement on the answer correct-
ness (Table 3), with a high Fleiss’κ over 0.6 (Fleiss,
1971). This provides strong evidence that the an-
swer correctness does not vary substantially across
different prompt templates.
```

### b031 — 4 Observation 2 (PDF 5)

```text
Observation 2 The rate of perfect agreement is
also notably high (Table 3). We define perfect
agreement as cases where the answer correctness
is identical across all prompt templates for a given
question. This further reinforces our conclusion
that prompt templates have minimal impact on the
answer correctness.
```

### b032 — Table 3 (PDF 5)

```text
Dataset Agreement Perfect Agreement
Arc-Challenge 0.7654 86%
OpenbookQA 0.7250 80%
GPQA-Diamond 0.6708 52%
NarrativeQA 0.7258 66%
MATH 0.7859 68%
SimpleQA 0.7881 88%
Combined 0.8132 73%
```

### b033 — Table 3 caption (PDF 5)

```text
Table 3: Correctness of answers shows minimal varia-
tion across prompt templates, based on human annota-
tions. “Agreement” is measured by Fleiss’ κ (Fleiss,
1971) across 12 prompt templates (higher is better).
“Perfect Agreement” is defined as cases where all 12
prompt templates yield the same correctness judgment
for a given question. We report the percentage of ques-
tions with perfect agreement.
```

### b058 — Table 4 (PDF 11)

```text
Dataset Human-Human Human-LLM
Arc-Challenge 0.9856 0.9785
OpenbookQA 0.9919 1.0000
GPQA-Diamond 0.9083 0.9778
NarrativeQA 0.6870 0.6699
MATH 0.8943 0.8563
SimpleQA 0.7812 0.9849
Combined 0.9010 0.9247
```

### b059 — Table 4 caption (PDF 11)

```text
Table 4: Human annotation results show strong consis-
tency across annotators. After majority voting, they also
align closely with LLM-as-a-Judge evaluations. We
report Fleiss’ κ (Fleiss, 1971) for agreement among
three human annotators (Human–Human) and Cohen’s
κ (Cohen, 1960) for agreement between majority-voted
human annotations and LLM-as-a-Judge results (Hu-
man–LLM).
```

### b060 — Table 5 (PDF 11)

```text
Llama-2 Mistral
Heuristic Mean 0.3706 0.6125
Heuristic Std 0.1413 0.0389
LLM-as-a-Judge Mean 0.5587 0.6291
LLM-as-a-Judge Std 0.0182 0.0098
```

### b061 — Table 5 caption (PDF 11)

```text
Table 5: Accuracy scores (Mean and Std) across para-
phrased prompts for older LLMs.
```
