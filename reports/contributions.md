# Вклад участников

Команда: Осман (`osman`), Саид (`said`), Кирилл (`kirill`).

## Осман

- Подготовка статьи CUB (`5`), шести claims `5_01`–`5_05`, `5_07`, разметки и обоснований: `data/papers/5.json`, `data/submission/inputs.jsonl`, `data/submission/manual.jsonl`.
- Независимая проверка шести утверждений Кирилла и обсуждение утверждений Саида: `data/submission/reviews.jsonl`, `data/submission/final_annotations.jsonl`.
- Проверка 12 ответов моделей: исправлен один вердикт baseline, подтверждены все шесть вердиктов агента, уточнены доказательства и обоснования. Первоначальная разметка — 75 мин, проверка — 42 мин.
- Основной агент, baseline, retrieval, verification, self-check, запуск экспериментов и расчёт метрик: `src/agent.py`, `src/baseline.py`, `run.py`, `scripts/score.py`, `tests/test_agent.py`, `tests/test_score.py`.
- Организация экспериментов на устойчивость и проверка нейтрального форматирования статей: `data/robustness/manifest.jsonl`.
- Организация контрольного эксперимента на статье №50 и проверка разметки: `data/control/`.
- Подготовка аналитического отчёта: `reports/report.md`.

## Саид

- Подготовка статьи An Empirical Study of Realized GNN Expressiveness (`43`), шести claims `43_01`–`43_06` и разметки: `data/papers/43.json`, `data/submission/inputs.jsonl`, `data/submission/manual.jsonl`.
- Независимая проверка шести утверждений Османа: `data/submission/reviews.jsonl`, `data/submission/final_annotations.jsonl`.
- Проверка 12 ответов моделей: исправлены три вердикта baseline и один вердикт агента, уточнены доказательства и обоснования.
- Проверка смысловой эквивалентности восьми перефразирований: `data/robustness/manifest.jsonl`. Первоначальная разметка — 52 мин, проверка моделей и перефразирований — 51 мин.
- Независимая проверка контрольных утверждений — 28 мин.
- Технический компонент: проверка комплектности данных и интеграционные тесты — `scripts/check_submission.py`, `tests/test_submission.py`.

## Кирилл

- Подготовка статьи CPTC (`40`), шести claims `40_01`–`40_06` и разметки: `data/papers/40.json`, `data/submission/inputs.jsonl`, `data/submission/manual.jsonl`.
- Независимая проверка шести утверждений Саида — 38 мин: `data/submission/reviews.jsonl`, `data/submission/final_annotations.jsonl`.
- Проверка 12 ответов моделей: исправлены два вердикта baseline и один вердикт агента, уточнены доказательства и обоснования. Первоначальная разметка — 50 мин, проверка baseline — 30 мин, агента — 23 мин.
- Независимая проверка контрольных утверждений — 24 мин.
- Технический компонент: валидация форматов данных, проверка идентификаторов доказательств и соответствующие тесты — `src/validation.py`, `scripts/validate.py`, `tests/test_validation.py`.