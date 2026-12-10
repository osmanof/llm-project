# Контрольная оценка — статья №50

Hua et al. Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs.
EMNLP 2025, pp. 19889–19899. Статья №50 из списка преподавателя, сохранённого
в ссылке project.pdf. Запись списка включена в provenance.json.

Источник https://aclanthology.org/2025.emnlp-main.1006/.
PDF https://aclanthology.org/2025.emnlp-main.1006.pdf. CC BY 4.0 согласно
https://aclanthology.org/faq/copyright/.

Имеющийся articles/50.pdf скопирован побайтово. В прошлых baseline/agent
журналах записаны статьи 5, 40 и 43, а также их варианты форматирования.
Для контроля выбрана более короткая из двух имеющихся неиспользованных
статей №49 и №50, по доступности полного текста и численных таблиц.
Модельные предсказания для выбора этой статьи не использовались.

## Содержимое

- paper.pdf и paper.json — полный текст 11 страниц, включая приложения,
  ссылки, пять таблиц и подписи к рисункам; 63 блока со стабильными bid.
- inputs.jsonl — шесть реальных авторских claims с точными source_location.
- claims_for_review.md — источники, цитаты, таблицы и bid для ручной проверки.
- version.json — зафиксированный код, промпты, параметры и контрольные суммы
  существующих данных. provenance.json — источник, покрытие и ограничения.
- baseline_raw.jsonl, agent_raw.jsonl и logs/ — отдельные результаты и журналы.
- execution.jsonl — фактически измеренное время выполнения каждого метода.

page в JSON — страница PDF; печатная страница равна page + 19888.
Весь извлечённый pypdf 6.21.4 текст сохранён после Unicode NFKC и удаления
номера страницы. Таблицы не обрезались. Векторная геометрия графиков и
высоты столбцов не превращались в выдуманные числа. Они доступны в PDF;
JSON сохраняет извлечённые текстовые метки и полные подписи. Основные
численные таблицы визуально сверены с PDF.

## Условия эксперимента

Модель deepseek/deepseek-v4.1-flash-1017, temperature=0, max_tokens=16384,
только Relace, provider fallback отключён. У агента сохранены исходные
hybrid retrieval, Claim Analysis, Self-check, максимум два дополнительных
раунда, top_blocks=20, max_evidence_bytes=60000. Baseline получает весь JSON.
Объём контекста методов различается вследствие исходной архитектуры.
Код и промпты не менялись после выбора статьи.

run_experiment.py вызывает исходные run.py, run_llm_labeling и run_agent.
Он перенаправляет журналы в этот каталог, проверяет фактическую модель и
провайдера и вводит внешний резерв расходов $0.50. Эти изменения относятся
только к исполнению эксперимента. Эталон не читается. Результаты не
показываются человеку до его самостоятельной разметки.

Для разрешённого нового запуска или продолжения незавершённых claims

    python data/control/run_experiment.py --env-file /path/to/local/.env

Можно вместо --env-file задать OPENROUTER_API_KEY в окружении. Сам ключ
сюда не копируется. Полностью завершённые методы повторно не вызываются.

## Проверки и метрики

    python scripts/validate.py --kind paper --path data/control/paper.json
    python scripts/validate.py --kind input --path data/control/inputs.jsonl
    python scripts/validate.py --kind prediction --path data/control/baseline_raw.jsonl --inputs data/control/inputs.jsonl
    python scripts/validate.py --kind prediction --path data/control/agent_raw.jsonl --inputs data/control/inputs.jsonl

Человек самостоятельно определяет verdict, supporting_eids и rationale,
другой участник независимо сверяет результат по оригиналу. Записываются
реальные ID и фактическое время. Эталон и проверки не генерируются моделью.
Для итоговой разметки используется исходная схема student_annotation,
method=final, статус agreed/resolved, независимые annotator/reviewer.

После получения реальных final_annotations.jsonl и reviews.jsonl

    python data/control/evaluate.py --gold data/control/final_annotations.jsonl --reviews data/control/reviews.jsonl

evaluate.py использует существующий scripts/score.py и исходные схемы.
Сохраняются Accuracy, Macro-F1, Evidence P/R/F1, метрики по классам и статье,
стоимость и время API. Без реального проверенного эталона метрики качества
не рассчитываются. После его получения дополняется reports/report.md.
