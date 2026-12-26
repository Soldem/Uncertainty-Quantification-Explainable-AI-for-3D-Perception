# Код эксперимента (repro)

Код, которым получены результаты раздела «Эксперименты» статьи
(UQ + XAI + нечёткое дерево решений на синтетических данных).

## Состав

- `journal_experiment.py` — основной скрипт: генерирует M=1000 синтетических
  объектов (2 класса, 4 признака), обучает RandomForest, снимает точность
  при шуме теста 5/10/15/20 %, стабильность (индекс Жаккара по топ-3
  признакам) и скорость объяснений LIME/SHAP; FDT объясняется аналитически.
- `analyze_fdt.py` — диагностика/анализ нечёткого дерева решений.
- `make_journal_charts.py` — строит `graph_time.png` и `graph_stability.png`
  из `journal_results.json`.
- `journal_results.json` — сохранённый результат запуска (метрики).

## Запуск

```bash
pip install numpy scikit-learn matplotlib
python journal_experiment.py        # ~2–3 мин, пишет journal_results.json
python make_journal_charts.py       # перерисовывает графики статьи
```

Используется фиксированное зерно генератора (RNG_SEED = 2026), поэтому
результат запуска воспроизводим.
