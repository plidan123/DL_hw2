# ДЗ 3 — Mantis

Готовый отчёт: [REPORT.md](REPORT.md). Выполненный ноутбук с таблицами и графиками: [Mantis_HW3.ipynb](Mantis_HW3.ipynb). Полный код эксперимента: [experiment.py](experiment.py).

```bash
python3 -m pip install -r hw3_mantis/requirements.txt
python3 hw3_mantis/experiment.py --device mps --seeds 42 43 44
```

Первый запуск скачивает официальный чекпойнт MantisV2 с Hugging Face. На компьютере без Apple MPS укажите `--device cpu`. Файл корпуса в `data/` включён; папки других домашних работ не требуются.
