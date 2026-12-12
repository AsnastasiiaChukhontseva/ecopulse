"""Командная строка ЭкоПульса.

Примеры::

    ecopulse fetch                   # загрузить все источники
    ecopulse fetch weather fires     # только погоду и термоточки
    ecopulse analyze                 # все шаги анализа (нужны пакеты из [ml])
    ecopulse analyze timeseries      # только аномалии во временных рядах
    ecopulse alerts                  # применить правила и разослать оповещения
    ecopulse run                     # всё по порядку
    ecopulse status                  # сколько данных в базе
    ecopulse eval-landcover --n 500  # точность модели EuroSAT на тестовой выборке
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

from . import pipeline
from .config import load_settings
from .storage import Storage


def _run_steps(steps: dict, names: list[str], settings, db) -> bool:
    """Выполнить выбранные шаги; ошибка одного шага не останавливает остальные."""
    ok = True
    for name in names or list(steps):
        if name not in steps:
            print(f"✗ неизвестный шаг «{name}». Доступны: {', '.join(steps)}")
            ok = False
            continue
        t0 = time.time()
        try:
            print(f"✓ {steps[name](settings, db)}  [{time.time() - t0:.0f} с]")
        except ImportError as exc:
            print(f'✗ {name}: не установлен пакет ({exc.name}). Выполните: pip install -e ".[ml]"')
            ok = False
        except Exception as exc:  # показываем причину и идём дальше
            print(f"✗ {name}: {exc}")
            traceback.print_exc(limit=1)
            ok = False
    return ok


def cmd_status(db: Storage) -> None:
    tables = [r[0] for r in db.con.execute("SHOW TABLES").fetchall()]
    for t in sorted(tables):
        print(f"  {t:<22} {db.count(t):>8}")


def cmd_eval_landcover(n: int) -> None:
    """Проверить модель EuroSAT на n случайных кадрах тестовой выборки с Hugging Face."""
    from datasets import load_dataset

    from .models.landcover import LandCoverClassifier

    ds = load_dataset("blanchon/EuroSAT_RGB", split="test").shuffle(seed=0).select(range(n))
    names = ds.features["label"].names
    clf = LandCoverClassifier()
    preds = clf.predict([x.convert("RGB") for x in ds["image"]])

    # Названия классов в датасете и в конфиге модели пишутся по-разному:
    # «Annual Crop» / «AnnualCrop», «Industrial Buildings» / «Industrial»,
    # «Sea or Lake» / «SeaLake». Приводим оба к одному виду: убираем служебные
    # слова, пробелы и регистр.
    def norm(s: str) -> str:
        words = [w for w in s.lower().split() if w not in {"buildings", "or"}]
        return "".join(words)

    correct = sum(norm(p) == norm(names[y]) for (p, _), y in zip(preds, ds["label"], strict=True))
    print(f"Точность на {n} кадрах EuroSAT (test): {correct / n:.1%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ecopulse", description="ЭкоПульс — мониторинг экосистемы"
    )
    parser.add_argument("--config", help="путь к config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="загрузить данные из источников")
    p.add_argument("sources", nargs="*", help=", ".join(pipeline.FETCH_STEPS))
    p = sub.add_parser("analyze", help="запустить анализ")
    p.add_argument("steps", nargs="*", help=", ".join(pipeline.ANALYZE_STEPS))
    sub.add_parser("alerts", help="применить правила и разослать оповещения")
    sub.add_parser("run", help="fetch + analyze + alerts")
    sub.add_parser("status", help="показать объём данных в базе")
    p = sub.add_parser("eval-landcover", help="точность модели EuroSAT")
    p.add_argument("--n", type=int, default=500)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    if args.command == "eval-landcover":
        cmd_eval_landcover(args.n)
        return 0

    with Storage(settings.db_path) as db:
        if args.command == "fetch":
            ok = _run_steps(pipeline.FETCH_STEPS, args.sources, settings, db)
        elif args.command == "analyze":
            ok = _run_steps(pipeline.ANALYZE_STEPS, args.steps, settings, db)
        elif args.command == "alerts":
            print(pipeline.run_alerts(settings, db))
            ok = True
        elif args.command == "run":
            ok = _run_steps(pipeline.FETCH_STEPS, [], settings, db)
            ok &= _run_steps(pipeline.ANALYZE_STEPS, [], settings, db)
            print(pipeline.run_alerts(settings, db))
        else:
            cmd_status(db)
            ok = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
