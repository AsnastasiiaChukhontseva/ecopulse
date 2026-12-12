"""Отправка уведомлений: Telegram-бот или консоль.

Чтобы получать оповещения в Telegram:

1. Создайте бота через @BotFather и получите токен.
2. Напишите боту любое сообщение, затем узнайте свой chat_id
   (например, через https://api.telegram.org/bot<токен>/getUpdates).
3. Пропишите ``TELEGRAM_BOT_TOKEN`` и ``TELEGRAM_CHAT_ID`` в ``.env``.

Без этих переменных сообщения печатаются в консоль.
"""

from __future__ import annotations

import pandas as pd
import requests

from . import LEVELS

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
ICONS = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}


def format_event(e) -> str:
    """Текст сообщения: уровень, заголовок, подробности, ссылка на карту."""
    lines = [
        f"{ICONS.get(e.level, '')} {LEVELS.get(e.level, e.level).upper()}: {e.title}",
        str(e.details),
        f"Время: {pd.Timestamp(e.ts):%Y-%m-%d %H:%M}",
    ]
    if pd.notna(e.lat) and pd.notna(e.lon):
        lines.append(
            f"Карта: https://www.openstreetmap.org/?mlat={e.lat:.5f}&mlon={e.lon:.5f}#map=13/{e.lat:.5f}/{e.lon:.5f}"
        )
    return "\n".join(lines)


def send_telegram(token: str, chat_id: str, text: str) -> None:
    resp = requests.post(
        TELEGRAM_URL.format(token=token), data={"chat_id": chat_id, "text": text}, timeout=30
    )
    resp.raise_for_status()


def dispatch(events: pd.DataFrame, token: str | None, chat_id: str | None) -> list[str]:
    """Отправить события и вернуть список ``event_id``, которые ушли успешно."""
    sent = []
    for e in events.itertuples():
        text = format_event(e)
        if token and chat_id:
            try:
                send_telegram(token, chat_id, text)
            except requests.RequestException as exc:
                print(f"  Telegram не принял событие {e.event_id}: {exc}")
                continue
        else:
            print("\n" + text)
        sent.append(e.event_id)
    return sent
