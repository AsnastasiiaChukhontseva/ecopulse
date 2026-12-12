"""Загрузчики данных из открытых источников.

Каждый модуль отделяет сетевой запрос (``fetch_*``) от разбора ответа
(``parse_*``), чтобы разбор можно было проверить тестами без интернета.
"""

import requests

# Единый User-Agent без персональных данных: некоторые API просят представляться.
HTTP_HEADERS = {"User-Agent": "ecopulse-prototype/0.1"}
TIMEOUT_S = 60


def http_get(url: str, **kwargs) -> requests.Response:
    """GET с таймаутом и проверкой статуса."""
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT_S, **kwargs)
    resp.raise_for_status()
    return resp


def download_file(url: str, dst, chunk_mb: int = 4) -> None:
    """Скачать большой файл потоком, не держа его целиком в памяти.

    Файл сначала пишется во временный ``*.part`` и переименовывается только
    после успешного завершения, чтобы оборванная загрузка не выглядела готовой.
    """
    from pathlib import Path

    dst = Path(dst)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT_S, stream=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                f.write(chunk)
    tmp.replace(dst)
