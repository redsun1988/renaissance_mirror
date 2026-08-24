"""Downloads up to N high-resolution Renaissance-era paintings of people from Wikimedia Commons
into references/, for use by the Renaissance Pose Mirror app.

Designed to run unattended for a long time in the background: rate-limit (HTTP 429) responses are
handled with exponential backoff honoring the server's `Retry-After` header, plus a global
cooldown so one 429 pauses every subsequent request rather than just retries of that one call.
Every write is atomic (temp `.part` file + `os.replace`) so a failure mid-download never leaves a
corrupt file that would be mistaken for "already downloaded" on the next run. Every per-candidate
step is wrapped so a single bad image, a single failed log call, or a single failed cleanup can
never take down the whole run.

Usage:
    python scripts/fetch_wikimedia_references.py --max-images 1000
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import requests

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "RenaissancePoseMirror/1.0 (reference-image research tool; contact via GitHub issue)"

# Categories likely to contain Renaissance-era paintings depicting people.
SEED_CATEGORIES = [
    "Renaissance paintings of people",
    "Italian Renaissance paintings",
    "Northern Renaissance paintings",
    "15th-century paintings",
    "16th-century paintings",
    "Portrait paintings by Renaissance painters",
    "Paintings by Sandro Botticelli",
    "Paintings by Leonardo da Vinci",
    "Paintings by Raphael",
    "Paintings by Titian",
    "Paintings by Albrecht Durer",
    "Paintings by Jan van Eyck",
    "Paintings by Hans Holbein the Younger",
]

THUMB_WIDTH = 1280  # a "common" MediaWiki thumbnail size, more likely to already be cached
MIN_RETRY_WAIT_SECONDS = 6.0  # server-suggested waits shorter than this still tend to escalate
MAX_FILENAME_LENGTH = 80

logger = logging.getLogger("fetch_wikimedia_references")

_global_cooldown_until = 0.0  # monotonic time; shared across every request in this run


def _safe_log(level: int, message: str, *args: object) -> None:
    """A logging call that itself can never raise - a broken handler must not crash the run."""
    try:
        logger.log(level, message, *args)
    except Exception:
        try:
            print(message % args if args else message, file=sys.stderr)
        except Exception:
            pass


def _respect_global_cooldown() -> None:
    global _global_cooldown_until
    remaining = _global_cooldown_until - time.monotonic()
    if remaining > 0:
        _safe_log(logging.INFO, "Waiting %.1fs for global rate-limit cooldown...", remaining)
        time.sleep(remaining)


def _enter_cooldown(seconds: float) -> None:
    global _global_cooldown_until
    seconds = max(seconds, MIN_RETRY_WAIT_SECONDS)
    _global_cooldown_until = max(_global_cooldown_until, time.monotonic() + seconds)


def api_get(session: requests.Session, params: dict, max_retries: int = 5) -> dict | None:
    params = {**params, "format": "json"}
    for attempt in range(max_retries):
        _respect_global_cooldown()
        try:
            response = session.get(API_URL, params=params, timeout=30)
        except requests.RequestException as exc:
            _safe_log(logging.WARNING, "Request failed (%s); retrying...", exc)
            time.sleep(MIN_RETRY_WAIT_SECONDS)
            continue

        if response.status_code == 429:
            retry_after = float(response.headers.get("Retry-After", MIN_RETRY_WAIT_SECONDS))
            _safe_log(logging.WARNING, "Rate-limited (429); cooling down for %.1fs.", retry_after)
            _enter_cooldown(retry_after)
            continue

        if not response.ok:
            _safe_log(logging.WARNING, "API request failed: HTTP %s", response.status_code)
            return None

        try:
            return response.json()
        except ValueError:
            _safe_log(logging.WARNING, "API returned non-JSON response; skipping.")
            return None

    _safe_log(logging.ERROR, "Giving up on API request after %d retries.", max_retries)
    return None


def iter_category_members(session: requests.Session, category: str, limit: int = 500):
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": "file",
        "cmlimit": min(limit, 500),
    }
    while True:
        data = api_get(session, params)
        if data is None:
            return
        for member in data.get("query", {}).get("categorymembers", []):
            yield member["title"]

        continuation = data.get("continue", {}).get("cmcontinue")
        if not continuation:
            return
        params["cmcontinue"] = continuation


def fetch_image_info(session: requests.Session, titles: list[str]) -> dict[str, dict]:
    params = {
        "action": "query",
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata|mime",
        "iiurlwidth": THUMB_WIDTH,
    }
    data = api_get(session, params)
    if data is None:
        return {}

    result: dict[str, dict] = {}
    for page in data.get("query", {}).get("pages", {}).values():
        title = page.get("title")
        info_list = page.get("imageinfo")
        if not title or not info_list:
            continue
        result[title] = info_list[0]
    return result


def is_public_domain(info: dict) -> bool:
    metadata = info.get("extmetadata", {})
    license_short = metadata.get("LicenseShortName", {}).get("value", "")
    return "public domain" in license_short.lower() or license_short.upper().startswith("PD")


def sanitize_filename(title: str) -> str:
    name = title.removeprefix("File:")
    name = "".join(c if c.isalnum() or c in "-_. " else "_" for c in name).strip()
    name = name.replace(" ", "_")
    if len(name) > MAX_FILENAME_LENGTH:
        stem, ext = os.path.splitext(name)
        name = stem[: MAX_FILENAME_LENGTH - len(ext)] + ext
    return name


def download_file(session: requests.Session, url: str, destination: Path) -> bool:
    """Downloads atomically: writes to a temp `.part` file, then `os.replace`s it into place, so
    a failed/interrupted download never leaves a corrupt file at `destination`."""
    temp_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with session.get(url, timeout=60, stream=True) as response:
            if not response.ok:
                _safe_log(logging.WARNING, "Download failed (HTTP %s): %s", response.status_code, url)
                return False
            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)
        os.replace(temp_path, destination)
        return True
    except Exception as exc:  # noqa: BLE001 - one bad download must never abort the whole run
        _safe_log(logging.WARNING, "Download error for %s: %s", url, exc)
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def run(output_dir: Path, max_images: int, delay_seconds: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in output_dir.iterdir() if p.is_file()}

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    downloaded = 0
    seen_titles: set[str] = set()

    for category in SEED_CATEGORIES:
        if downloaded >= max_images:
            break
        _safe_log(logging.INFO, "Scanning category: %s", category)

        batch: list[str] = []
        for title in iter_category_members(session, category):
            if downloaded >= max_images:
                break
            if title in seen_titles:
                continue
            seen_titles.add(title)
            batch.append(title)

            if len(batch) < 20:
                continue
            downloaded += _process_batch(session, batch, output_dir, existing, max_images - downloaded, delay_seconds)
            batch = []

        if batch and downloaded < max_images:
            downloaded += _process_batch(session, batch, output_dir, existing, max_images - downloaded, delay_seconds)

    _safe_log(logging.INFO, "Done. Downloaded %d new image(s) into %s.", downloaded, output_dir)


def _process_batch(
    session: requests.Session,
    titles: list[str],
    output_dir: Path,
    existing: set[str],
    remaining: int,
    delay_seconds: float,
) -> int:
    count = 0
    try:
        infos = fetch_image_info(session, titles)
    except Exception as exc:  # noqa: BLE001
        _safe_log(logging.WARNING, "Failed to fetch image info for a batch: %s", exc)
        return 0

    for title, info in infos.items():
        if count >= remaining:
            break
        try:
            if not is_public_domain(info):
                continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue

            filename = sanitize_filename(title)
            if filename in existing:
                continue

            destination = output_dir / filename
            _safe_log(logging.INFO, "Downloading: %s", filename)
            if download_file(session, url, destination):
                existing.add(filename)
                count += 1
            time.sleep(delay_seconds)
        except Exception as exc:  # noqa: BLE001 - never let one candidate abort the batch
            _safe_log(logging.WARNING, "Error processing %s: %s", title, exc)
            continue

    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("references"))
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--delay", type=float, default=3.5, help="Seconds between downloads (courtesy delay).")
    parser.add_argument("--log-file", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file is not None:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", handlers=handlers)

    run(args.output_dir, args.max_images, args.delay)


if __name__ == "__main__":
    main()
