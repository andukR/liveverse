#!/usr/bin/env python3
"""Small Holyrics local API client.

Holyrics API format:
POST http://host:port/api/MethodName?token=TOKEN
Content-Type: application/json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8091
DEFAULT_TIMEOUT = 5.0


@dataclass(frozen=True)
class HolyricsConfig:
    host: str
    port: int
    token: str
    timeout: float = DEFAULT_TIMEOUT

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class HolyricsAPIError(RuntimeError):
    pass


def parse_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return value


def load_env_file(path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            values[key] = parse_env_value(value)
    return values


def load_config(env_path: Path = DEFAULT_ENV_PATH) -> HolyricsConfig:
    file_env = load_env_file(env_path)

    def setting(name: str, default: str = "") -> str:
        return os.environ.get(name) or file_env.get(name) or default

    host = setting("HOLYRICS_HOST", DEFAULT_HOST)
    port_raw = setting("HOLYRICS_API_PORT", str(DEFAULT_PORT))
    token = setting("HOLYRICS_TOKEN")
    timeout_raw = setting("HOLYRICS_TIMEOUT", str(DEFAULT_TIMEOUT))

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise HolyricsAPIError(f"HOLYRICS_API_PORT must be an integer, got {port_raw!r}") from exc

    try:
        timeout = float(timeout_raw)
    except ValueError as exc:
        raise HolyricsAPIError(f"HOLYRICS_TIMEOUT must be a number, got {timeout_raw!r}") from exc

    return HolyricsConfig(host=host, port=port, token=token, timeout=timeout)


def call_api(method: str, body: dict[str, Any] | None = None, config: HolyricsConfig | None = None) -> dict[str, Any]:
    config = config or load_config()
    if not config.token:
        raise HolyricsAPIError("HOLYRICS_TOKEN is missing. Add it to .env or export it in the shell.")

    url = f"{config.base_url}/api/{method}?{urlencode({'token': config.token})}"
    data = json.dumps(body or {}, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=config.timeout) as response:
            response_text = response.read().decode("utf-8", errors="replace")
            status = response.status
            headers = dict(response.headers.items())
    except HTTPError as exc:
        response_text = exc.read().decode("utf-8", errors="replace")
        raise HolyricsAPIError(f"HTTP {exc.code}: {response_text}") from exc
    except URLError as exc:
        raise HolyricsAPIError(f"Cannot reach {config.base_url}: {exc.reason}") from exc

    parsed: Any
    try:
        parsed = json.loads(response_text) if response_text.strip() else {}
    except json.JSONDecodeError:
        parsed = {"raw": response_text}

    return {
        "ok": 200 <= status < 300 and response_payload_is_ok(parsed),
        "status": status,
        "url": f"{config.base_url}/api/{method}",
        "headers": headers,
        "response": parsed,
        "raw": response_text,
    }


def response_payload_is_ok(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return True

    api_map = payload.get("map")
    if isinstance(api_map, dict) and str(api_map.get("key_ok")).lower() == "false":
        return False

    if payload.get("status") == "error":
        return False

    nested = payload.get("response")
    if isinstance(nested, dict) and nested.get("status") == "error":
        return False

    return True


def print_result(result: dict[str, Any]) -> None:
    printable = {
        "ok": result["ok"],
        "status": result["status"],
        "url": result["url"],
        "response": result["response"],
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2))


def probe(config: HolyricsConfig | None = None) -> dict[str, Any]:
    result = call_api("GetAPIServerInfo", {}, config=config)
    print_result(result)
    return result


def set_alert(text: str, show: bool = True, config: HolyricsConfig | None = None) -> dict[str, Any]:
    result = call_api("SetAlert", {"text": text, "show": show}, config=config)
    print_result(result)
    return result


def get_bible_versions(config: HolyricsConfig | None = None) -> dict[str, Any]:
    result = call_api("GetBibleVersions", {}, config=config)
    print_result(result)
    return result


def get_current_presentation(config: HolyricsConfig | None = None) -> dict[str, Any]:
    result = call_api("GetCurrentPresentation", {}, config=config)
    print_result(result)
    return result


def get_backgrounds(kind: str | None = None, config: HolyricsConfig | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if kind:
        body["type"] = kind
    result = call_api("GetBackgrounds", body, config=config)
    print_result(result)
    return result


def get_current_theme(config: HolyricsConfig | None = None) -> dict[str, Any]:
    result = call_api("GetCurrentTheme", {}, config=config)
    print_result(result)
    return result


def show_quick_presentation(
    text: str,
    theme_name: str | None = None,
    config: HolyricsConfig | None = None,
) -> dict[str, Any]:
    slide: dict[str, Any] = {"text": text}
    if theme_name:
        slide["theme"] = {"name": theme_name}
    body: dict[str, Any] = {"slides": [slide]}
    result = call_api("ShowQuickPresentation", body, config=config)
    print_result(result)
    return result


def show_verse(
    references: str,
    version: str | None = None,
    quick_presentation: bool = False,
    config: HolyricsConfig | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"references": references}
    if version:
        body["version"] = version
    if quick_presentation:
        body["quick_presentation"] = True
    result = call_api("ShowVerse", body, config=config)
    print_result(result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Holyrics local API client.")
    parser.add_argument("--probe", action="store_true", help="POST GetAPIServerInfo and print the result.")
    parser.add_argument("--alert", help="Show a Holyrics alert with this text.")
    parser.add_argument("--hide-alert", action="store_true", help="Send SetAlert with show=false.")
    parser.add_argument("--quick-text", help="Show text through ShowQuickPresentation.")
    parser.add_argument("--theme", help="Optional Holyrics theme name for ShowQuickPresentation.")
    parser.add_argument("--verse", help="Show a Bible verse through ShowVerse, for example 'John 3:16'.")
    parser.add_argument("--version", help="Optional Bible version for ShowVerse, for example 'en_kjv'.")
    parser.add_argument(
        "--verse-quick",
        action="store_true",
        help="Use ShowVerse quick_presentation=true.",
    )
    parser.add_argument("--bible-versions", action="store_true", help="POST GetBibleVersions and print the result.")
    parser.add_argument(
        "--current-presentation",
        action="store_true",
        help="POST GetCurrentPresentation and print the result.",
    )
    parser.add_argument(
        "--backgrounds",
        choices=["theme", "my_image", "image", "my_video", "video", "all"],
        help="POST GetBackgrounds. Use 'theme' to list themes for HOLYRICS_THEME.",
    )
    parser.add_argument("--current-theme", action="store_true", help="POST GetCurrentTheme and print the result.")
    parser.add_argument("--env", default=str(DEFAULT_ENV_PATH), help="Path to .env file.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(Path(args.env))

    try:
        if args.probe:
            result = probe(config)
            return 0 if result["ok"] else 1
        if args.alert is not None:
            result = set_alert(args.alert, show=not args.hide_alert, config=config)
            return 0 if result["ok"] else 1
        if args.quick_text is not None:
            result = show_quick_presentation(args.quick_text, theme_name=args.theme, config=config)
            return 0 if result["ok"] else 1
        if args.verse is not None:
            result = show_verse(
                args.verse,
                version=args.version,
                quick_presentation=args.verse_quick,
                config=config,
            )
            return 0 if result["ok"] else 1
        if args.bible_versions:
            result = get_bible_versions(config)
            return 0 if result["ok"] else 1
        if args.current_presentation:
            result = get_current_presentation(config)
            return 0 if result["ok"] else 1
        if args.backgrounds:
            result = get_backgrounds(None if args.backgrounds == "all" else args.backgrounds, config)
            return 0 if result["ok"] else 1
        if args.current_theme:
            result = get_current_theme(config)
            return 0 if result["ok"] else 1
    except HolyricsAPIError as exc:
        print(f"Holyrics API error: {exc}", file=sys.stderr)
        return 1

    print(
        'Nothing to do. Use --probe, --alert "Тест", --quick-text "Текст", or --verse "John 3:16".',
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
