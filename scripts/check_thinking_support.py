import argparse
import json
import sys
import urllib.error
import urllib.request


def _get_json(url: str, payload: dict | None = None, timeout: int = 10) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_model(base_url: str, model: str) -> str:
    try:
        info = _get_json(f"{base_url}/api/show", {"name": model})
    except urllib.error.HTTPError as exc:
        return f"{model}: thinking unknown (HTTP {exc.code} from /api/show)"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return f"{model}: thinking unknown (unreachable: {exc})"
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return f"{model}: thinking unknown (bad response: {exc})"

    capabilities = info.get("capabilities")
    if isinstance(capabilities, list) and capabilities and "thinking" in capabilities:
        return f"{model}: thinking supported"
    return f"{model}: thinking not supported"


def list_models(base_url: str) -> list[str]:
    data = _get_json(f"{base_url}/api/tags")
    return [m["name"] for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]


def main() -> int:
    parser = argparse.ArgumentParser(description="Report whether Ollama models support thinking mode.")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("models", nargs="*", help="Model names (default: all models from /api/tags)")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    models = args.models
    if not models:
        try:
            models = list_models(base_url)
        except Exception as exc:
            print(f"unknown models (GET /api/tags failed: {exc})", file=sys.stderr)
            return 1
        if not models:
            print("no models found via /api/tags", file=sys.stderr)
            return 1

    lines = [check_model(base_url, model) for model in models]
    for line in lines:
        print(line)
    return 0 if any("thinking unknown" not in line for line in lines) else 1


if __name__ == "__main__":
    sys.exit(main())
