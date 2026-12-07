"""Ask a provider which models your own key can actually call.

Model ids drift, and this project has already been bitten by it: the registry
carried `llama-3.3-70b-versatile` on Groq long after Groq's deprecation page
started pointing at a replacement. A benchmark that discovers this mid-pass
wastes the pass. So: before enabling a registered model, ask the provider.

    python framework/list_models.py                 # every provider with a key set
    python framework/list_models.py --provider groq

It reads the same gitignored .env the runner reads, sends the key only to the
provider it belongs to, and never prints a key or any part of one. Providers
are taken from config/models.yaml, so adding a model there is enough to make
it checkable here - there is no second list to maintain.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework.runner import load_env, load_config          # noqa: E402
from framework.providers import USER_AGENT                  # noqa: E402

TIMEOUT_S = 30


def providers_from_config():
    """Every distinct OpenAI-compatible endpoint the registry names.

    Keyed by a short label taken from the key's env var, so GROQ_API_KEY
    becomes "groq". The Gemini and Ollama adapters are skipped: Gemini's
    listing endpoint has a different shape, and Ollama is local and answers
    `ollama list`.
    """
    config = load_config()
    found = {}
    for spec in config.get("models") or []:
        if spec.get("adapter") not in ("openai", "openai_compatible"):
            continue
        env = spec.get("api_key_env")
        base = spec.get("base_url")
        if not env or not base:
            continue
        label = env.replace("_API_KEY", "").lower()
        entry = found.setdefault(label, {"env": env, "base_url": base, "registered": []})
        entry["registered"].append((spec.get("model_id"), bool(spec.get("enabled"))))
    return found


def fetch(base_url, key):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": "Bearer " + key,
                 "Accept": "application/json",
                 # see providers.USER_AGENT - urllib's default is Cloudflare-blocked
                 "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def ids_of(payload):
    rows = payload.get("data") if isinstance(payload, dict) else payload
    out = []
    for row in rows or []:
        if isinstance(row, dict) and row.get("id"):
            out.append(row["id"])
        elif isinstance(row, str):
            out.append(row)
    return sorted(out)


def report(label, info):
    key = os.environ.get(info["env"], "")
    registered = {mid for mid, _ in info["registered"] if mid}
    print("%s  (%s)" % (label, info["base_url"]))
    if not key:
        print("    %s is not set - skipped" % info["env"])
        print()
        return None

    try:
        available = ids_of(fetch(info["base_url"], key))
    except urllib.error.HTTPError as err:
        # 401 means the key is wrong; 402 means the account cannot call the
        # API at all, which is what a Mistral free-mode key does.
        hint = {401: "key rejected", 403: "key not permitted",
                402: "payment required - this plan cannot call the API",
                404: "no /models endpoint here"}.get(err.code, "")
        print("    HTTP %s%s" % (err.code, " - " + hint if hint else ""))
        print()
        return None
    except Exception as err:                                  # noqa: BLE001
        print("    could not reach it: %s" % err)
        print()
        return None

    print("    %d model(s) your key can call" % len(available))
    missing = sorted(registered - set(available))
    if missing:
        print("    REGISTERED HERE BUT NOT AVAILABLE TO YOU:")
        for mid in missing:
            print("      %s   <- fix or remove this entry" % mid)
    present = sorted(registered & set(available))
    if present:
        print("    registered and available: %s" % ", ".join(present))
    print("    all available ids:")
    for mid in available:
        mark = "  <- registered" if mid in registered else ""
        print("      %s%s" % (mid, mark))
    print()
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", help="only this one, e.g. groq")
    args = parser.parse_args()

    loaded = load_env()
    print("env vars loaded from .env: %s" % (", ".join(loaded) or "none"))
    print()

    providers = providers_from_config()
    if args.provider:
        if args.provider not in providers:
            print("No provider %r in config/models.yaml. Known: %s"
                  % (args.provider, ", ".join(sorted(providers))))
            return 2
        providers = {args.provider: providers[args.provider]}

    for label in sorted(providers):
        report(label, providers[label])

    print("Nothing above is written to disk, and no key is printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
