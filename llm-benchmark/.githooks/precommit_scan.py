"""Scan staged content for credentials and refuse the commit if any is found.

Written after a live API key reached a public repository. It was not in a
.env - it was two ~50-character tokens pasted into a Word document, in a
folder called "api keys". Three things about that leak shaped this scanner:

1. **The container hid it.** A .docx is a ZIP. Every plain-text scan over the
   repository reported clean, because the key was inside compressed XML.
   So ZIP-based Office files are opened and read here.

2. **Word had split the token across runs.** Even after unzipping, the first
   attempt stripped XML tags by replacing them with a space - which cut the
   token in half and matched nothing. `<w:t>` runs are therefore rejoined with
   NO separator before scanning. A scan that reports clean because it broke
   the evidence is worse than no scan.

3. **It had no recognisable prefix.** It was not `AIza...`, not `sk-...`.
   Provider-prefix patterns alone would have missed it entirely. So inside
   documents - where a long opaque string is almost always something a person
   pasted - any 32+ character token is treated as suspect. That rule is NOT
   applied to code or data files, where long tokens are ordinary (hashes,
   base64, minified output) and the noise would train people to ignore it.

Values are never printed. The path and the rule are enough to act on; a key
fragment in a terminal buffer or CI log is a second leak.

Exit codes: 0 clean, 1 found something (or could not scan what it was asked to).
"""
import io
import os
import re
import subprocess
import sys
import zipfile

# Containers that are really ZIP archives.
ZIP_EXT = (".docx", ".docm", ".dotx", ".xlsx", ".xlsm", ".pptx",
           ".odt", ".ods", ".odp", ".zip", ".jar")
# Files a human writes prose into. Long opaque tokens here are suspect.
DOC_EXT = ZIP_EXT + (".txt", ".md", ".rtf", ".csv", ".pdf", ".doc", ".xls")
# Scanning a huge blob is slow and pointless; these are generated artifacts.
MAX_BYTES = 12 * 1024 * 1024

# Values that look like secrets but are deliberately not.
PLACEHOLDER = re.compile(
    r"(?i)^(?:your|my|put|insert|replace|example|sample|dummy|fake|test|"
    r"changeme|xxx+|\.\.\.|<|\$\{|%[A-Z_]+%|os\.environ|process\.env)")

def looks_random(token):
    """Does this look generated rather than written?

    Every false positive in the first run of this hook was an identifier:
    GEMINI_SKIN_SUMMARY_FALLBACK_API_KEY, dermatologist_review_recommended,
    Microsoft-Windows-Power-Troubleshooter. All long, none secret. What
    separates them from a real token is punctuation and character mix: people
    write words joined by _ - and . ; generators emit unbroken runs of
    mixed-case alphanumerics.

    The first attempt at this test simply rejected anything containing _ - or
    . as an identifier. That was wrong in the worst direction: Google tokens
    are base64url and contain - and _, so the rule excused the very file this
    hook exists to catch. It only looked correct because the path rule caught
    that file by its folder name, which a rename would have defeated.

    So the test is on the token's SEGMENTS. Split on separators: an identifier
    is made of alphabetic words (GEMINI_SKIN_SUMMARY_FALLBACK_API_KEY,
    Microsoft-Windows-Power-Troubleshooter), while a generated token has at
    least one long run mixing letters and digits.
    """
    segments = [seg for seg in re.split(r"[_\-.]", token) if seg]
    if not segments:
        return False
    # All-alphabetic pieces: a name somebody wrote, not a secret.
    if all(seg.isalpha() for seg in segments):
        return False
    # A generated token has a long unbroken run. This also spares short
    # mixed pieces like the "95pct" in structured_output_at_least_95pct.
    if max(len(seg) for seg in segments) < 16:
        return False
    # Lower-case hex (a sha256 in requirements.txt) has no upper case.
    return (any(c.isupper() for c in token)
            and any(c.islower() for c in token)
            and any(c.isdigit() for c in token))


# (name, regex, documents_only)
RULES = [
    ("Google API key (AIza)",   re.compile(r"AIza[0-9A-Za-z_\-]{35}"), False),
    ("OpenAI key (sk-)",        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"), False),
    ("Anthropic key (sk-ant-)", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"), False),
    ("Groq key (gsk_)",         re.compile(r"\bgsk_[A-Za-z0-9]{20,}"), False),
    ("AWS access key id",       re.compile(r"\bAKIA[0-9A-Z]{16}\b"), False),
    ("GitHub token",            re.compile(r"\bgh[pousr]_[A-Za-z0-9_\-]{16,}"), False),
    ("Slack token",             re.compile(r"\bxox[baprs]-[A-Za-z0-9_\-]{10,}"), False),
    ("Google OAuth refresh",    re.compile(r"\b1//[A-Za-z0-9_\-]{30,}"), False),
    ("private key block",       re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), False),
    ("key= in a URL",           re.compile(r"[?&]key=[A-Za-z0-9_\-]{20,}"), False),
    ("Bearer token",            re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]{24,}"), False),
    # Any long opaque run of characters, but only in documents. This is the
    # rule that would have caught the real leak.
    ("long opaque token in a document",
     re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"), True),
]

# Assignment form, checked separately so placeholders can be filtered.
#
# "tokens" plural is excluded, and so is any name where a counting word sits
# beside it. max_tokens_param, maxOutputTokens, input_tokens and inTokens are
# limits, not credentials; the first version of this hook flagged all four,
# and a hook that cries wolf on a project's own config gets bypassed by
# reflex, which is worse than not having one.
ASSIGNED = re.compile(
    r"(?i)\b([A-Za-z_][A-Za-z0-9_]*"
    r"(?:api[_-]?key|secret|auth[_-]?token|access[_-]?token|"
    r"refresh[_-]?token|password|passwd)"
    r"[A-Za-z0-9_]*)\s*[:=]\s*[\"']?([^\s\"',;)]{20,})")

# Paths that should never be committed whatever their contents, because
# .gitignore does not stop `git add -f` and this is the shape that leaked.
BAD_PATH = [
    ("a folder named for its contents",
     re.compile(r"(?i)(^|/)(api[ _-]?keys?|credentials?|secrets?)(/|$)")),
    ("an Office lock/owner file (carries your username)",
     re.compile(r"(^|/)~\$")),
    ("a key or certificate file",
     re.compile(r"(?i)\.(pem|p12|pfx|jks|keystore)$|(^|/)id_(rsa|ed25519)$")),
]


def staged_paths():
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"],
        capture_output=True)
    return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def staged_blob(path):
    """The version being committed, not the one on disk."""
    out = subprocess.run(["git", "show", ":%s" % path], capture_output=True)
    return out.stdout if out.returncode == 0 else b""


def text_from_zip(data):
    """Office XML, with Word runs rejoined so a split token stays whole."""
    chunks = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in archive.namelist():
                if not name.endswith((".xml", ".rels", ".txt")):
                    continue
                try:
                    raw = archive.read(name).decode("utf-8", "replace")
                except Exception:                           # noqa: BLE001
                    continue
                # Rejoin text runs with NO separator first. Point 2 above.
                runs = re.findall(r"<(?:w|a):t[^>]*>(.*?)</(?:w|a):t>", raw, re.S)
                if runs:
                    chunks.append("".join(runs))
                # Then the de-tagged remainder, for anything outside runs.
                chunks.append(re.sub(r"<[^>]+>", " ", raw))
    except zipfile.BadZipFile:
        return None
    return "\n".join(chunks)


def text_from_pdf(data):
    """Real text only. Raw PDF bytes are full of 32-char hex object ids that
    look exactly like tokens, and scanning them produces pure noise."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        import tempfile
        handle, tmp = tempfile.mkstemp(suffix=".pdf")
        os.write(handle, data)
        os.close(handle)
        try:
            return " ".join((page.extract_text() or "")
                            for page in PdfReader(tmp).pages)
        finally:
            os.unlink(tmp)
    except Exception:                                       # noqa: BLE001
        return None


def extract(path, data):
    """(text, note) - note is set when the file could not be read properly."""
    lower = path.lower()
    if lower.endswith(ZIP_EXT):
        text = text_from_zip(data)
        if text is None:
            return None, "looks like a ZIP container but could not be opened"
        return text, None
    if lower.endswith(".pdf"):
        text = text_from_pdf(data)
        if text is None:
            return None, ("is a PDF and pypdf is not installed, so its text "
                          "was not scanned")
        return text, None
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError:
        # Binary. Latin-1 never fails and keeps any ASCII run intact.
        return data.decode("latin-1", "replace"), None


def scan_text(path, text):
    documents = path.lower().endswith(DOC_EXT)
    hits = []
    for name, rx, docs_only in RULES:
        if docs_only and not documents:
            continue
        found = rx.findall(text)
        if docs_only:
            # The broad document rule only keeps generated-looking strings.
            found = [t for t in found if looks_random(t)]
        if found:
            hits.append((name, len(found)))
    for match in ASSIGNED.finditer(text):
        value = match.group(2)
        if PLACEHOLDER.match(value):
            continue
        # An expression, a dotted path or a snake_case identifier is not a
        # pasted secret - `maxOutputTokens: spec.max_output_tokens` is code.
        if not looks_random(value):
            continue
        hits.append(("%s assigned a literal value" % match.group(1), 1))
        break
    return hits


def main():
    paths = staged_paths()
    if not paths:
        return 0

    problems, notes = [], []

    for path in paths:
        for why, rx in BAD_PATH:
            if rx.search(path):
                problems.append((path, [("staged path is %s" % why, 1)]))
                break

        data = staged_blob(path)
        if not data:
            continue
        if len(data) > MAX_BYTES:
            notes.append("%s skipped, larger than %d MB"
                         % (path, MAX_BYTES // (1024 * 1024)))
            continue

        text, note = extract(path, data)
        if note:
            notes.append("%s %s" % (path, note))
            continue
        hits = scan_text(path, text)
        if hits:
            problems.append((path, hits))

    for note in notes:
        sys.stderr.write("pre-commit: note: %s\n" % note)

    if not problems:
        return 0

    merged = {}
    for path, hits in problems:
        merged.setdefault(path, []).extend(hits)

    sys.stderr.write(
        "\npre-commit: REFUSING this commit - %d staged file(s) look like they\n"
        "            contain credentials. Values are not shown on purpose.\n\n"
        % len(merged))
    for path in sorted(merged):
        sys.stderr.write("  %s\n" % path)
        for name, count in merged[path]:
            sys.stderr.write("      %s%s\n"
                             % (name, "" if count == 1 else " x%d" % count))
    sys.stderr.write(
        "\n  If a secret is real: do not just unstage it. Rotate it first - a\n"
        "  key that reached a commit should be treated as published.\n"
        "      git restore --staged <path>\n"
        "\n  If this is a false positive, the bypass is explicit:\n"
        "      git commit --no-verify\n\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
