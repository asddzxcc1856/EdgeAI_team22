"""python -m framework.submission.manage_tokens add <member>   (prints the new token)
   python -m framework.submission.manage_tokens list|revoke <member>"""
import json
import secrets
import sys

from framework.submission import store

cmd, *rest = sys.argv[1:] or ["list"]
t = store.load_tokens()
if cmd == "add":
    tok = secrets.token_urlsafe(24); t[tok] = rest[0]; print(f"{rest[0]}: {tok}")
elif cmd == "revoke":
    t = {k: v for k, v in t.items() if v != rest[0]}
else:
    print(json.dumps(sorted(set(t.values()))))
store.BASE.mkdir(exist_ok=True); store.TOKENS.write_text(json.dumps(t, indent=1)); store.TOKENS.chmod(0o600)
