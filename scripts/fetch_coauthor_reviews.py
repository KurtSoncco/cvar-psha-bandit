#!/usr/bin/env python3
"""Fetch coauthor review comments (AGY-REVIEW-BUNDLE v1) from GitHub Issues & PRs
for KurtSoncco/cvar-psha-bandit so Antigravity (agy) can inspect and execute them cleanly.

Usage:
  python scripts/fetch_coauthor_reviews.py
  python scripts/fetch_coauthor_reviews.py --label coauthor-review --state open --json
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request


FENCE_RE = re.compile(r"```agy-review-bundle\s*([\s\S]*?)```", re.MULTILINE)


def fetch_json(url: str) -> list | dict:
    req = urllib.request.Request(url, headers={"User-Agent": "eq-jepa-agy-review-fetcher"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch AGY-REVIEW-BUNDLE comments from GitHub.")
    ap.add_argument("--repo", default="KurtSoncco/cvar-psha-bandit")
    ap.add_argument("--label", default="coauthor-review")
    ap.add_argument("--state", default="open", choices=["open", "closed", "all"])
    ap.add_argument("--pr", type=int, default=None, help="Optional PR number to also fetch inline code comments")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = ap.parse_args()

    url = f"https://api.github.com/repos/{args.repo}/issues?labels={args.label}&state={args.state}&per_page=100"
    issues = fetch_json(url)
    items: list[dict] = []

    for iss in issues:
        body = iss.get("body") or ""
        matched = False
        for m in FENCE_RE.finditer(body):
            try:
                bundle = json.loads(m.group(1))
                if bundle.get("kind") == "AGY-REVIEW-BUNDLE" and isinstance(bundle.get("items"), list):
                    matched = True
                    for it in bundle["items"]:
                        rec = dict(it)
                        rec["issue_number"] = iss.get("number")
                        rec["issue_url"] = iss.get("html_url")
                        rec["docSha"] = bundle.get("docSha")
                        items.append(rec)
            except json.JSONDecodeError:
                continue
        if not matched and body.strip():
            items.append({
                "id": "general",
                "kind": "issue",
                "label": iss.get("title", ""),
                "author": (iss.get("user") or {}).get("login", "unknown"),
                "category": "question",
                "text": body.strip(),
                "targets": [],
                "issue_number": iss.get("number"),
                "issue_url": iss.get("html_url"),
            })

    if args.pr is not None:
        pr_comments = fetch_json(f"https://api.github.com/repos/{args.repo}/pulls/{args.pr}/comments?per_page=100")
        for c in pr_comments:
            items.append({
                "id": f"pr-{args.pr}-comment-{c.get('id')}",
                "kind": "pr-inline",
                "label": f"{c.get('path')}:{c.get('line') or c.get('original_line')}",
                "author": (c.get("user") or {}).get("login", "unknown"),
                "category": "code-change",
                "text": (c.get("body") or "").strip(),
                "targets": [f"{c.get('path')}#L{c.get('line') or c.get('original_line') or 1}"],
                "issue_number": args.pr,
                "issue_url": c.get("html_url"),
            })

    if args.json:
        print(json.dumps({"repo": args.repo, "count": len(items), "items": items}, indent=2))
        return

    if not items:
        print(f"No '{args.label}' reviews found on {args.repo} (state={args.state}).")
        return

    print(f"Found {len(items)} coauthor review item(s) on {args.repo}:\n")
    for idx, it in enumerate(items, 1):
        tgts = ", ".join(it.get("targets") or ["(general)"])
        print(f"{idx}. [{it.get('category','note').upper()}] {it.get('id')} ({it.get('label')}) — by {it.get('author')} (Issue/PR #{it.get('issue_number')})")
        print(f"   Targets : {tgts}")
        print(f"   Comment : {it.get('text')}")
        print(f"   URL     : {it.get('issue_url')}\n")


if __name__ == "__main__":
    main()
