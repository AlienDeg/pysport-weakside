"""One game as a report: an HTML page to read and the same tables as JSON (what an API would return).

    python -m report.table 188630       # score the game first (10-17 min)
    python -m report.build 188630       ->  report/out/188630.html, report/out/188630.json
"""
import argparse
import html
import json
from pathlib import Path

from model import data as D

from . import context, table
from .sections import SECTIONS

OUT = Path(__file__).resolve().parent / "out"
CAVEATS = [
    "Values are expected points of the offense's next pass, from models trained without this game.",
    "The best move is the best of about 75 reachable moves, so gains are upper bounds, not expected gains.",
    "Models were fitted on 10 Liga ACB games of SkillCorner broadcast tracking (one league, one season).",
]
STYLE = ("body{font:14px/1.45 -apple-system,Segoe UI,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;"
         "color:#222}table{border-collapse:collapse;margin:8px 0 28px}th,td{padding:4px 10px;text-align:right;"
         "border-bottom:1px solid #e4e4e4}th:first-child,td:first-child{text-align:left}h2{margin-bottom:2px}"
         ".note{color:#666;margin:0}")


def report(g):
    """dict(game, teams, reads, markings, caveats, sections: [dict(title, note, rows)]) for one scored game."""
    m = context.add(table.load(g), g)
    sections = []
    for title, note, fn in SECTIONS:
        d = fn(m, g)
        if d is not None and len(d):
            sections.append(dict(title=title, note=note, rows=json.loads(d.to_json(orient="records"))))
    return dict(game=g, teams=sorted(D.rosters(g)[1].values()), chances=int(m.chance_id.nunique()), reads=len(m),
                markings=context.counts(g).to_dict(), caveats=CAVEATS, sections=sections)


def to_html(r):
    def tbl(rows):
        head = "".join(f"<th>{html.escape(str(k))}</th>" for k in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row.values()) + "</tr>"
                       for row in rows)
        return f"<table><tr>{head}</tr>{body}</table>"
    parts = [f"<h1>{html.escape(' v '.join(r['teams']))}</h1>",
             f"<p class=note>Game {r['game']}: {r['chances']} half-court chances, {r['reads']} player-reads.</p>",
             "<ul class=note>" + "".join(f"<li>{html.escape(c)}</li>" for c in r["caveats"]) + "</ul>"]
    for s in r["sections"]:
        parts += [f"<h2>{html.escape(s['title'])}</h2>", f"<p class=note>{html.escape(s['note'])}</p>", tbl(s["rows"])]
    return f"<!doctype html><meta charset=utf-8><title>Game {r['game']}</title><style>{STYLE}</style>" + "".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Build the game report from report/data/moves_{game}.parquet")
    ap.add_argument("games", nargs="+")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for g in a.games:
        r = report(g)
        (OUT / f"{g}.json").write_text(json.dumps(r, indent=1))
        (OUT / f"{g}.html").write_text(to_html(r))
        print(f"{g}: {len(r['sections'])} of {len(SECTIONS)} sections -> {OUT / f'{g}.html'}")


if __name__ == "__main__":
    main()
