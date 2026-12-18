"""The source's tagged actions as context: which action was each read part of?

Adds one boolean column per kind of action to the scoring table. A read is flagged when the player in the action's
role (the mover or the ball holder) was in that action at the read's frame, or up to WINDOW seconds before it.

The actions come from the data source (model.data.SOURCE.actions). A source without tags, such as tracking_only,
adds no columns, and the sections that need them are skipped.
"""
import numpy as np
import pandas as pd

from model import data as D

WINDOW = 3.0                                  # s after an action during which a read still belongs to it
ROLE = {  # kind of action: whose action it is on the scoring table
    "off_screen": "mover_id", "set_screen": "mover_id", "set_pick": "mover_id", "handoff": "mover_id",
    "drive": "holder_id", "closeout": "holder_id",
}


def _actions(g):
    return D.SOURCE.actions(g) if hasattr(D.SOURCE, "actions") else []


def add(moves, g):
    """moves: the scoring table of game g. Returns it with one boolean column per kind of action."""
    out, frame, actions = moves.copy(), moves.frame.to_numpy(), _actions(g)
    for kind in dict.fromkeys(a["kind"] for a in actions):
        flag, player = np.zeros(len(out), bool), out[ROLE[kind]].to_numpy()
        for a in actions:
            if a["kind"] == kind:
                flag |= (player == a["player_id"]) & (frame >= a["start"]) & (frame <= a["end"] + WINDOW * D.FPS)
        out[kind] = flag
    return out


def counts(g):
    """How many of each kind of action the game has (for the report's header)."""
    return pd.Series([a["kind"] for a in _actions(g)], dtype=object).value_counts().reindex(list(ROLE), fill_value=0)
