"""The results as one readable table: every number the write-up quotes, where it comes from and on what sample.

    python -m analysis.table     ->  analysis/RESULTS.md      (from results.json; run the other scripts first)
"""
import json

from . import common as A


def rows(r):
    s, w, c, g = r["summary"], r["when"], r["coordination"], r["ghost_check"]
    lk, ps, ab, so, sh = r["look_check"], r["pass_check"], r["ablation"], r["sources"], r["shooters"]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    ci = lambda x, f="{:.3f}": f"{f.format(x[0])} to {f.format(x[1])}"  # noqa: E731
    reads = f"{s['player_reads']:,} player-moments"
    return [
        ("**The moves**", "", "", "", ""),
        ("Moments scored", f"{s['reads']:,} reads, {reads}", "", "", "score, summary"),
        ("Moves scored per player-moment", f"{s['moves_per_player_read']:.0f}", "", reads, "summary"),
        ("Where the real move ranks among the moves he could reach", f"{100 * s['real_percentile_mean']:.1f}th percentile",
         ci([100 * x for x in s["real_percentile_mean_ci"]], "{:.1f}"), reads, "summary"),
        ("Best move minus real move, median", f"{s['best_minus_real_median']:.3f} pts",
         ci(s["best_minus_real_median_ci"]), reads, "summary"),
        ("Best move minus worst move, median", f"{s['spread_median']:.3f} pts", "", reads, "summary"),
        ("**When a cut pays**", "", "", "", ""),
        ("Best rim cut, defender off the line to the ball (under 60°) vs on it (over 150°)",
         f"{w['cut_value_angle_under_60']:.2f} vs {w['cut_value_angle_over_150']:.2f} pts", "", reads, "when"),
        ("Best rim cut, defender split between two men vs locked on",
         f"{w['cut_value_split_attention_over_0_8']:.2f} vs {w['cut_value_split_attention_under_0_2']:.2f} pts", "", reads, "when"),
        ("What players actually gained at angles under 60°", f"{w['took_angle_under_60']:.2f} pts", "", reads, "when"),
        ("**Moving together**", "", "", "", ""),
        ("Moments where two players' best moves end within 5 ft (real moves)",
         f"{pct(c['reads_with_collision_individual_bests'])} ({pct(c['reads_with_collision_real'])})",
         ci([100 * x for x in c["reads_with_collision_individual_bests_ci"]], "{:.1f}"), f"{c['reads_for_collisions']:,} reads", "coordination"),
        ("All four best moves at once / sum of solo gains / chosen together",
         f"+{c['all_at_once_mean']:.2f} / +{c['solo_gains_sum_mean']:.2f} / +{c['together_mean']:.2f} pts",
         f"together: {ci(c['together_mean_ci'], '{:.2f}')}", f"{c['reads_for_plans']:,} reads (every 5th)", "coordination"),
        ("Chosen together beats all at once", f"{pct(c['together_beats_all_at_once'])} of moments, "
         f"{c['games_together_beats_all_at_once']} of {c['games']} games", "", f"{c['reads_for_plans']:,} reads", "coordination"),
        ("**Does it mean anything**", "", "", "", ""),
        ("Chance points per unit of the offense's mean percentile", f"+{s['chance_pts_on_percentile']['slope']:.2f}, "
         f"{s['chance_pts_on_percentile']['games_same_sign']} of {s['games']} games",
         ci([s["chance_pts_on_percentile"]["lo"], s["chance_pts_on_percentile"]["hi"]], "{:.2f}"),
         f"{s['chance_pts_on_percentile']['chances']:,} chances", "summary"),
        ("Same against the shot's shotQuality", f"{s['chance_sq_on_percentile']['slope']:+.2f} (no link)",
         ci([s["chance_sq_on_percentile"]["lo"], s["chance_sq_on_percentile"]["hi"]], "{:.2f}"),
         f"{s['chance_sq_on_percentile']['chances']:,} chances", "summary"),
        ("Shooters before the catch vs their teammates", f"{100 * sh['shooter_percentile']:.1f}th vs "
         f"{100 * sh['teammates_percentile']:.1f}th percentile", "", f"{sh['assisted_shots']} assisted shots", "shooters"),
        ("A player's average, first half vs second half of a game", f"r = {s['split_half_r_pct_adj']:.2f}", "",
         f"{s['split_half_players']} players", "summary"),
        ("**The models**", "", "", "", ""),
        ("Look model trained on shotQuality vs on makes, log-loss on real makes",
         f"{lk['logloss_on_makes_shot_quality_trained']:.3f} vs {lk['logloss_on_makes_make_trained']:.3f}, better in "
         f"{lk['games_shot_quality_trained_better']} of {lk['games']} games", "", f"{lk['shots_not_fouled']:,} shots", "look_check"),
        ("Look averaged over catch spots vs the look he really had (where he stood)",
         f"r = {ps['corr_ev_realized']:.2f} ({ps['corr_spot_realized']:.2f})", ci(ps["corr_ev_realized_ci"], "{:.2f}"),
         f"{ps['passes']:,} passes", "pass_check"),
        ("Ghost defense vs real defense, closest defender to the mover after 1.2 s",
         f"{g['ghost_minus_real_mean']:+.2f} ft, r = {g['correlation']:.2f}", ci(g["ghost_minus_real_mean_ci"], "{:+.2f}"),
         f"{g['player_reads']:,} player-moments", "ghost_check"),
        ("Ghost error with vs without coverage inputs, 4 s (1.2 s)",
         f"{ab['error_ft_4s_with_attention']:.2f} vs {ab['error_ft_4s_without_attention']:.2f} ft, "
         f"{ab['games_better_with_attention_4s']} of {ab['games']} games ({ab['games_better_with_attention_1_2s']} of {ab['games']})",
         ci(ab["error_ft_4s_difference_ci"], "{:.2f}") + " ft apart", f"{ab['segments']:,} segments", "ablation"),
        ("**Without SkillCorner's event tags**", "", "", "", ""),
        ("Scoreable time found from positions and the shot clock alone", pct(so["scoreable_time_recovered"]), "",
         f"{so['games']} games", "sources"),
        ("Who guards whom: published weights vs fitted on the tags",
         f"{pct(so['matchups_top1']['published_weights_no_tags'])} vs {pct(so['matchups_top1']['fitted_on_tags'])}", "",
         f"{so['games']} games", "sources"),
        ("Real move's percentile, tracking only vs with tags",
         f"{100 * so['move_values']['tracking_only']['real_percentile_mean']:.1f}th vs "
         f"{100 * so['move_values']['skillcorner']['real_percentile_mean']:.1f}th", "",
         f"{len(so['move_values']['games'])} games", "sources"),
    ]


def main():
    r = json.loads(A.RESULTS.read_text())
    out = ["# Results", "",
           f"Every number comes from `analysis/results.json`, on the {r['summary']['games']} open SkillCorner games "
           "(one league, one season). Each model scores a game it was not trained on. Intervals are 95%, from "
           "resampling whole games. Rebuild this page with `python -m analysis.table`.", "",
           "| What | Result | Interval | Sample | Script |", "|---|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} | {('`analysis/' + e.replace(', ', '.py`, `analysis/') + '.py`') if e else ''} |"
            for a, b, c, d, e in rows(r)]
    out += ["", "The best move is the best of about 73 noisy estimates, so the gains above are upper bounds."]
    (A.HERE / "RESULTS.md").write_text("\n".join(out) + "\n")
    print(f"results table: {len(out) - 9} rows -> analysis/RESULTS.md")


if __name__ == "__main__":
    main()
