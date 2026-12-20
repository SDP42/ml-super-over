"""Data cleanliness audit. Run: python src/data_quality.py"""
import numpy as np
import pandas as pd

from data import DATA, LABELS, load

train, test, players, venues = load()
teams = pd.read_csv(DATA / "teams.csv").set_index("team_id")
sample = pd.read_csv(DATA / "sample_submission.csv")
rows = []


def check(name, bad_train, bad_test=None):
    rows.append((name, int(np.sum(bad_train)), "" if bad_test is None else int(np.sum(bad_test))))


def both(name, f):
    check(name, f(train), f(test))


both("duplicate ids", lambda d: d.id.duplicated())
both("duplicate rows ignoring id", lambda d: d.drop(columns=["id", "label", "match_id"], errors="ignore").duplicated())
check("labels outside the 7 classes", ~train.label.isin(LABELS))
both("text with stray spaces", lambda d: sum((d[c].dropna() != d[c].dropna().str.strip()).sum() for c in d.select_dtypes("object")))
both("temperature missing", lambda d: d.temperature_c.isna())
both("humidity missing", lambda d: d.humidity.isna())
both("temperature outside 0-50", lambda d: d.temperature_c.notna() & ~d.temperature_c.between(0, 50))
both("humidity outside 0-100", lambda d: d.humidity.notna() & ~d.humidity.between(0, 100))
both("target missing in innings 2", lambda d: d.target.isna() & (d.innings == 2))
both("target present in innings 1", lambda d: d.target.notna() & (d.innings == 1))
both("chase already won", lambda d: d.target <= d.score)
both("balls_remaining inconsistent", lambda d: d.balls_remaining != 120 - (d.over - 1) * 6 - (d.ball - 1))
both("wickets outside 0-9", lambda d: ~d.wickets.between(0, 9))
both("batter runs > score", lambda d: d.batter_runs + d.non_striker_runs > d.score)
both("batter runs > 6 x balls", lambda d: d.batter_runs > 6 * d.batter_balls)
both("bowler over 24 balls", lambda d: d.bowler_balls > 23)
both("bowler balls mismatch within over", lambda d: d.bowler_balls % 6 != d.ball - 1)
both("batter is non-striker", lambda d: d.batter_id == d.non_striker_id)
both("batting team is bowling team", lambda d: d.batting_team == d.bowling_team)
both("unknown player", lambda d: ~(d.batter_id.isin(players.index) & d.bowler_id.isin(players.index) & d.non_striker_id.isin(players.index)))
both("unknown venue", lambda d: ~d.venue_id.isin(venues.index))
both("league differs from venue league", lambda d: d.league.values != venues.league.reindex(d.venue_id).values)
both("league differs from team league", lambda d: d.league.values != teams.league.reindex(d.batting_team).values)
both("this_over empty but not first delivery", lambda d: d.this_over.isna() != (d.delivery == 1))
both("this_over length != delivery-1", lambda d: d.this_over.fillna("").str.split().str.len() != d.delivery - 1)
both("last of this_over != prev_ball", lambda d: d.this_over.notna() & (d.this_over.fillna("").str.split().str[-1] != d.prev_ball))
both("bowler without career bowling stats", lambda d: players.career_economy.reindex(d.bowler_id).isna().values)
both("bowler style 'none'/missing", lambda d: players.bowl_style.reindex(d.bowler_id).isin(["none", "unknown", np.nan]).values)
both("batter debuts after season", lambda d: players.debut_season.reindex(d.batter_id).values > d.season.values)
both("more than 12 deliveries in over", lambda d: d.delivery > 12)
m = train.groupby(["match_id", "innings"])
static = ["season", "venue_id", "pitch", "dew", "batting_team", "bowling_team", "target"]
check("match facts change inside an innings", (m[static].nunique(dropna=False) > 1).any(axis=1))
check("score goes down inside an innings", m.score.diff() < 0)
check("innings not in order", m.balls_remaining.diff() > 0)
check("sample ids differ from test ids", 0, [set(sample.id) != set(test.id)])
check("test ids also in train", 0, test.id.isin(train.id))

out = pd.DataFrame(rows, columns=["check", "train_bad", "test_bad"])
print(out.to_string(index=False))
print("\nplayers duplicated:", players.index.duplicated().sum())
print(players.isna().sum()[lambda s: s > 0].to_dict(), players.bowl_style.value_counts().to_dict())
print(players.describe().T[["min", "50%", "max"]])
for c in ["temperature_c", "humidity", "score", "batter_balls", "bowler_runs", "delivery"]:
    print(c, "train", train[c].min(), train[c].max(), "test", test[c].min(), test[c].max())
out.to_csv(DATA.parent / "reports" / "data_quality.csv", index=False)
