# Data insights

## Shape
256,529 train deliveries (2022-2025), 30,000 test deliveries (2026). About 10.5% of test rows have a striker and 11.5% a bowler never seen in those roles in train.
Class mix: dot 30.8%, single 27.8%, six 11.7%, four 11.1%, wicket 7.9%, double 6.3%, extra 4.5%.

## Strongest trends
- **Set batters**: on 0 balls faced, 54% dots and 27% wickets. After 25+ balls, about 20% dots, 18% fours, 18% sixes, 4% wickets.
- **Required rate**: under 3 an over gives 64% singles and almost no wickets. 20-30 an over gives 26% wickets.
- **Outcomes cluster**: a six follows a six 34% of the time (11.7% overall), a four follows a four 27%, an extra follows an extra 23%.
- **Boundary size**: short grounds give 20% sixes and 2% doubles, long ones 6% and 13%.
- **Pitch**: flat has 15% fours and 16% sixes, slow has 40% dots.
- **Dew**: extras rise from 4.0% to 7.6%.
- **Field**: wide-line field doubles extras (8%). Spin deep gives 39% singles.

## Repeatable player signal
From `src/explore_signal.py`. It measures residual agreement between different matches that share a key, after removing match context. Higher is stronger.

| Key | Signal |
|---|---|
| batter | 126 |
| batter x bowling style | 165 |
| batter x field plan | 153 |
| batter x season | 141 |
| batter x balls faced so far | 136 |
| bowler | 60 |
| bowler x season | 68 |
| non-striker | 14 |
| venue, bowling team | about 0 |

Specific batter-bowler pairs score 210, but the bowler (60) plus batter x style (165) already explain that.
