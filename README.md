# Football match prediction

Free, open-source Premier League and La Liga predictions: the chance of every scoreline and, for the Premier
League, which players are likeliest to score, assist or be booked. No account, no ads, no tracking.

**[Open the live site](https://couponfootball.onrender.com)** (free hosting, so the first visit can take a minute to wake up)

[![CI](https://github.com/HitenAnand2207/Football-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/HitenAnand2207/Football-Prediction/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/HitenAnand2207/Football-Prediction)

**React + TypeScript, FastAPI, and a Dixon-Coles goals model written in NumPy.**

## What it does

- **Match chances.** Every scoreline from 0-0 to 5-5, with fair odds.
- **Player chances.** Likely line-ups on a tactics board, with the reasons behind each number.
- **Player updates.** Search any player in either league, follow your favourites, and see new injuries first.
- **Fitness and form.** Injured and suspended players drop out automatically. Recent output is compared with the season.
- **News.** Club headlines from the BBC and the Guardian, matched to players by name.
- **Beat the model.** Guess real past matches against it.
- **Public record.** Predictions are locked in Bitcoin before kick-off, so they can't be edited afterwards.

## How good is it?

### Premier League matches

735 matches from December 2024 to December 2026, each predicted using only earlier results.

| Forecaster | Right result | Log loss | Ranked probability score |
|---|---|---|---|
| **This model** | **49.1%** | **1.010** | **0.206** |
| Bookmaker closing odds | 51.6% | 1.000 | 0.203 |
| Previous XGBoost version | 45.7% | 1.055 | 0.221 |
| Always the average result | 42.3% | 1.082 | 0.230 |

Lower is better for the last two columns. Accuracy is uncertain by about 4 points either way.

### La Liga matches

751 matches from January 2025 to December 2026, tested the same way.

| Forecaster | Right result | Log loss | Ranked probability score |
|---|---|---|---|
| **This model** | **52.9%** | **0.970** | **0.197** |
| Bookmaker closing odds | 55.0% | 0.944 | 0.190 |
| Always the average result | 45.8% | 1.065 | 0.228 |

La Liga players have statistics but no chances, because free expected goals and minutes don't exist for them.

### Players

2,475 forecasts from gameweeks 9 to 16 of 2026/27, compared with an average player in the same position.

| Chance to | Log loss | Average player |
|---|---|---|
| Score | 0.243 | 0.248 |
| Assist | 0.256 | 0.273 |
| Be booked | 0.418 | 0.422 |

### If you want to bet with it

Don't expect to win. Bookmaker odds were more accurate, and mixing the model into them didn't help
(`python -m ml.blend_check`). When the two disagree, the bookmaker is usually closer.

## How it works

1. Every team gets an attack and a defence rating from penalised Poisson regression on goals and shots on
   target. Recent matches count for more, and promoted teams start below average.
2. Those give each side's expected goals, and a probability for every score.
3. A team's expected goals are shared among its players by their expected goals, expected assists and likely
   minutes. Small samples are pulled towards the average for the position.

Settings were chosen on 2021-24 only.

**What it doesn't do.** It can't measure morale, so it shows evidence instead: form, fitness and headlines.
Headlines never change a number, because there was no way to show that they help. Injuries change
player chances but not the match result. Bookings stand in for mistakes: errors aren't in the free data.

**Why version 1 was replaced.** It reported 71% accuracy because it was scored on matches it had trained on.
Cross-validated, it managed 39.8%, below always guessing a home win. `ml/legacy_benchmark.py` reproduces its
score on the test above.

## Predictions that can't be edited

Every day, [a GitHub Action](.github/workflows/lock.yml) saves the next three days of predictions in `predictions/`
and timestamps the file in Bitcoin through [OpenTimestamps](https://opentimestamps.org). There is no token, wallet or
smart contract: proving a date only needs a hash.

- **Counted only if proven.** A match counts when its Bitcoin block came before kick-off.
- **Chained.** Each file holds the SHA-256 of the one before, so a bad week can't be dropped quietly.
- **Gaps are shown.** Matches played without a locked prediction are listed.
- **Checked by you.** Drop a `.ots` proof and its `.json` file on opentimestamps.org.

**What it can't prove.** Someone could keep a second, private chain and publish whichever did better. The public commit
history makes that harder, not impossible.

## Free API

Anyone can call it, from any site. Interactive docs are at `/docs`.

| Request | Returns |
|---|---|
| `/api/players` | Every player's season, fitness and chances in the next match |
| `/api/player/411` | A Premier League player's last ten matches |
| `/api/fixtures` | The next ten matches with chances |
| `/api/live` | Scores and scorers for matches on now or just finished |
| `/api/lineup?home=Arsenal&away=Chelsea` | The real line-ups, once a match has started |
| `/api/team?team=Arsenal` | A club's last five and next five matches |
| `/api/predict?home=Arsenal&away=Chelsea` | Scorelines, players, form and past meetings |
| `/api/table` | League table and team ratings |
| `/api/record` | Locked predictions, results and proofs |
| `/api/news?team=Arsenal` | Recent headlines |

Add `?league=laliga` to fixtures, live, players, table, evaluation, challenge or meta for La Liga.

## Run it

You need Python 3.13 and Node 24.

```
pip install -r requirements-dev.txt
cd frontend
npm ci
npm run build
cd ..
uvicorn backend.main:app
```

Open http://localhost:8000. For frontend work, also run `npm run dev` in `frontend/`.

| Command | What it does |
|---|---|
| `pytest` | Run the tests |
| `python -m ml.fetch 2627` | Download a season, or refresh the current one |
| `python -m ml.fetch laliga 2627` | The same for La Liga |
| `python -m ml.train` | Choose settings, backtest and refit the match model |
| `python -m ml.train laliga` | The same for La Liga |
| `python -m ml.lock` | Lock the next predictions and collect finished proofs |
| `python -m ml.backtest_players` | Check player predictions and refresh the player snapshot |

To put it online for free, follow [docs/DEPLOY.md](docs/DEPLOY.md).

## Contributing

Issues and pull requests are welcome. If you change a model, include its backtest numbers before and after.
Ideas: more leagues, confirmed line-ups, and a test of whether missing players improve match predictions.

## Licence and data

The code is under the [MIT licence](LICENSE). The data isn't covered by it: results come from
[football-data.co.uk](https://www.football-data.co.uk), player data from
[Fantasy Premier League](https://fantasy.premierleague.com), La Liga fixtures and squads from
[ESPN](https://www.espn.com/soccer/), and headlines link to their publishers.
This project isn't affiliated with any of them. Check their terms before using the data commercially.
