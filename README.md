# Football match prediction

Free predictions for the Premier League, La Liga, Serie A, the Bundesliga and Ligue 1: the chance of every
scoreline, who could win the title or go down and, for the Premier League, which players are likeliest to score.
No ads, no tracking, and no account needed.

**[Open the live site](https://couponfootball.onrender.com)** (free hosting, so the first visit can take a minute to wake up)


**React + TypeScript, FastAPI, and a Dixon-Coles goals model written in NumPy.**

## What it does

- **Match chances.** Every scoreline from 0-0 to 5-5, with fair odds.
- **Season chances.** The rest of each season is played 10,000 times to see who could win it or go down.
- **Score picks.** Guess the next scores against the model, as a guest or with an account and a leaderboard.
- **Player chances.** Likely line-ups on a tactics board, with the reasons behind each number.
- **Player updates.** Search any player in the five leagues, follow your favourites, and see new injuries first.
- **Fitness and form.** Injured and suspended players drop out automatically. Recent output is compared with the season.
- **News.** Club headlines from the BBC and the Guardian, matched to players by name.
- **Beat the model.** Guess real past matches against it.
- **Public record.** Predictions are locked in Bitcoin before kick-off, so any later edit would show.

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

### Serie A, Bundesliga and Ligue 1 matches

Tested the same way, on matches from January 2025 to December 2026.

| League | Matches | This model | Bookmaker closing odds | Log loss, model | Log loss, bookmakers |
|---|---|---|---|---|---|
| Serie A | 744 | 53.9% | 55.2% | 0.980 | 0.962 |
| Bundesliga | 603 | 52.7% | 53.4% | 1.001 | 0.976 |
| Ligue 1 | 602 | 53.0% | 53.5% | 0.990 | 0.971 |

Only Premier League players get chances, because free expected goals and minutes don't exist for the other leagues.

### Season chances

The 2024/25 and 2025/26 seasons in all five leagues, each stopped in November, January and March, then played out.

| Chance given, on average | Happened | Forecasts |
|---|---|---|
| 0.3% | 0.2% | 1262 |
| 13.0% | 12.8% | 164 |
| 36.9% | 32.0% | 103 |
| 63.1% | 70.8% | 72 |
| 85.4% | 89.1% | 46 |
| 98.9% | 98.8% | 81 |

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

4. The season simulator plays every remaining match from those expected goals. Letting each team's rating wander
   between runs was tested too, and made the chances worse.

Settings were chosen on 2021-24 only.

**Accounts.** Names and passwords only, with no email. Passwords are hashed with scrypt, sign-ins are random tokens of
which only a hash is stored, and the cookie can't be read by scripts or used by other sites. Score picks are checked
against kick-off on the server.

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

**What it can't prove.** Someone could keep a second, private chain and publish whichever did better. Publishing
every lock on the site, in one unbroken chain, makes that harder, not impossible.

## API

For this site only. Other sites can't read it from a browser.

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
| `/api/season` | Title, top four and relegation chances |
| `/api/home` | The home page: every league's favourites and next matches |
| `/api/leaderboard` | The best score pickers |
| `/api/record` | Locked predictions, results and proofs |
| `/api/news?team=Arsenal` | Recent headlines |

Add `?league=laliga`, `seriea`, `bundesliga` or `ligue1` to fixtures, live, players, table, season, evaluation, challenge or meta.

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
| `python -m ml.fetch laliga 2627` | The same for another league |
| `python -m ml.train` | Choose settings, backtest and refit the match model |
| `python -m ml.train laliga` | The same for another league |
| `python -m ml.backtest_season` | Check the season simulator on past seasons |
| `python -m ml.lock` | Lock the next predictions and collect finished proofs |
| `python -m ml.backtest_players` | Check player predictions and refresh the player snapshot |

To put it online for free, follow [docs/DEPLOY.md](docs/DEPLOY.md).

## Copyright and data

You're welcome to read the code, but it isn't open source: [all rights are reserved](LICENSE). The data belongs to its sources: results come from
[football-data.co.uk](https://www.football-data.co.uk), player data from
[Fantasy Premier League](https://fantasy.premierleague.com), the other leagues' fixtures and squads from
[ESPN](https://www.espn.com/soccer/), and headlines link to their publishers.
This project isn't affiliated with any of them. Check their terms before using the data commercially.
