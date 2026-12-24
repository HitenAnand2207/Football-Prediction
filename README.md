# Football match prediction

Pick two Premier League teams and see the probability of every scoreline. Then try to out-predict
the model on real matches.

[![CI](https://github.com/HitenAnand2207/Football-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/HitenAnand2207/Football-Prediction/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/HitenAnand2207/Football-Prediction)

**React + TypeScript, FastAPI, Postgres, and a Dixon-Coles goals model written in NumPy.**

## How good is it?

Tested on 735 matches from December 2024 to December 2026. Each match was predicted using only earlier results.

| Forecaster | Right result | Log loss | Ranked probability score |
|---|---|---|---|
| **This model** | **49.3%** | **1.014** | **0.207** |
| Bookmaker closing odds | 51.6% | 1.000 | 0.203 |
| Previous XGBoost version | 45.7% | 1.055 | 0.221 |
| Always the average result | 42.3% | 1.080 | 0.230 |

Lower is better for the last two columns. With 735 matches, accuracy is uncertain by about 4 points
either way.

### Why the first version was replaced

Version 1 reported 71% accuracy. That number was wrong: the model was being scored on matches it had
trained on. Cross-validated accuracy was 39.8%, below always guessing a home win (40.8%).
Thirty-five features and 350 trees were too many for its 380 matches.

Version 2 has two ratings per team, shrinks them towards an average team, and is only ever tested
forward in time. The old code is in `legacy/`, and its predictions are kept for comparison.

## How the model works

1. Every team gets an attack and a defence rating, fitted with penalised Poisson regression.
2. The target blends goals with shots on target, because one scoreline says little about how well a team played.
3. Recent matches count for more.
4. The two expected-goals figures give a probability for every score, with the Dixon-Coles correction for low scores.
5. Win, draw, over 2.5 goals and both-teams-score are all sums over that one grid, so they never contradict each other.

It doesn't know about injuries, line-ups or transfers.

## Accounts

- Passwords are hashed with bcrypt. Sessions live on the server and the database stores only a hash of each token.
- Cookies are HttpOnly, SameSite and, in production, Secure. Posts from other sites are rejected.
- Repeated sign-in attempts are rate limited.
- No email is collected, so a lost password can't be reset.
- Everything except saving picks works without an account.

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
| `python -m ml.train` | Backtest, refit and write `artifacts/model.json` |
| `python -m ml.fetch 2627` | Download a season, or refresh the current one |

To put it online for free, follow [docs/DEPLOY.md](docs/DEPLOY.md).

## Layout

```
ml/          data loading, model, backtest
backend/     API, accounts, database
frontend/    React app
artifacts/   the fitted model, as JSON
tests/       API, auth and data-leakage tests
legacy/      version 1, a Streamlit app (kept for reference, not maintained)
```

Match data comes from [football-data.co.uk](https://www.football-data.co.uk). For learning, not betting advice.
