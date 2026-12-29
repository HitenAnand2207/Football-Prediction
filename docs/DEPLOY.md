# Put it online for free

There is no database and there are no secrets to set, so one free service is enough.

1. Sign up at [render.com](https://render.com) with GitHub.
2. Click **Deploy to Render** in the README, or choose **New > Blueprint** and pick this repository.
3. Check that the plan says **Free**, then apply. The first build takes a few minutes.
4. Open `https://YOUR-APP.onrender.com`. Put that link in the **About** box of the GitHub repository.

If Render asks for a card, you have picked a paid option.

## What to expect from the free plan

- The site sleeps after 15 minutes without visitors, and the next visit takes about a minute.
  Open it yourself just before you send someone the link.
- Every push to `main` redeploys it.

## Keeping it up to date

You don't have to do anything. While it is awake, the site refreshes players, fitness news and
fixtures every hour and match results every six hours. During matches, scores refresh every minute. If a source is down, it keeps the last good data.

Now and then, refresh the bundled files so a freshly started site begins with recent data:

```
python -m ml.fetch 2627
python -m ml.train
python -m ml.fetch laliga 2627
python -m ml.train laliga
python -m ml.backtest_players
```

Commit the changes in `data/` and `artifacts/`, then push.

## The public record

The **Lock predictions** action runs every day, commits to `main`, and so redeploys the site. To run it now, open
**Actions > Lock predictions > Run workflow**. Never edit or delete a numbered file in `predictions/`: the site will
report that the record is broken.

GitHub switches off scheduled actions after 60 days without a commit, so turn it back on after the summer break.

## If something goes wrong

| What you see | What to do |
|---|---|
| Build fails | Read the last lines of the Render build log. The **Actions** tab on GitHub usually shows the same error. |
| "Could not refresh players" in the log | The source is down or has changed. The site keeps working on the last good data. |
| Old data just after waking up | Normal. The refresh runs in the background; reload after a few seconds. |
