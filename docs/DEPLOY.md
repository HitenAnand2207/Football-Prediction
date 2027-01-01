# Put it online for free

One free service is enough. Accounts also need a free database, and everything else works without it.

1. Sign up at [render.com](https://render.com) with GitHub.
2. Give Render access to this repository, then choose **New > Blueprint** and pick it.
3. Check that the plan says **Free**, then apply. The first build takes a few minutes.
4. Open `https://YOUR-APP.onrender.com`. Put that link in the **About** box of the GitHub repository.

If Render asks for a card, you have picked a paid option.

## Switch on accounts

Render's free plan wipes its disk at every deploy, so accounts need a database elsewhere. Until you add one, visitors
can play as guests and the account page says accounts are coming soon.

1. Sign up at [neon.com](https://neon.com) and create a project. Choose the free plan and a region near your Render service.
2. Press **Connect** and copy the connection string. It starts with `postgresql://`. It contains a password, so never
   put it in the code, in GitHub or in a message.
3. In Render, open the service, then **Environment > Add Environment Variable**. The key is `DATABASE_URL` and the
   value is that string. Save, and let it redeploy. The tables are made on the first visit.

To remove someone's account, for example for a rude name, run this in Neon's SQL editor with their name in lower case:

```
DELETE FROM picks WHERE name = 'the_name';
DELETE FROM sessions WHERE name = 'the_name';
DELETE FROM users WHERE name = 'the_name';
```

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

Do the same two steps for `seriea`, `bundesliga` and `ligue1`. Then run `python -m ml.backtest_season`.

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
| "Accounts aren't available right now" | The database can't be reached. Check `DATABASE_URL` in Render and that the Neon project still exists. |
| Old data just after waking up | Normal. The refresh runs in the background; reload after a few seconds. |
