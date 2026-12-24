# Put it online for free

Two services, both with free plans that don't ask for a card when you sign up:

| Part | Service | What the free plan means for you |
|---|---|---|
| Website and API | [Render](https://render.com) | Sleeps after 15 minutes without visitors. The next visit takes about a minute. |
| Accounts and picks | [Neon](https://neon.com) | Postgres that sleeps when idle and wakes by itself. |

Don't use Render's own free Postgres: it is deleted after about 30 days.
Plans change, so check their pricing pages. If a site asks for a card, you have picked a paid option.

## 1. Push to GitHub

Commit everything and push to `main`. The **Actions** tab should show CI passing. It runs the
tests, builds the Docker image and starts it, so a green tick means Render can build it too.

## 2. Create the database

1. Sign up at [neon.com](https://neon.com) with GitHub.
2. Create a project. Choose a region near the one you will use on Render.
3. Click **Connect** and copy the connection string. It starts with `postgresql://`.

Treat it like a password. Never commit it.

## 3. Create the website

1. Sign up at [render.com](https://render.com) with GitHub.
2. Click **Deploy to Render** in the README, or choose **New > Blueprint** and pick this repository.
   Render reads `render.yaml`.
3. Paste the Neon string when it asks for `DATABASE_URL`.
4. Check that the plan says **Free**, then apply.

The first build takes a few minutes. Tables are created on first start.

## 4. Check it

- Open `https://YOUR-APP.onrender.com/api/health`. It should say `{"status":"ok"}`.
- Create an account, make a pick, reload, and check that the score is still there.

Then put the link in the **About** box of the GitHub repository and at the top of the README.

## Before you send the link to someone

Open the site a minute beforehand so it is awake.

## If something goes wrong

| What you see | Cause |
|---|---|
| Build fails | Read the last lines of the Render build log. CI usually shows the same error. |
| Starts, then crashes with a database error | `DATABASE_URL` is missing or was copied incompletely. |
| "Request came from another site" | A proxy in front of the app is changing the `Host` header. |
| Sign-in works but doesn't stick when running locally | `COOKIE_SECURE=1` is set. Only set it on HTTPS. |

## Updating

Every push to `main` redeploys. To refresh the current season's results:

```
python -m ml.fetch 2627
python -m ml.train
```

Commit the changed files in `data/` and `artifacts/`, then push.
