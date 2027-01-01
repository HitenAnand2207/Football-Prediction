import { useState } from "react";

const UPDATED = "1 January 2027";
export const CONTACT = "https://github.com/HitenAnand2207";

function ClearSaved() {
  const [said, setSaid] = useState("");
  const clear = () => {
    try { localStorage.clear(); setSaid("Done. Nothing is saved in this browser now. If you have an account, its copy stays until you delete it."); }
    catch { setSaid("Your browser blocked this. Clear this site's data in your browser settings instead."); }
  };
  return <p><button className="primary" onClick={clear}>Delete my saved choices</button> <span role="status">{said}</span></p>;
}

export function Privacy() {
  return (
    <section className="page legal">
      <h1>Privacy</h1>
      <p className="lede">You don't need an account, and there are no ads and no tracking. Last updated {UPDATED}.</p>

      <h2>What's saved in your browser</h2>
      <p>Your team, the players you follow, your challenge score and a guest's score picks are saved on your device so they're there next time. Without an account, they aren't sent to us. The site does ask our server for the team or player you're looking at, so it can show them.</p>
      <ClearSaved />

      <h2>If you make an account</h2>
      <p>We store the name you choose, when you joined, your score picks and points, and the choices listed above. Your password and recovery code are stored scrambled, so we can't read them. We don't ask for your email or real name.</p>
      <p>Your name and points are public on the leaderboard once one of your matches has finished. This data is kept in a database run by <a href="https://neon.com/privacy-policy">Neon</a>, only to run your account, until you delete it. You can delete everything at once on the <a href="/account">account page</a>. The database's backups can hold a copy for a short time after that.</p>
      <p>Signing in sets one cookie. It keeps you signed in for up to 30 days and does nothing else. We don't set any cookies if you don't sign in.</p>

      <h2>What our server sees</h2>
      <p>Like any website, our server gets your IP address, your browser type and the page you asked for. It's needed to send you the page and to keep the site working. Our host, <a href="https://render.com/privacy">Render</a>, handles these requests and may keep them in its logs for a time. We don't use them to work out who you are, and we don't sell or share them.</p>

      <h2>Other websites</h2>
      <p>This site loads nothing from other companies. If you follow a link to a news story, a Bitcoin block page or another site, that site's own privacy rules apply.</p>
      <p>When you share something, your device passes it to the app you choose. We don't see where it goes.</p>

      <h2>Children</h2>
      <p>The site shows betting-style odds for information, so it's meant for adults, and you must be 18 or over to make an account. If you think a child has made one, tell us and we'll delete it.</p>

      <h2>Your rights</h2>
      <p>Depending on where you live, you may have the right to see, correct or delete personal data held about you. The account page deletes your account, and the button above deletes what's in your browser. For anything else, use the <a href={CONTACT}>owner's GitHub profile</a>. Don't post personal details in public there.</p>
    </section>
  );
}

export function Terms() {
  return (
    <section className="page legal">
      <h1>Terms of use</h1>
      <p className="lede">Using this site means you accept these terms. Last updated {UPDATED}.</p>

      <h2>Who runs it</h2>
      <p>Coupon is a free project by Hiten Anand. For questions, corrections or complaints, use the <a href={CONTACT}>owner's GitHub profile</a>.</p>

      <h2>Predictions are estimates</h2>
      <p>They come from a statistical model and are often wrong. The <a href="/accuracy">accuracy page</a> shows how often. Bookmakers have been more accurate in our tests.</p>
      <p>Nothing here is betting or financial advice, and we don't take bets or earn money from bookmakers. "Fair odds" only turn a chance into odds. They aren't an offer. If you bet, follow the law and the age limit where you live. <a href="https://www.begambleaware.org">GambleAware</a> can help if gambling stops being fun.</p>

      <h2>Accounts and score picks</h2>
      <p>Accounts are for people aged 18 or over. Keep your password and recovery code safe, because we can't recover an account without them. Choose a name that isn't rude and doesn't pretend to be someone else. We can remove accounts that break this, or that try to cheat or harm the site.</p>
      <p>Picking scores is a free game. Points have no value, and there are no prizes.</p>

      <h2>It's free</h2>
      <p>There's nothing to buy, no subscription and no crypto token. Anyone asking you to pay for Coupon isn't us.</p>

      <h2>Data, names and code</h2>
      <p>Results, statistics and headlines belong to their sources, named at the bottom of every page. Team and competition names belong to their owners. We aren't connected to or endorsed by any of them.</p>
      <p>Please don't copy this site's data in bulk or use it to run another service. You may download, check and share the prediction and proof files on the <a href="/record">record page</a>.</p>
      <p>The code and design of this site are copyright Hiten Anand, all rights reserved. The typeface is Archivo, under the <a href="/archivo-license.txt">SIL Open Font License</a>.</p>

      <h2>No guarantees</h2>
      <p>Scores, line-ups and injury news can be late or wrong, and the site can change or stop at any time. As far as the law allows, we aren't responsible for losses from using it. Nothing here takes away rights the law gives you.</p>

      <h2>Changes</h2>
      <p>If these terms change, the date at the top changes too.</p>
    </section>
  );
}
