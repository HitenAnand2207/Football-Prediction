import { useState } from "react";

const UPDATED = "29 December 2026";
export const CONTACT = "https://github.com/HitenAnand2207/Football-Prediction/issues";

function ClearSaved() {
  const [said, setSaid] = useState("");
  const clear = () => {
    try { localStorage.clear(); setSaid("Done. Nothing is saved in this browser now."); }
    catch { setSaid("Your browser blocked this. Clear this site's data in your browser settings instead."); }
  };
  return <p><button className="primary" onClick={clear}>Delete my saved choices</button> <span role="status">{said}</span></p>;
}

export function Privacy() {
  return (
    <section className="page legal">
      <h1>Privacy</h1>
      <p className="lede">You don't need an account, and we don't use cookies, ads or tracking. Last updated {UPDATED}.</p>

      <h2>What's saved in your browser</h2>
      <p>Your team, the players you follow and your challenge score are saved on your device so they're there next time. They aren't sent to us as a profile. The site does ask our server for the team or player you're looking at, so it can show them.</p>
      <ClearSaved />

      <h2>What our server sees</h2>
      <p>Like any website, our server gets your IP address, your browser type and the page you asked for. It's needed to send you the page and to keep the site working. Our host, <a href="https://render.com/privacy">Render</a>, handles these requests and may keep them in its logs for a time. We don't use them to work out who you are, and we don't sell or share them.</p>

      <h2>Other websites</h2>
      <p>The main site loads nothing from other companies. Two things do take you elsewhere:</p>
      <ul>
        <li>Links to news stories, Bitcoin block pages and other sites follow those sites' own privacy rules.</li>
        <li>The <a href="/docs">API guide</a> loads its layout from outside services, which see your IP address when you open it.</li>
      </ul>
      <p>When you share something, your device passes it to the app you choose. We don't see where it goes.</p>

      <h2>Children</h2>
      <p>We don't knowingly collect personal details from anyone, including children. The site shows betting-style odds for information, so it's meant for adults.</p>

      <h2>Your rights</h2>
      <p>Depending on where you live, you may have the right to see, correct or delete personal data held about you. We have no accounts to look up, and the button above deletes what's in your browser. For anything else, <a href={CONTACT}>contact us on GitHub</a>. Messages there are public, so don't include personal details.</p>
    </section>
  );
}

export function Terms() {
  return (
    <section className="page legal">
      <h1>Terms of use</h1>
      <p className="lede">Using this site means you accept these terms. Last updated {UPDATED}.</p>

      <h2>Who runs it</h2>
      <p>Coupon is a free, open-source project by Hiten Anand. <a href={CONTACT}>Contact us on GitHub</a> with questions, corrections or complaints.</p>

      <h2>Predictions are estimates</h2>
      <p>They come from a statistical model and are often wrong. The <a href="/accuracy">accuracy page</a> shows how often. Bookmakers have been more accurate in our tests.</p>
      <p>Nothing here is betting or financial advice, and we don't take bets or earn money from bookmakers. "Fair odds" only turn a chance into odds. They aren't an offer. If you bet, follow the law and the age limit where you live. <a href="https://www.begambleaware.org">GambleAware</a> can help if gambling stops being fun.</p>

      <h2>It's free</h2>
      <p>There's nothing to buy, no subscription and no crypto token. Anyone asking you to pay for Coupon isn't us.</p>

      <h2>Data, names and code</h2>
      <p>Results, statistics and headlines belong to their sources, named at the bottom of every page. Team and competition names belong to their owners. We aren't connected to or endorsed by any of them.</p>
      <p>You may use the <a href="/docs">API</a> reasonably, but we can't give you rights to other people's data. Check each source's terms before you reuse it, especially to make money.</p>
      <p>The code is under the <a href="https://github.com/HitenAnand2207/Football-Prediction/blob/main/LICENSE">MIT licence</a>. The typeface is Archivo, under the <a href="/archivo-license.txt">SIL Open Font License</a>.</p>

      <h2>No guarantees</h2>
      <p>Scores, line-ups and injury news can be late or wrong, and the site can change or stop at any time. As far as the law allows, we aren't responsible for losses from using it. Nothing here takes away rights the law gives you.</p>

      <h2>Changes</h2>
      <p>If these terms change, the date at the top changes too. Every earlier version is in the project's public history on GitHub.</p>
    </section>
  );
}
