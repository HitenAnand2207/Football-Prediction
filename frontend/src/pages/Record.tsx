import { kickoff, matchPath, percent, useApi, type LockedMatch, type PublicRecord } from "../api";
import { Loading } from "../shared";

const PROOF = {
  proven: "Before kick-off",
  pending: "Waiting for Bitcoin",
  late: "Too late, not counted",
};

const pickOf = (m: LockedMatch) => {
  const i = m.probabilities.indexOf(Math.max(...m.probabilities));
  return `${[m.home, "Draw", m.away][i]} ${percent(m.probabilities[i])}`;
};

export function Record() {
  const { data: r, error } = useApi<PublicRecord>("/record", 600);
  if (error) return <section className="page"><p className="notice" role="alert">{error}</p></section>;
  if (!r) return <section className="page"><Loading /></section>;
  const { played, correct, expected, log_loss } = r.summary;
  return (
    <section className="page">
      <h1>Predictions we can't quietly change</h1>
      <p className="lede">Each prediction is saved before kick-off and its fingerprint goes into Bitcoin. If we edited one afterwards, the fingerprint wouldn't match. There's no token and nothing to buy.</p>
      {!r.intact && <p className="notice" role="alert">A locked file was changed or removed, so this record can't be trusted until that is explained.</p>}
      <div className="columns">
        <div>
          <h2>Score so far</h2>
          {played === 0 ? <p>No proven match has finished yet. Results appear here, right or wrong.</p> : (
            <dl className="facts">
              <div><dt>Right result</dt><dd>{correct} of {played}</dd></div>
              <div><dt>Right results its own percentages implied</dt><dd>{expected}</dd></div>
              <div><dt>Log loss, lower is better</dt><dd>{log_loss!.toFixed(3)}</dd></div>
            </dl>
          )}
          <p>Only matches with a Bitcoin block from before kick-off count.</p>
          {r.missed.length > 0 && <p>Played without a locked prediction: {r.missed.map((m) => `${m.home} v ${m.away}`).join(", ")}.</p>}
        </div>
        <div>
          <h2>Check it yourself</h2>
          <ol className="steps">
            <li>Download a predictions file and its proof from the list below.</li>
            <li>Drop the proof, then the file, on <a href="https://opentimestamps.org">opentimestamps.org</a>. It tells you which Bitcoin block holds the fingerprint.</li>
            <li>Compare that block's time with kick-off.</li>
          </ol>
          <p>Each file also holds the fingerprint of the one before, so removing a bad week breaks the chain. This can't prove that no second set of predictions exists somewhere else.</p>
        </div>
      </div>

      <h2 className="section-heading">Locked matches</h2>
      {r.matches.length === 0 ? <p>Nothing is locked yet.</p> : (
        <div className="scroll" tabIndex={0} role="region" aria-label="Locked matches">
          <table className="data record">
            <thead><tr>
              <th scope="col">Match</th><th scope="col" className="left">Kick-off</th><th scope="col" className="left">Prediction</th>
              <th scope="col">Result</th><th scope="col" className="left">Proof</th><th scope="col">File</th>
            </tr></thead>
            <tbody>
              {r.matches.map((m) => (
                <tr key={m.id}>
                  <th scope="row"><a href={matchPath(m.home, m.away, m.league)}>{m.home} v {m.away}</a></th>
                  <td className="left">{kickoff(m.kickoff)}</td>
                  <td className="left">{pickOf(m)}</td>
                  <td>{m.score ? `${m.score[0]}–${m.score[1]}, ${m.correct ? "right" : "wrong"}` : "Not finished"}</td>
                  <td className="left">{PROOF[m.proof]}</td>
                  <td>{m.lock}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {r.locks.length > 0 && <>
        <h2 className="section-heading">Files and proofs</h2>
        <div className="scroll" tabIndex={0} role="region" aria-label="Files and proofs">
          <table className="data record">
            <thead><tr>
              <th scope="col">File</th><th scope="col" className="left">Locked</th><th scope="col" className="left">Fingerprint (SHA-256)</th>
              <th scope="col" className="left">Bitcoin block</th><th scope="col" className="left">Download</th>
            </tr></thead>
            <tbody>
              {r.locks.map((l) => (
                <tr key={l.name}>
                  <th scope="row">{l.name}</th>
                  <td className="left">{kickoff(l.locked_at)}</td>
                  <td className="left"><code title={l.sha256}>{l.sha256.slice(0, 16)}…</code></td>
                  <td className="left">{l.block ? <a href={`https://mempool.space/block/${l.block.hash}`}>{l.block.height}</a> : "Waiting, usually a few hours"}</td>
                  <td className="left"><a href={`/api/record/${l.name}.json`} download>Predictions</a> <a href={`/api/record/${l.name}.ots`} download>Proof</a></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </>}
    </section>
  );
}
