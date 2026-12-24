import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { api } from "./api";

function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return (
    <dialog ref={ref} aria-labelledby="dialog-title" onClose={onClose}
      onMouseDown={(e) => e.target === ref.current && ref.current.close()}>
      <div className="dialog-body">
        <div className="dialog-head">
          <h2 id="dialog-title">{title}</h2>
          <button type="button" className="close" aria-label="Close" onClick={() => ref.current?.close()}>×</button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

type Props = { onClose: () => void; onUser: (name: string | null) => void };

export function AuthDialog({ onClose, onUser }: Props) {
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const { username } = await api<{ username: string }>(creating ? "/auth/register" : "/auth/login",
        { username: form.get("username"), password: form.get("password") });
      onUser(username);
      onClose();
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }

  return (
    <Dialog title={creating ? "Create an account" : "Sign in"} onClose={onClose}>
      <p>An account saves your picks and puts you on the leaderboard. Everything else works without one.</p>
      <form onSubmit={submit}>
        <label>Username
          <input name="username" required minLength={3} maxLength={24} pattern="[A-Za-z0-9_\-]+" autoComplete="username"
            autoCapitalize="none" spellCheck={false} title="Letters, numbers, - and _" />
        </label>
        <label>Password
          <input name="password" type="password" required minLength={10} maxLength={72}
            autoComplete={creating ? "new-password" : "current-password"} />
        </label>
        {creating && <p className="hint">At least 10 characters. We don't ask for an email, so a lost password can't be reset.</p>}
        {error && <p className="form-error" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>{creating ? "Create account" : "Sign in"}</button>
      </form>
      <button className="link" onClick={() => { setCreating(!creating); setError(""); }}>
        {creating ? "I already have an account" : "Create an account"}
      </button>
    </Dialog>
  );
}

export function AccountDialog({ username, onClose, onUser }: Props & { username: string }) {
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState("");

  async function run(path: string, body: unknown) {
    setError("");
    try {
      await api(path, body);
      onUser(null);
      onClose();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <Dialog title={username} onClose={onClose}>
      {!deleting ? (
        <>
          <button className="primary" onClick={() => run("/auth/logout", {})}>Sign out</button>
          <button className="link" onClick={() => setDeleting(true)}>Delete account</button>
        </>
      ) : (
        <form onSubmit={(e) => { e.preventDefault(); run("/auth/delete-account", { password: new FormData(e.currentTarget).get("password") }); }}>
          <p>This permanently deletes your account and every pick you've made.</p>
          <label>Password <input name="password" type="password" required maxLength={72} autoComplete="current-password" /></label>
          <button className="danger">Delete account</button>
        </form>
      )}
      {error && <p className="form-error" role="alert">{error}</p>}
    </Dialog>
  );
}
