import type { FormEvent } from 'react';
import { ArrowRight } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Header } from '@/components/shared/Header';
import { Footer } from '@/components/shared/Footer';
import type { SaveAction } from './types';

interface AdminLoginProps {
  busy: boolean;
  error: string;
  save: SaveAction;
}

export function AdminLogin({ busy, error, save }: AdminLoginProps) {
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    void save({ action: 'login', name: form.get('name'), password: form.get('password') }, 'Signed in.');
  }

  return (
    <>
      <Header admin />
      <main className="login-shell">
        <Card className="login-card">
          <span className="kicker">Club member sign-in</span>
          <h1>Admin access</h1>
          <p>Sign in to manage the arcade competition.</p>
          <form onSubmit={handleSubmit}>
            <label>Username<Input name="name" autoComplete="username" required placeholder="Club member" /></label>
            <label>Password<Input name="password" type="password" autoComplete="current-password" required placeholder="Enter your password" /></label>
            {error && <p role="alert" className="error">{error}</p>}
            <Button className="btn btn-primary" disabled={busy}>
              {busy ? 'Signing in…' : 'Sign in'} <ArrowRight size={16} strokeWidth={1.5} />
            </Button>
          </form>
        </Card>
      </main>
      <Footer />
    </>
  );
}
