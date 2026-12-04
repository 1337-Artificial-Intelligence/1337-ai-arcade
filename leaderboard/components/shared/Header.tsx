import Link from 'next/link';
import { Shield } from 'lucide-react';
import type { ReactNode } from 'react';

interface HeaderProps {
  admin?: boolean;
  action?: ReactNode;
}


export function Header({ admin = false, action }: HeaderProps) {
  const leaderboardClass = admin ? '' : 'nav-active';
  const adminClass = admin ? 'nav-active' : '';

  return (
    <header className="topbar">
      <div className="top-inner">
        <Link className="brand" href="/">
          <span className="brandmark" aria-hidden="true">AI</span>
          <span><b>1337 AI</b><small>Arcade</small></span>
        </Link>
        <nav aria-label="Main navigation">
          <Link className={leaderboardClass} href="/">Leaderboard</Link>
          <Link className={adminClass} href="/admin">
            <Shield size={16} strokeWidth={1.5} aria-hidden="true" />
            <span>Admin</span>
          </Link>
          {action}
        </nav>
      </div>
    </header>
  );
}
