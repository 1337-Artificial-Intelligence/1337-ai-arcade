'use client';

import Link from 'next/link';
import { useParams } from 'next/navigation';
import { ArrowLeft } from 'lucide-react';
import { Header } from '@/components/shared/Header';
import { Footer } from '@/components/shared/Footer';
import { ProfileDetails } from '@/components/profile/ProfileDetails';
import { usePlayerProfile } from '@/hooks/usePlayerProfile';

export default function PlayerPage() {
  const { id } = useParams<{ id: string }>();
  const { data, error } = usePlayerProfile(id);

  return (
    <>
      <Header />
      <main className="shell profile-shell">
        <Link className="back-link" href="/">
          <ArrowLeft size={16} strokeWidth={1.5} /> Back to leaderboard
        </Link>
        {error && <p className="error" role="alert">{error}</p>}
        {!data && !error && <div className="empty-panel">Loading player profile…</div>}
        {data && <ProfileDetails data={data} />}
      </main>
      <Footer />
    </>
  );
}
