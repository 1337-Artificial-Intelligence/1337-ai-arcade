'use client';

import { useEffect, useState } from 'react';
import { getPlayerProfile } from '@/services/arcade';
import { errorMessage } from '@/lib/format';
import type { PlayerProfile } from '@/lib/types';

export function usePlayerProfile(id: string) {
  const [data, setData] = useState<PlayerProfile | null>(null);
  const [error, setError] = useState('');

  useEffect(function startPolling() {
    let active = true;
    let busy = false;
    setData(null);
    setError('');

    async function refresh() {
      if (busy) return;
      busy = true;
      try {
        const profile = await getPlayerProfile(id);
        if (!active) return;
        setData(profile);
        setError('');
      } catch (error) {
        if (active) setError(errorMessage(error));
      } finally {
        busy = false;
      }
    }

    void refresh();
    const timer = setInterval(refresh, 5000);
    return function stopPolling() {
      active = false;
      clearInterval(timer);
    };
  }, [id]);

  return { data, error };
}
