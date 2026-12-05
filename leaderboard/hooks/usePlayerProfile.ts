'use client';

import { useEffect, useState } from 'react';
import { getPlayerProfile } from '@/services/arcade';
import { errorMessage } from '@/lib/format';
import type { PlayerProfile } from '@/lib/types';

export function usePlayerProfile(id: string) {
  const [data, setData] = useState<PlayerProfile | null>(null);
  const [error, setError] = useState('');

  useEffect(function loadProfile() {
    let active = true;
    setData(null);
    setError('');

    async function refresh() {
      try {
        const profile = await getPlayerProfile(id);
        if (!active) return;
        setData(profile);
        setError('');
      } catch (error) {
        if (active) setError(errorMessage(error));
      }
    }

    void refresh();
    return function cleanup() {
      active = false;
    };
  }, [id]);

  return { data, error };
}
