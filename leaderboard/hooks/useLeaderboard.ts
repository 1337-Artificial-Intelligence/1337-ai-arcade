"use client";

import { useEffect, useState } from 'react';
import { getLeaderboard } from '@/services/arcade';
import { errorMessage } from '@/lib/format';
import type { PublicData } from '@/lib/types';

const EMPTY_DATA: PublicData = { players: [], challenges: [], updatedAt: '' };

export function useLeaderboard() {
  const [data, setData] = useState(EMPTY_DATA);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(function loadOnMount() {
    let active = true;

    async function load() {
      try {
        const next = await getLeaderboard();
        if (active) setData(next);
      } catch (error) {
        if (active) setError(errorMessage(error));
      } finally {
        if (active) setLoading(false);
      }
    }

    void load();
    return function cleanup() { active = false; };
  }, []);

  return { data, loading, error };
}
