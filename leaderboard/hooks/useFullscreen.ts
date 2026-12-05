'use client';

import { useEffect, useState } from 'react';

export function useFullscreen() {
  const [fullscreen, setFullscreen] = useState(false);

  useEffect(function watchFullscreen() {
    function handleChange() {
      setFullscreen(Boolean(document.fullscreenElement));
    }

    document.addEventListener('fullscreenchange', handleChange);
    return function cleanup() {
      document.removeEventListener('fullscreenchange', handleChange);
    };
  }, []);

  async function toggleFullscreen() {
    if (fullscreen) {
      if (document.fullscreenElement) await document.exitFullscreen();
      setFullscreen(false);
      return;
    }

    setFullscreen(true);
    try {
      await document.documentElement.requestFullscreen();
    } catch {
      // The CSS display mode also works without browser fullscreen support.
    }
  }

  return { fullscreen, toggleFullscreen };
}
