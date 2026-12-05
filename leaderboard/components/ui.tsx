// Shared components now have their own files. New code imports them directly.
export { Header } from './shared/Header';
export { Footer } from './shared/Footer';
export { PlayerAvatar as Avatar } from './shared/PlayerAvatar';
export { Stat } from './shared/Stat';
export { formatPoints as fmt } from '@/lib/format';
