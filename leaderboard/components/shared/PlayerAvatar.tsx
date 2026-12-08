import { Avatar, AvatarFallback } from '@/components/ui/avatar';

interface PlayerAvatarProps {
  name: string;
  id?: number;
  large?: boolean;
}

export function PlayerAvatar({ name, id = 0, large = false }: PlayerAvatarProps) {
  const sizeClass = large ? 'avatar-large' : '';
  const initials = name.slice(0, 2).toUpperCase();

  return (
    <Avatar className={`avatar avatar-${id % 5} ${sizeClass}`} aria-hidden="true">
      <AvatarFallback className="avatar-initials">{initials}</AvatarFallback>
    </Avatar>
  );
}
