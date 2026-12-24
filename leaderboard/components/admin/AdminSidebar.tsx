import { Gamepad2, Trophy, Users, Zap, Clock, Building2, ListChecks, Coins } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { PlayerAvatar } from '@/components/shared/PlayerAvatar';
import type { AdminTab } from './types';

const competitionPages = [
  { id: 'departments', label: 'Departments', icon: Building2, description: 'Manage departments and their current standings' },
  { id: 'games', label: 'Games', icon: Gamepad2, description: 'Register games, set scoring rules and manage access' },
  { id: 'sessions', label: 'Sessions', icon: ListChecks, description: 'Game sessions and outcomes across all scoring periods' },
  { id: 'adjustments', label: 'Adjustments', icon: Coins, description: 'Manual point changes and competition resets' },
] as const;

const playerPages = [
  { id: 'overview', label: 'Overview', icon: Zap, description: 'Participants, challenges and recorded results' },
  { id: 'participants', label: 'Participants', icon: Users, description: 'Register and edit arcade participants' },
  { id: 'challenges', label: 'Challenges', icon: Gamepad2, description: 'Games and scoring rules' },
  { id: 'scores', label: 'Score management', icon: Trophy, description: 'Record results and correct points' },
  { id: 'history', label: 'Score history', icon: Clock, description: 'Initial awards and subsequent corrections' },
] as const;

export const adminPages = [...competitionPages, ...playerPages];

interface SidebarProps {
  admin: string;
  tab: AdminTab;
  onTabChange: (tab: AdminTab) => void;
}

export function AdminSidebar({ admin, tab, onTabChange }: SidebarProps) {
  function renderLink(page: typeof adminPages[number]) {
    const Icon = page.icon;
    const selected = tab === page.id;
    const className = selected ? 'side-link selected' : 'side-link';

    function handleClick() {
      onTabChange(page.id);
    }

    return (
      <Button variant="ghost" key={page.id} aria-current={selected ? 'page' : undefined} className={className} onClick={handleClick}>
        <Icon size={16} strokeWidth={1.5} />{page.label}
      </Button>
    );
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-heading">Competition</div>
      {competitionPages.map(renderLink)}
      <div className="sidebar-heading">Player records</div>
      {playerPages.map(renderLink)}
      <div className="sidebar-user">
        <PlayerAvatar name={admin} />
        <div><b>{admin}</b><small>Administrator</small></div>
      </div>
    </aside>
  );
}
