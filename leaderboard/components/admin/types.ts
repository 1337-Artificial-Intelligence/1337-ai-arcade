import type { Participant, Challenge, Result, Game, Department } from '@/lib/types';

export type CompetitionTab = 'departments' | 'games' | 'sessions' | 'adjustments';
export type AdminTab = CompetitionTab | 'overview' | 'participants' | 'challenges' | 'scores' | 'history';
export type Editor =
  | { kind: 'department'; item?: Department }
  | { kind: 'game'; item?: Game }
  | { kind: 'adjustment'; item?: Department }
  | { kind: 'reset'; item?: never }
  | { kind: 'participant'; item?: Participant }
  | { kind: 'challenge'; item?: Challenge }
  | { kind: 'score'; item?: Result };

export type SaveAction = (body: Record<string, unknown>, message: string) => Promise<void>;
