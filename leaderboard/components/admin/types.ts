import type { Participant, Challenge, Result } from '@/lib/types';

export type AdminTab = 'overview' | 'participants' | 'challenges' | 'scores' | 'history';
export type Editor =
  | { kind: 'participant'; item?: Participant }
  | { kind: 'challenge'; item?: Challenge }
  | { kind: 'score'; item?: Result };

export type SaveAction = (body: Record<string, unknown>, message: string) => Promise<void>;
