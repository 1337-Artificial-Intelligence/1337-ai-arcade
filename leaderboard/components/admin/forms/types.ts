import type { SaveAction } from '../types';

export interface CommonFormProps {
  busy: boolean;
  error: string;
  onClose: () => void;
  save: SaveAction;
}
