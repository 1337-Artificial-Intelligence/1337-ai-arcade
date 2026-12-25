export class InputError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.status = status;
  }
}

export function fail(message: string, status = 400): never {
  throw new InputError(message, status);
}

export function str(value: unknown, label: string, max = 80, optional = false): string {
  if (typeof value !== 'string') return fail(`${label} is required.`);
  const text = value.trim();
  if ((!optional && !text) || text.length > max) {
    return fail(`${label} must be ${optional ? 'at most' : 'between 1 and'} ${max} characters.`);
  }
  return text;
}

export function num(value: unknown, label: string, min = 0, max = 1000000): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) {
    return fail(`${label} must be an integer from ${min} to ${max}.`);
  }
  return value;
}

export function flag(value: unknown): number {
  if (typeof value !== 'boolean') return fail('Invalid enabled status.');
  return Number(value);
}

export function id(value: unknown) {
  return num(value, 'ID', 1, Number.MAX_SAFE_INTEGER);
}

