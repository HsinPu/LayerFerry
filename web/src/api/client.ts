export class ApiError extends Error {
  constructor(message: string, public status?: number) { super(message); this.name = 'ApiError'; }
}
export function errorMessage(body: unknown, fallback: string): string {
  if (body && typeof body === 'object' && 'error' in body) {
    const error = (body as { error: unknown }).error;
    if (error && typeof error === 'object' && 'message' in error && typeof error.message === 'string') return error.message;
  }
  return fallback;
}
export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, headers: { Accept: 'application/json' } });
  let body: unknown;
  try { body = await response.json(); } catch { throw new ApiError(`無法讀取伺服器回覆 (${response.status})`, response.status); }
  if (!response.ok) throw new ApiError(errorMessage(body, `HTTP ${response.status}`), response.status);
  return body as T;
}
