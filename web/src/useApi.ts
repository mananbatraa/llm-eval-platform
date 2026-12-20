import { useCallback, useEffect, useRef, useState } from "react";

export interface ApiState<T> {
  data: T | undefined;
  error: Error | undefined;
  loading: boolean;
  reload: () => void;
}

export interface PollOptions<T> {
  ms: number;
  /** keep polling while this returns true for the latest data */
  while: (data: T) => boolean;
}

/**
 * Fetch on mount and whenever `key` changes (null = don't fetch); aborts stale requests.
 * With `poll`, re-fetches every `poll.ms` while `poll.while(data)` holds, e.g. while a run
 * is still executing.
 */
export function useApi<T>(
  key: string | null,
  fetcher: (signal: AbortSignal) => Promise<T>,
  poll?: PollOptions<T>,
): ApiState<T> {
  const fetcherRef = useRef(fetcher);
  const [state, setState] = useState<{ data?: T; error?: Error; loading: boolean; key: string | null }>({
    loading: key !== null,
    key,
  });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    fetcherRef.current = fetcher;
  });

  useEffect(() => {
    if (key === null) return;
    const ctrl = new AbortController();
    fetcherRef.current(ctrl.signal).then(
      (data) => setState({ data, loading: false, key }),
      (error: unknown) => {
        if (ctrl.signal.aborted) return;
        const err = error instanceof Error ? error : new Error(String(error));
        setState((s) => ({ ...s, error: err, loading: false, key }));
      },
    );
    return () => ctrl.abort();
  }, [key, tick]);

  const data = state.data;
  const keepPolling = data !== undefined && !!poll?.while(data);
  const pollMs = poll?.ms;
  useEffect(() => {
    if (!keepPolling || !pollMs) return;
    const id = setTimeout(() => setTick((t) => t + 1), pollMs);
    return () => clearTimeout(id);
  }, [keepPolling, pollMs, data]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const stale = state.key !== key;
  return {
    data: stale ? undefined : state.data,
    error: stale ? undefined : state.error,
    loading: stale || state.loading,
    reload,
  };
}
