/** Minimum delay between backend status requests. */
export const STATUS_POLL_MIN_MS = 2 * 60_000;

/** Maximum delay between backend status requests. */
export const STATUS_POLL_MAX_MS = 5 * 60_000;

/** Maximum time the client waits for one backend job to finish. */
export const CLIENT_JOB_TIMEOUT_MS = 60 * 60_000;

/**
 * Choose the next status poll delay. The optional sample makes the function
 * deterministic for tests while normal callers use Math.random().
 */
export function randomStatusPollDelay(sample = Math.random()): number {
  const boundedSample = Math.min(Math.max(sample, 0), 0.999999999);
  return STATUS_POLL_MIN_MS + Math.floor(
    boundedSample * (STATUS_POLL_MAX_MS - STATUS_POLL_MIN_MS + 1),
  );
}

/** Sleep until the delay elapses, or return early when the request is aborted. */
export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    let timer: ReturnType<typeof setTimeout> | undefined;

    const done = () => {
      if (timer !== undefined) clearTimeout(timer);
      signal?.removeEventListener("abort", done);
      resolve();
    };

    if (signal?.aborted) {
      resolve();
      return;
    }
    timer = setTimeout(done, ms);
    signal?.addEventListener("abort", done, { once: true });
  });
}
