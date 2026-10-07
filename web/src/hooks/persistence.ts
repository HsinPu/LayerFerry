/** Save the newest snapshot after quiet time or a bounded streaming interval. */
export class SnapshotSaver<T> {
  private pending: T | undefined;
  private debounce: ReturnType<typeof setTimeout> | undefined;
  private deadline: ReturnType<typeof setTimeout> | undefined;
  private writing: Promise<void> | undefined;

  constructor(private save: (snapshot: T) => Promise<void>, private onError: (error: unknown) => void,
    private delayMs = 150, private maxWaitMs = 1000) {}

  schedule(snapshot: T) {
    this.pending = snapshot;
    clearTimeout(this.debounce);
    this.debounce = setTimeout(() => { void this.flush(); }, this.delayMs);
    this.deadline ??= setTimeout(() => { void this.flush(); }, this.maxWaitMs);
  }

  flush(): Promise<void> {
    clearTimeout(this.debounce); clearTimeout(this.deadline);
    this.debounce = this.deadline = undefined;
    if (this.writing) return this.writing;
    this.writing = this.writePending().finally(() => { this.writing = undefined; });
    return this.writing;
  }

  private async writePending() {
    while (this.pending !== undefined) {
      const snapshot = this.pending;
      this.pending = undefined;
      try { await this.save(snapshot); }
      catch (error) { this.onError(error); }
    }
  }
}
