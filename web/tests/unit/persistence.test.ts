import { afterEach, describe, expect, it, vi } from 'vitest';
import { SnapshotSaver } from '../../src/hooks/persistence';

afterEach(() => { vi.useRealTimers(); });
describe('conversation saving', () => {
  it('saves the newest quiet snapshot after the debounce interval', async () => {
    vi.useFakeTimers();
    const save = vi.fn(async (_value: number) => {});
    const saver = new SnapshotSaver(save, vi.fn());
    saver.schedule(1); await vi.advanceTimersByTimeAsync(100);
    saver.schedule(2); await vi.advanceTimersByTimeAsync(149);
    expect(save).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(save.mock.calls).toEqual([[2]]);
  });
  it('checkpoints continuous tokens even when quiet time never arrives', async () => {
    vi.useFakeTimers();
    const save = vi.fn(async (_value: number) => {});
    const saver = new SnapshotSaver(save, vi.fn());
    for (let token = 1; token <= 40; token++) {
      saver.schedule(token); await vi.advanceTimersByTimeAsync(50);
    }
    expect(save.mock.calls).toEqual([[20], [40]]);
    await saver.flush();
  });
  it('serializes slow writes and coalesces pending snapshots into the newest state', async () => {
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const save = vi.fn(async (value: number) => { if (value === 1) await gate; });
    const saver = new SnapshotSaver(save, vi.fn());
    saver.schedule(1); const saving = saver.flush();
    saver.schedule(2); saver.schedule(3);
    expect(save.mock.calls).toEqual([[1]]);
    release(); await saving;
    expect(save.mock.calls).toEqual([[1], [3]]);
    await saver.flush();
  });
  it('flushes pending work on demand without duplicate timer writes', async () => {
    vi.useFakeTimers();
    const save = vi.fn(async (_value: number) => {});
    const saver = new SnapshotSaver(save, vi.fn());
    saver.schedule(1); await saver.flush();
    await vi.advanceTimersByTimeAsync(1100);
    expect(save.mock.calls).toEqual([[1]]);
  });
  it('reports failed persistence and permits the next snapshot to be saved', async () => {
    const save = vi.fn(async (value: number) => { if (value === 1) throw new Error('quota'); });
    const onError = vi.fn(); const saver = new SnapshotSaver(save, onError);
    saver.schedule(1); await saver.flush();
    saver.schedule(2); await saver.flush();
    expect(onError).toHaveBeenCalledOnce();
    expect(save.mock.calls).toEqual([[1], [2]]);
  });
});
