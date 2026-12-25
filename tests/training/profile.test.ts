import assert from 'node:assert/strict';
import test from 'node:test';
import { gpuZeroSamples } from '../../training/ui/RuntimeProfile';

const zero = { id: 1, t: 10, gpu: 0, status_time: 9, commands: 20, updates: 2 };
const next = { id: 2, t: 15, gpu: 72, status_time: 14, commands: 31, updates: 3 };

test('GPU 零值只在两份状态跨过采样时刻时列出增量，保留实测零进展', () => {
  const report = gpuZeroSamples([zero, next], 0, 15);
  assert.deepEqual(report, {
    samples: 2,
    zeros: 1,
    latest: [{ time: 10, progress: { seconds: 5, commands: 11, updates: 1 } }],
  });
  const idle = { ...next, commands: 20, updates: 2 };
  assert.deepEqual(gpuZeroSamples([zero, idle], 0, 10).latest[0].progress, {
    seconds: 5,
    commands: 0,
    updates: 0,
  });
});

test('缺测、停训、延迟、重复上报和回退的计数都不能冒充零进展', () => {
  for (const point of [
    { ...next, gap: true },
    { ...next, status_time: 9 },
    { ...next, status_time: 16 },
    { ...next, commands: 19 },
    { ...next, updates: 1 },
    { ...next, t: 28 },
    { ...next, t: 25, status_time: 25 },
    { id: 2, t: 15, gpu: 90 },
  ]) {
    assert.equal(gpuZeroSamples([zero, point], 0, 30).latest[0].progress, null);
  }
  assert.equal(gpuZeroSamples([zero], 0, 30).latest[0].progress, null);
});

test('按所选时段统计原始零值与有效采样，按时间倒序限量展示', () => {
  const series = Array.from({ length: 9 }, (_, id) => ({ id, t: id, gpu: 0 }));
  const report = gpuZeroSamples(
    [...series, { id: 9, t: 9, gpu: null }, { id: 10, t: 10, gpu: 0.01 }],
    1,
    10,
  );
  assert.equal(report.samples, 8);
  assert.equal(report.zeros, 7);
  assert.deepEqual(
    report.latest.map((row) => row.time),
    [8, 7, 6, 5, 4],
  );
});
