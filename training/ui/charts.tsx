import { useEffect, useMemo, useRef, useState } from 'react';

export type Point = {
  id: number;
  t: number;
  gap?: boolean;
  status_time?: number;
  commands?: number;
  updates?: number;
  [key: string]: number | boolean | null | undefined;
};
export type Series = { key: string; label: string; color: string };
type Sample = { t: number; raw: number; value: number } | null;

// 驱动提供的读写忙碌时间与相对峰值带宽不可互换，跨设备续训也分开画线。
export const memoryActivity: Series[] = [
  { key: 'vram_busy', label: '显存忙碌', color: 'var(--gold)' },
  { key: 'vram_bandwidth', label: '带宽占用', color: 'var(--ink)' },
];

/** 按真实时间间隔平滑；缺测和运行边界不连接。 */
export function smooth(points: Point[], key: string, seconds: number): Sample[] {
  const result: Sample[] = [];
  let last: { t: number; value: number } | undefined;
  for (const p of points) {
    if (p.gap) {
      result.push(null);
      last = undefined;
      continue;
    }
    const raw = p[key];
    if (typeof raw !== 'number' || !Number.isFinite(raw)) continue;
    if (last && p.t - last.t > 15) {
      result.push(null);
      last = undefined;
    }
    const alpha = !last || seconds === 0 ? 1 : 1 - Math.exp(-(p.t - last.t) / seconds);
    const value = last ? last.value + alpha * (raw - last.value) : raw;
    result.push({ t: p.t, raw, value });
    last = { t: p.t, value };
  }
  return result;
}

/** 分段三次 Hermite 曲线；相邻区间同号时限制斜率，避免制造峰值。 */
export function curve(points: [number, number][]): string {
  if (!points.length) return '';
  if (points.length === 1) return `M${points[0].join(',')}h0.01`;
  const slopes = points.slice(1).map((p, i) => (p[1] - points[i][1]) / (p[0] - points[i][0] || 1));
  const tangents = points.map((_, i) =>
    i === 0
      ? slopes[0]
      : i === points.length - 1
        ? slopes[i - 1]
        : slopes[i - 1] * slopes[i] <= 0
          ? 0
          : (2 * slopes[i - 1] * slopes[i]) / (slopes[i - 1] + slopes[i]),
  );
  return points.slice(1).reduce(
    (path, p, i) => {
      const a = points[i],
        dx = (p[0] - a[0]) / 3;
      return `${path}C${a[0] + dx},${a[1] + dx * tangents[i]} ${p[0] - dx},${p[1] - dx * tangents[i + 1]} ${p[0]},${p[1]}`;
    },
    `M${points[0].join(',')}`,
  );
}

export const number = (value: number | undefined | null, digits = 1) =>
  value == null || !Number.isFinite(value)
    ? '—'
    : new Intl.NumberFormat('zh-CN', { maximumFractionDigits: digits }).format(value);

const clock = (t: number, seconds = false) =>
  new Date(t * 1000).toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    ...(seconds ? { second: '2-digit' as const } : {}),
  });

export function readSample<T extends { t: number }>(samples: (T | null)[], target: number | null) {
  if (target == null) {
    for (let i = samples.length - 1; i >= 0; i--) {
      const item = samples[i];
      if (item) return item;
    }
    return;
  }
  let best: T | undefined;
  for (const p of samples) {
    if (!p) continue;
    if (!best || Math.abs(p.t - target) < Math.abs(best.t - target)) best = p;
  }
  return best && Math.abs(best.t - target) <= 15 ? best : undefined;
}

export function Chart({
  title,
  subtitle,
  points,
  series,
  seconds,
  raw,
  unit = '',
  ceiling,
  cursor,
  onCursorChange: setCursor,
  showTooltip,
}: {
  title: string;
  subtitle?: string;
  points: Point[];
  series: Series[];
  seconds: number;
  raw: boolean;
  unit?: string;
  ceiling?: number;
  cursor: number | null;
  onCursorChange: (cursor: number | null) => void;
  showTooltip: boolean;
}) {
  const container = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 520, height: 175 });
  const [hidden, setHidden] = useState<string[]>([]);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const nextWidth = Math.max(240, Math.round(entry.contentRect.width));
      const measuredHeight = Math.round(entry.contentRect.height);
      const nextHeight = measuredHeight >= 110 ? Math.min(320, measuredHeight) : 175;
      setSize((prev) =>
        prev.width === nextWidth && prev.height === nextHeight
          ? prev
          : { width: nextWidth, height: nextHeight },
      );
    });
    if (container.current) observer.observe(container.current);
    return () => observer.disconnect();
  }, []);

  const data = useMemo(
    () => series.map((s) => ({ ...s, samples: smooth(points, s.key, seconds) })),
    [points, series, seconds],
  );
  const { visible, hasValues, max } = useMemo(() => {
    const visible = data.filter((s) => !hidden.includes(s.key));
    // 24 小时的四组原始线和趋势线最多有 138240 个值，不能一起展开成函数参数。
    let peak = 0;
    let hasValues = false;
    for (const { samples } of visible) {
      for (const p of samples) {
        if (!p) continue;
        hasValues = true;
        peak = Math.max(peak, p.value, raw ? p.raw : 0);
      }
    }
    const target = (peak || 1) * 1.1;
    const step = 10 ** Math.floor(Math.log10(target)) / 2;
    return { visible, hasValues, max: ceiling || (peak ? Math.ceil(target / step) * step : 1) };
  }, [data, hidden, raw, ceiling]);
  const start = points[0]?.t || 0;
  const end = Math.max(points.at(-1)?.t || 0, start + 1);
  const { width, height } = size;
  const left = 42;
  const right = width - 10;
  const bottom = height - 22;
  const topPad = 10;
  const x = (t: number) => left + ((t - start) / (end - start)) * (right - left);
  const y = (v: number) => bottom - (Math.max(0, v) / max) * (bottom - topPad);
  const paths = (samples: Sample[], original: boolean) => {
    const groups: [number, number][][] = [[]];
    const stride = Math.max(1, Math.ceil(samples.length / 600));
    samples.forEach((p, i) => {
      if (!p) {
        if (groups.at(-1)!.length) groups.push([]);
      } else if (i % stride === 0 || i === samples.length - 1)
        groups.at(-1)!.push([x(p.t), y(original ? p.raw : p.value)]);
    });
    return groups
      .filter((g) => g.length)
      .map((g) => (original ? `M${g.map((p) => p.join(',')).join('L')}` : curve(g)));
  };
  const activeTime = cursor == null ? null : start + cursor * (end - start);
  const readings = new Map(data.map((s) => [s.key, readSample(s.samples, activeTime)]));

  return (
    <section className="chart-panel" aria-label={title}>
      <div className="chart-heading">
        <div className="chart-title-row">
          <h2>{title}</h2>
          {subtitle && <span className="chart-sub">{subtitle}</span>}
        </div>
        <span className="unit">
          {activeTime != null && hasValues ? clock(activeTime, true) : unit}
        </span>
      </div>
      <div className="legend">
        {data.map((s) => {
          const read = readings.get(s.key)?.value;
          return (
            <button
              key={s.key}
              type="button"
              aria-pressed={!hidden.includes(s.key)}
              onClick={() =>
                setHidden((v) => (v.includes(s.key) ? v.filter((k) => k !== s.key) : [...v, s.key]))
              }
            >
              <i style={{ background: s.color }} />
              {s.label}
              <strong>{number(read, 3)}</strong>
            </button>
          );
        })}
      </div>
      <div
        className="plot"
        ref={container}
        tabIndex={0}
        role="group"
        aria-label={`${title}，左右方向键查看观测，Escape 退出`}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setCursor(Math.max(0, Math.min(1, (e.clientX - box.left - left) / (right - left))));
        }}
        onPointerLeave={() => setCursor(null)}
        onBlur={() => setCursor(null)}
        onKeyDown={(e) => {
          if (e.key === 'Escape' && cursor != null) {
            e.stopPropagation();
            setCursor(null);
          }
          if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
            e.preventDefault();
            const step = e.key === 'ArrowLeft' ? -0.025 : 0.025;
            setCursor(Math.max(0, Math.min(1, (cursor ?? 1) + step)));
          }
        }}
      >
        <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
          {[0, 1, 2, 3, 4].map((i) => (
            <g key={i}>
              <line
                x1={left}
                x2={right}
                y1={y((max * i) / 4)}
                y2={y((max * i) / 4)}
                className="grid-line"
              />
              <text x={left - 8} y={y((max * i) / 4) + 3.5} textAnchor="end">
                {number((max * i) / 4, max < 1 ? 4 : 2)}
              </text>
            </g>
          ))}
          {[0, 0.5, 1].map((f) => (
            <text
              key={f}
              x={x(start + f * (end - start))}
              y={height - 4}
              textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}
            >
              {points.length ? clock(start + f * (end - start), end - start < 120) : '—'}
            </text>
          ))}
          {visible.map((s) => (
            <g key={s.key}>
              {raw &&
                paths(s.samples, true).map((d, i) => (
                  <path key={`r${i}`} d={d} stroke={s.color} className="raw-line" />
                ))}
              {paths(s.samples, false).map((d, i) => (
                <path key={i} d={d} stroke={s.color} className="trend-line" />
              ))}
            </g>
          ))}
          {activeTime != null && (
            <line
              x1={x(activeTime)}
              x2={x(activeTime)}
              y1={topPad}
              y2={bottom}
              className="cursor-line"
            />
          )}
        </svg>
        {!hasValues && (
          <div className="chart-empty">
            {points.length ? '该阶段尚无有效观测' : '开始训练后，曲线将在这里生长'}
            <small>仅展示真实采样</small>
          </div>
        )}
        {showTooltip && activeTime != null && hasValues && (
          <div
            className="chart-tooltip"
            style={{ left: Math.max(8, Math.min(width - 190, x(activeTime) + 12)) }}
          >
            <strong>{clock(activeTime, true)} · 原始 / 趋势</strong>
            {visible.map((s) => {
              const nearest = readings.get(s.key);
              return (
                <div key={s.key}>
                  {s.label}
                  <b>{nearest ? `${number(nearest.raw, 3)} / ${number(nearest.value, 3)}` : '—'}</b>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
