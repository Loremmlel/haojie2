import { number } from './charts';

type Pair = { games: number; roots: number; before: number | null; after: number | null };
type TargetPair = Omit<Pair, 'roots'> & { draws: number };
type Game = {
  game: number;
  kind: 'full' | 'endgame' | 'history';
  winner: 1 | 2 | 'draw';
  partial: boolean;
  positions: number;
  p1: number;
  brier: number;
  wrong99: number | null;
};
type Monitor = {
  games: number;
  recent: Game[];
  brier: number | null;
  saturated: number | null;
  wrong99: number | null;
  top4_share: number | null;
  live: { roots: number; v: number | null; q: number | null; gap: number | null };
  deep: Pair;
  first: Pair;
  teacher?: TargetPair;
  multistep?: TargetPair;
  calibration?: TargetPair;
  value_temperature?: number;
  consistency_target?: string;
  error: string | null;
};

const percent = (p: number | null) =>
  p == null ? '—' : `${number(100 * p, p > 0 && p < 0.001 ? 3 : 1)}%`;
const source = { full: '开局', endgame: '分叉', history: '历史' };
const result = { 1: '一号胜', 2: '二号胜', draw: '和棋' };

type Counts = {
  steps: number;
  clipped: number;
  terminal_samples: number;
  terminal_games: number;
  terminal_steps: number;
  single_game_steps: number;
};
const terms = [
  ['value', '价值合计'],
  ['terminal', '终局'],
  ['consistency', '在途一致性'],
  ['bootstrap', '截断自举'],
  ['gradient_norm', '裁剪前范数'],
] as const;
type Values = Record<(typeof terms)[number][0], number>;
type Learning = Counts & {
  sum: Values;
  interval: Counts & { unique_games: number; mean: Values | null; peak: Values | null };
};

const clipRate = (c: Counts) => percent(c.steps ? c.clipped / c.steps : null);
const updateRows: [string, (c: Counts) => string][] = [
  ['更新步数', (c) => number(c.steps, 0)],
  ['梯度裁剪率', clipRate],
  ['真值样本 / 批次', (c) => `${number(c.terminal_samples, 0)} / ${number(c.terminal_steps, 0)}`],
  ['批均真值局数', (c) => number(c.steps ? c.terminal_games / c.steps : null, 2)],
  ['真值单局率', (c) => percent(c.terminal_steps ? c.single_game_steps / c.terminal_steps : null)],
];

export function LearningDiagnostics({ data }: { data: Learning }) {
  const { interval } = data;
  return (
    <details className="evaluation learning-details">
      <summary>
        学习区间诊断{' '}
        <span>
          {interval.steps
            ? `最近 ${number(interval.steps, 0)} 步 · 裁剪 ${clipRate(interval)}`
            : '最近区间暂无更新'}
        </span>
      </summary>
      <div className="evaluation-table">
        <table aria-label="学习更新与真值来源">
          <thead>
            <tr>
              <th>更新统计</th>
              <th>最近区间</th>
              <th>本次启动</th>
            </tr>
          </thead>
          <tbody>
            {updateRows.map(([label, format]) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                <td>{format(interval)}</td>
                <td>{format(data)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="eval-foot">
        最近区间取自相邻两次状态刷新，真值来自 {number(interval.unique_games, 0)}{' '}
        局自然终局。批均按全部更新计算，单局率只看含真值的批次。
      </p>
      <div className="evaluation-table">
        <table aria-label="价值损失与梯度范数">
          <thead>
            <tr>
              <th>每步指标</th>
              <th>区间均值</th>
              <th>区间峰值</th>
              <th>本次均值</th>
            </tr>
          </thead>
          <tbody>
            {terms.map(([key, label]) => (
              <tr key={key}>
                <th scope="row">{label}</th>
                <td>{number(interval.mean?.[key], 5)}</td>
                <td>{number(interval.peak?.[key], 5)}</td>
                <td>{number(data.steps ? data.sum[key] / data.steps : null, 5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="eval-foot">
        按成功更新逐步平均，缺少监督的损失分项计零。梯度范数超过 1 时计入裁剪。
      </p>
    </details>
  );
}

type Props = {
  data: Monitor;
  compute?: {
    mixed_samples: number;
    consistency_samples: number;
    t4_samples?: number;
    t6_samples?: number;
  };
};

export function ValueMonitor({ data, compute }: Props) {
  const { live, recent, teacher, multistep } = data;
  const worst = recent.reduce<Game | undefined>(
    (a, b) => (!a || b.brier > a.brier ? b : a),
    undefined,
  );
  return (
    <section className="evaluation value-monitor" aria-labelledby="value-heading">
      <div className="evaluation-heading">
        <h2 id="value-heading">价值校准</h2>
        <span className="eval-meta">近 {data.games} 局自然终局 · 每局等权</span>
      </div>
      {data.games ? (
        <div className="value-metrics">
          <span title="预测胜分与终局结果的均方误差，越低越好">
            Brier 误差 <b>{number(data.brier, 4)}</b>
          </span>
          <span title="预期胜分至少 99% 或至多 1% 的位置占比">
            极端置信 <b>{percent(data.saturated)}</b>
          </span>
          <span title="以至少 99% 押中负方的位置占全部位置的比例，排除和棋">
            高置信判反 <b>{percent(data.wrong99)}</b>
          </span>
        </div>
      ) : (
        <p className="eval-empty">等待正式自对弈自然结束，截断和人工课程不计入误差。</p>
      )}
      {worst && (
        <details className="evaluation-games">
          <summary>
            逐局明细 · 误差最高 #{worst.game}（{number(worst.brier, 4)}）
          </summary>
          <div className="eval-foot">
            {data.top4_share != null && <>误差最高的四局占总误差 {percent(data.top4_share)}。 </>}
            按结束时间倒序，* 表示从旧保存点接手，仅统计接手后的预测。
          </div>
          <div className="evaluation-table value-games" tabIndex={0} aria-label="最近自然终局">
            <table>
              <thead>
                <tr>
                  <th>局号</th>
                  <th>结果</th>
                  <th>位置</th>
                  <th>一号均值</th>
                  <th>Brier</th>
                  <th>判反 ≥99%</th>
                </tr>
              </thead>
              <tbody>
                {recent.map((r) => (
                  <tr key={r.game}>
                    <th scope="row">
                      #{r.game}
                      {r.partial && '*'} · {source[r.kind]}
                    </th>
                    <td>{result[r.winner]}</td>
                    <td>{number(r.positions, 0)}</td>
                    <td>{percent(r.p1)}</td>
                    <td>{number(r.brier, 4)}</td>
                    <td>{percent(r.wrong99)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      <div className="evaluation-heading value-deep">
        <h2>深搜回传</h2>
        <span className="eval-meta">
          近 {number(live.roots, 0)} 根 · 决策方视角
          {data.value_temperature != null && <> · 叶估值温度 {number(data.value_temperature, 1)}</>}
        </span>
      </div>
      {live.roots ? (
        <div
          className="value-metrics"
          title="V 为搜前胜率减负率，Q 只平均本根新增模拟。下表仅比较已有真实结果的同一批根。"
        >
          <span>
            搜前 V <b>{number(live.v, 4)}</b>
          </span>
          <span>
            搜后 Q <b>{number(live.q, 4)}</b>
          </span>
          <span>
            平均 |Q − V| <b>{number(live.gap, 4)}</b>
          </span>
        </div>
      ) : (
        <p className="eval-empty">等待有实际模拟的深搜根。</p>
      )}
      {data.deep.roots > 0 && (
        <div className="evaluation-table">
          <table aria-label="同根终局误差对照">
            <thead>
              <tr>
                <th>同根对照</th>
                <th>局 / 根</th>
                <th>搜前 Brier</th>
                <th>搜后 Brier</th>
              </tr>
            </thead>
            <tbody>
              {(['deep', 'first'] as const).map((key) => (
                <tr key={key}>
                  <th
                    scope="row"
                    title={key === 'first' ? '每个单方回合首个学习根恰好是深搜的子集' : undefined}
                  >
                    {key === 'deep' ? '全部深搜' : '回合首根'}
                  </th>
                  <td>
                    {data[key].games} / {number(data[key].roots, 0)}
                  </td>
                  <td>{number(data[key].before, 4)}</td>
                  <td>{number(data[key].after, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {compute && teacher && (
        <>
          <div
            className="eval-foot"
            title="本次启动以来实际训练的一致性样本。每个时点单独计覆盖，同一行有多个深搜回传只计一次混合。"
          >
            深搜混合 {number(compute.mixed_samples, 0)} / {number(compute.consistency_samples, 0)}
            {compute.consistency_samples > 0 && (
              <>
                （{percent(compute.mixed_samples / compute.consistency_samples)}）
                {compute.t4_samples != null && compute.t6_samples != null && (
                  <>
                    {' '}
                    · t+4 覆盖 {percent(compute.t4_samples / compute.consistency_samples)} · t+6
                    覆盖 {percent(compute.t6_samples / compute.consistency_samples)}
                  </>
                )}
              </>
            )}
          </div>
          {(
            [
              ['混入深搜', teacher, '同一组未来时点，比较混入深搜 Q 前后。只统计实际混入的样本。'],
              [
                '延长回传',
                multistep,
                data.consistency_target?.startsWith('uniform_1_6')
                  ? '仅统计含 t+4 或 t+6 的行，比较只用 t+2 和等权使用 t+1 至 t+6 可用估值。'
                  : '保持抽样时的深搜比例，比较只用 t+2 和加入 t+4 或 t+6 后的目标。',
              ],
              [
                '在途校准',
                data.calibration,
                '标准开局学习席同一批抽样，比较校准网络预测前后。和棋概率、深搜 Q 与混合比例不变。',
              ],
            ] as const
          ).map(
            ([name, pair, help]) =>
              pair &&
              pair.games > 0 && (
                <div key={name} className="eval-foot" title={help + '近 64 局自然终局逐局等权。'}>
                  {name} · {pair.games} 局 {number(pair.draws, 0)} 次抽样 · Brier{' '}
                  {number(pair.before, 4)} → {number(pair.after, 4)}
                </div>
              ),
          )}
        </>
      )}
      {data.error && <p className="eval-error">逐局监控记录写入失败，{data.error}</p>}
    </section>
  );
}
