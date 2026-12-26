/** 交互式或单命令无界面对局；JSON 命令覆盖全部引擎能力。 */
import { gunzipSync } from 'node:zlib';
import { createInterface } from 'node:readline';
import { stdin, stdout } from 'node:process';
import { existsSync, readFileSync, writeFileSync, renameSync, mkdirSync } from 'node:fs';
import { dirname, relative } from 'node:path';
import { Arena } from '../../src/match/arena';
import type { ArenaEntry } from '../../src/match/arena';
import { serializeSession } from '../../src/engine';
import { candidateGroups } from '../../src/ai/planning/candidates';
import { imagined, observe } from '../../src/ai/observation';
import { commandError } from '../../src/engine/commands/game';
import type { Command } from '../../src/engine/types';
import { validMatch } from '../../src/match/settings';
import { render, describe, actions } from './cli/render';
import { replayTranscript, prepareTranscript, appendEntry } from './cli/transcript';

const args = process.argv.slice(2);
function flag(name: string, fallback?: string) {
  const at = args.indexOf('--' + name);
  return at < 0 ? fallback : args[at + 1];
}
function integer(name: string, fallback: number, min: number, max: number) {
  const n = Number(flag(name, String(fallback)));
  if (!Number.isSafeInteger(n) || n < min || n > max)
    throw new Error(`--${name} 必须是 ${min}..${max} 的整数`);
  return n;
}
const replay = flag('replay');
if (replay) {
  const data = readFileSync(replay);
  const result = replayTranscript(
    replay.endsWith('.gz') ? gunzipSync(data).toString('utf8') : data.toString('utf8'),
  );
  console.log(`回放 ${result.commands} 条命令全部匹配\n${render(result.state)}`);
  process.exit(0);
}
const save = flag('save', 'artifacts/cli-session.json')!,
  record = flag('record', save.replace(/\.json$/, '') + '.jsonl')!;
const match = {
  mode: 'ai' as const,
  rules: flag('rules', 'classic'),
  human: integer('human', 1, 1, 2),
  difficulty: flag('difficulty', 'hard'),
};
if (!validMatch(match))
  throw new Error(
    'difficulty 必须为 easy / medium / hard / extreme；rules 必须为 classic / shrine',
  );
const source = flag(
  'load',
  args.includes('--new') ? undefined : existsSync(save) ? save : undefined,
);
const temporary = save + '.tmp';
if (
  !relative(save, record) ||
  !relative(temporary, record) ||
  (source && (!relative(source, record) || !relative(source, temporary)))
)
  throw new Error('存档、回放与临时写入路径不能重叠。');
const arena = source
  ? new Arena(readFileSync(source, 'utf8'))
  : Arena.create(integer('seed', 20260907, 1, 4294967295), match);
const mode = flag('mode', flag('ms') ? 'timed' : undefined);
if (mode !== undefined && mode !== 'work' && mode !== 'timed')
  throw new Error('--mode 必须为 work / timed');
const limits: Partial<import('../../src/ai/types').SearchLimits> = {
  ...(mode ? { mode } : {}),
  ...(flag('nodes') ? { simulations: integer('nodes', 800, 40, 100000) } : {}),
  ...(flag('ms') ? { milliseconds: integer('ms', 1000, 10, 100000) } : {}),
  trace: true,
};
function persist() {
  mkdirSync(dirname(save), { recursive: true });
  writeFileSync(temporary, serializeSession(arena.session));
  renameSync(temporary, save);
}
function log(entry: ArenaEntry) {
  appendEntry(record, entry);
}
function startRecord() {
  prepareTranscript(record, arena.session, args.includes('--new'));
}
const help = `show | actions ID | legal [ID] | go (AI直到轮到人类) | step (AI一步) | save | quit
choose-shrine PLAYER KIND [odd|even] | finish-shrine-setup | activate-aura CARD
extra-summon [ultimate|normal] | choose-summons INDEX1 INDEX2 (0起) | clock TARGET | shatter UNIT TARGET
synthesize RECIPE MATERIAL1 MATERIAL2 MATERIAL3 [X Y] | skip-synthesis
summon [ultimate] | begin | deploy CARD X Y [charge] | move UNIT X Y | attack UNIT TARGET [up|down|left|right]
charge UNIT attack/move/skill | cast CARD TARGET | equip CARD TARGET | finish UNIT | react TARGET | end
复杂技能直接输入JSON，例如 {"type":"skill","unitId":"u8","targetId":"u9","x":5,"y":6}
--new --rules classic|shrine --seed N --human 1|2 --difficulty hard --save FILE；--command '指令' 可逐条无交互操作。
--mode work|timed；extreme 每次行动默认限时 5 秒，其他档默认固定工作量。--ms 启用 timed，可用 --mode work 覆盖。
--replay FILE.jsonl 重放并逐步核对指纹。legal只是候选，不限制原始JSON的合法操作。`;
function parse(line: string): Command {
  if (line.startsWith('{')) return JSON.parse(line);
  const parts = line.split(/\s+/);
  const [type, a, b, c, d] = parts;
  switch (type) {
    case 'choose-shrine':
      return {
        type,
        player: Number(a) as 1 | 2,
        shrineKind: b as Command['shrineKind'],
        parity: c as Command['parity'],
      };
    case 'finish-shrine-setup':
      return { type };
    case 'activate-aura':
      return { type, cardId: a };
    case 'extra-summon':
      return { type, ultimate: a !== 'normal' };
    case 'choose-summons':
      return { type, offerIndices: [Number(a), Number(b)] };
    case 'clock':
      return { type, targetId: a };
    case 'shatter':
      return { type, unitId: a, targetId: b };
    case 'skip-synthesis':
      return { type: 'skip-synthesis' };
    case 'synthesize':
      return {
        type: 'synthesize',
        recipeId: parts[1],
        materialIds: parts.slice(2, 5),
        ...(parts[5] && parts[6] ? { x: Number(parts[5]), y: Number(parts[6]) } : {}),
      };
    case 'summon':
      return { type, ultimate: a === 'ultimate' };
    case 'begin':
    case 'end':
      return { type };
    case 'deploy':
      return { type, cardId: a, x: Number(b), y: Number(c), charge: d === 'charge' };
    case 'move':
      return { type, unitId: a, x: Number(b), y: Number(c) };
    case 'attack':
      return {
        type,
        unitId: a,
        targetId: b,
        ...(c
          ? ['heal', 'damage'].includes(c)
            ? { mode: c }
            : { direction: c as Command['direction'] }
          : {}),
      };
    case 'charge':
      return { type, unitId: a, mode: b };
    case 'cast':
    case 'equip':
      return { type, cardId: a, targetId: b };
    case 'finish':
      return { type: 'finish-mode', unitId: a };
    case 'react':
      if (a === 'pull') return { type, mode: 'pull' };
      return { type, ...(b ? { x: Number(a), y: Number(b) } : { targetId: a }) };
    default:
      throw new Error('未知命令，输入 help。');
  }
}
function run(line: string): boolean {
  if (line === 'quit') return false;
  if (line === 'help') {
    console.log(help);
    return true;
  }
  if (line === 'show') {
    console.log(render(arena.session.present));
    return true;
  }
  if (line === 'save') {
    persist();
    console.log(save);
    return true;
  }
  if (line.startsWith('actions')) {
    console.log(actions(arena.session.present, line.split(/\s+/)[1]));
    return true;
  }
  if (line.startsWith('legal')) {
    const id = line.split(/\s+/)[1],
      s = arena.session.present;
    let n = 0;
    // 生成候选只用公开观察，最终显示前由本地规则复核实际合法性。
    const position = imagined(observe(s));
    for (const g of candidateGroups(position, arena.session.match?.difficulty ?? 'hard'))
      for (const c of g.commands)
        if ((!id || id === c.unitId || id === c.cardId) && !commandError(s, c)) {
          console.log(describe(s, c), JSON.stringify(c));
          if (++n >= 150) return true;
        }
    return true;
  }
  if (line === 'go' || line === 'step') {
    let count = 0;
    while (arena.computerTurn && count++ < (line === 'step' ? 1 : 200)) {
      const before = arena.session.present,
        t = performance.now(),
        entry = arena.step(limits)!;
      log(entry);
      persist();
      console.log(
        `AI P${entry.owner} ${describe(before, entry.command)} (${Math.round(performance.now() - t)}ms; 深${entry.decision?.stats.depth}; ${entry.decision?.stats.simulations}模拟; 回应候选${entry.decision?.stats.replyCandidates ?? 0}; ${entry.decision?.stats.cached ? '缓存' : (entry.decision?.stats.mode ?? '即时')})`,
      );
    }
    if (count >= 200) console.log('达到200条安全上限，局面已保存，未静默跳过。');
  } else {
    const entry = arena.play(parse(line));
    log(entry);
    persist();
    console.log(entry.events.map((e) => e.text ?? `${e.type}${e.amount ?? ''}`).join(' · '));
  }
  console.log(render(arena.session.present));
  return true;
}
{
  startRecord();
  // 读取原路径时保持源文件不变，尤其不能仅因查看就把旧 v2 的悔棋历史转存丢失。
  if (!source || relative(source, save)) persist();
  const single = flag('command');
  if (single) run(single);
  else {
    console.log(help + '\n' + render(arena.session.present));
    const rl = createInterface({ input: stdin, output: stdout, terminal: stdin.isTTY });
    for await (const line of rl) {
      try {
        if (!run(line.trim())) break;
      } catch (e) {
        console.error(e instanceof Error ? e.message : e);
      }
      if (stdin.isTTY) stdout.write('浩劫> ');
    }
    rl.close();
  }
}
