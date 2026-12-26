import { useEffect, useMemo, useRef, useState } from 'react';
import type { ActionSpec, Command, GamePosition, Reaction } from '../../../engine';
import {
  actionError,
  allPieces,
  cardActions,
  canChooseSummon,
  commandSummonPool,
  landmarkAt,
  occupants,
  queryCommandError,
  reactionAction,
  targetAt,
  unitActions,
} from '../../../engine';
import type { Intent, SelectionPoint, TargetLayer } from './selection';
import { advanceIntent, canChoose, commandFor, stackTargets, startIntent } from './selection';

interface InteractionSource {
  state: GamePosition;
  current: () => GamePosition;
  /** 本地适配器同步返回提交后的局面；受控适配器在宿主更新前返回 null。 */
  submit: (c: Command) => GamePosition | null;
  commandBlock: (c: Command) => string | null;
  notify: (message: string) => void;
  ownsReaction: boolean;
  canChooseCards: boolean;
  beforeSelection?: () => void;
  /** 仅受控更新使未完成选点失效；本地连招保留原语义。 */
  revision?: number;
}

/** 两种局面来源共用一个交互控制器，不持有 Session、随机源、传输或历史。 */
export function useGameInteraction(source: InteractionSource) {
  const latest = useRef(source);
  latest.current = source;
  const scope = useRef<HTMLDivElement>(null);
  const [intent, setIntent] = useState<Intent>({ kind: 'none' });
  // 反应自动进入选点，只有本次队首可沿用玩家显式选中的地标层。
  const [landmarkReaction, setLandmarkReaction] = useState<Reaction>();
  const [stackChoice, setStackChoice] = useState<{
    state: GamePosition;
    targets: ReturnType<typeof stackTargets>;
  } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [cardId, setCardId] = useState<string | null>(null);
  const [choiceCommand, setChoiceCommand] = useState<Command | null>(null);
  const revision = useRef(source.revision);
  const s = source.state;
  const hand = s.hands[s.active];
  const unit = allPieces(s).find((u) => u.id === selectedId);
  const card = hand.find((c) => c.id === cardId);
  const reaction = s.pending[0];
  const activeIntent: Intent = !reaction
    ? intent
    : source.ownsReaction
      ? startIntent(reactionAction(s)!, landmarkReaction === reaction ? 'landmark' : 'unit')
      : { kind: 'none' };
  const actions = useMemo(
    () =>
      (card ? cardActions(s, card) : unit ? unitActions(s, unit) : []).filter(
        (a) => !source.commandBlock(a.command),
      ),
    [s, card, unit, source.commandBlock],
  );
  const endError = source.commandBlock({ type: 'end' }) ?? queryCommandError(s, { type: 'end' });
  const stack =
    stackChoice?.state === s &&
    activeIntent.kind === 'select' &&
    !source.commandBlock(activeIntent.draft)
      ? stackChoice.targets
      : null;
  useEffect(() => {
    if (!source.ownsReaction) setLandmarkReaction(undefined);
  }, [source.ownsReaction]);
  useEffect(() => {
    if (!stack && stackChoice) setStackChoice(null);
  }, [stack, stackChoice]);
  useEffect(() => {
    if (source.revision === undefined || source.revision === revision.current) return;
    revision.current = source.revision;
    reset();
    setSelectedId((id) => (allPieces(source.state).some((u) => u.id === id) ? id : null));
  }, [source.revision, source.state]);

  function cancel() {
    setIntent({ kind: 'none' });
    setLandmarkReaction(undefined);
    setStackChoice(null);
    setCardId(null);
  }
  function setTargetLayer(layer: TargetLayer) {
    if (reaction) {
      if (source.ownsReaction) setLandmarkReaction(layer === 'landmark' ? reaction : undefined);
    } else setIntent((i) => (i.kind === 'select' ? { ...i, targetLayer: layer } : i));
  }
  function reset() {
    cancel();
    setChoiceCommand(null);
  }
  function run(c: Command, choiceConfirmed = false) {
    const api = latest.current;
    const blocked = api.commandBlock(c);
    if (blocked) {
      api.notify(blocked);
      return;
    }
    try {
      const before = api.current();
      // 自选对话框确认后仍须按当前局面校验权限，包括选择保留随机时。
      if (
        !choiceConfirmed &&
        api.canChooseCards &&
        commandSummonPool(before, c) &&
        canChooseSummon(before)
      ) {
        setChoiceCommand(c);
        return;
      }
      const next = api.submit(c);
      api.notify('');
      cancel();
      if (c.type === 'end' || c.type === 'begin') setSelectedId(null);
      // 只有本地来源同步返回结果；远程交互不能猜测权威结果。
      if (!next) return;
      if (c.type === 'deploy' || c.type === 'synthesize')
        setSelectedId(next.events.find((e) => e.type === 'spawn')?.unitId ?? null);
      const id = c.unitId ?? (c.type === 'react' ? before.pending[0]?.source.id : undefined);
      const u = allPieces(next).find((u) => u.id === id);
      if (u && !next.pending.length && (u.mode === 'attack' || u.mode === 'move')) {
        const a = unitActions(next, u).find((a) => a.id === u.mode);
        if (a && !actionError(next, a)) setIntent(startIntent(a));
      }
    } catch (e) {
      api.notify(e instanceof Error ? e.message : '操作失败，当前局面没有改变。');
    }
  }
  function chooseAction(a: ActionSpec) {
    const api = latest.current;
    if (api.commandBlock(a.command)) return;
    const error = actionError(api.current(), a);
    if (error) {
      api.notify(error);
      return;
    }
    if (!a.steps.length) run(a.command);
    else {
      api.beforeSelection?.();
      setIntent(startIntent(a));
    }
  }
  function chooseCard(id: string) {
    const api = latest.current,
      state = api.current();
    if (state.pending.length || !api.canChooseCards) return;
    const c = state.hands[state.active].find((v) => v.id === id);
    if (!c) return;
    setCardId(id);
    setSelectedId(null);
    setIntent({ kind: 'none' });
    const candidates = cardActions(state, c);
    if (
      candidates.length === 1 &&
      candidates[0].steps.length &&
      !api.commandBlock(candidates[0].command) &&
      !actionError(state, candidates[0])
    )
      setIntent(startIntent(candidates[0]));
  }
  function onCell(p: SelectionPoint) {
    const api = latest.current,
      state = api.current();
    if (s !== state) return;
    if (activeIntent.kind === 'none') {
      const land = landmarkAt(state, p);
      const stack = [...occupants(state, p), ...(land ? [land] : [])];
      if (stack.length > 1) {
        const idx = stack.findIndex((u) => u.id === selectedId);
        setSelectedId(stack[(idx + 1) % stack.length].id);
      } else setSelectedId(stack[0]?.id ?? targetAt(state, p)?.id ?? null);
      setCardId(null);
      return;
    }
    const blocked = api.commandBlock(activeIntent.draft);
    if (blocked) {
      api.notify(blocked);
      return;
    }
    const options = stackTargets(state, activeIntent, p);
    if (options.length > 1) {
      setStackChoice({ state, targets: options });
      return;
    }
    const point = options[0]?.point ?? p;
    if (!canChoose(state, activeIntent, point)) {
      const c = commandFor(state, activeIntent, point);
      const error = c ? queryCommandError(state, c) : null;
      api.notify(error ?? '请选择高亮目标；技能的选点顺序显示在棋盘上方。');
      return;
    }
    const c = commandFor(state, activeIntent, point);
    if (c) run(c);
    else setIntent(advanceIntent(activeIntent, point, state));
  }
  return {
    scope,
    state: s,
    intent,
    activeIntent,
    selectedId,
    cardId,
    actions,
    endError,
    choiceCommand,
    setSelectedId,
    setIntent,
    setTargetLayer,
    cancel,
    reset,
    run,
    chooseAction,
    chooseCard,
    onCell,
    stack,
    closeStack: () => setStackChoice(null),
    confirmStack: (id: string) => {
      const target = stack?.find((v) => v.unit.id === id);
      setStackChoice(null);
      if (target) onCell(target.point);
    },
    cancelChoice: () => setChoiceCommand(null),
    confirmChoice: (c: Command) => {
      setChoiceCommand(null);
      run(c, true);
    },
  };
}
export type GameInteraction = ReturnType<typeof useGameInteraction>;
