export * from './types';
export { KEYWORDS, KEYWORD_IDS, keywordDefinition, effectKeyword } from './library/keywords';
export type { KeywordId, KeywordDefinition, RuleReference } from './library/keywords';
export {
  CATALOG,
  LIBRARY,
  RULE_NOTES,
  definition,
  isStored,
  SUMMON_POOL,
  ULTIMATE_POOL,
} from './catalog';
export { createGame, createDemoGame, applyCommand, commandError, isLegal } from './commands/game';
export { createSession, dispatch, undo, redo, parseSession, validState } from './session/history';
export type { Session } from './session/history';
export { SAVE_SIZE_LIMIT, serializeSession, sessionSave } from './session/recording';
export type { RecordedSave } from './session/recording';
export {
  getStats,
  canReviveRecord,
  faction,
  activeEffect,
  effectClock,
  template,
  asTarget,
  RuleError,
  has,
  now,
  age,
  selectableAttackRoutes,
  attackAuraSources,
  counterChance,
  canCounterSpell,
} from './core/state';
export {
  WIDTH,
  ALL_CELLS,
  cells,
  occupants,
  targetAt,
  targets,
  distance,
  canPlace,
  deploymentRows,
  movementPath,
  attackPath,
  attackRoutes,
  expansionAnchors,
  validAttackRoute,
  piercingTargets,
  other,
  basePoint,
  landmarkAt,
  landmarkSquare,
} from './core/geometry';
export {
  unitActions,
  cardActions,
  reactionAction,
  actionError,
  canSelectParameter,
} from './commands/options';
export type { ActionSpec, SelectionStep } from './commands/options';

export {
  SYNTHESIS_RECIPES,
  availableSyntheses,
  synthesisMaterials,
  synthesisPlacement,
  synthesisDestinations,
} from './setup/synthesis';
export type { SynthesisRecipe } from './setup/synthesis';
export { COMBAT_RULES } from './catalog';
export { firelordStrike } from './commands/firelord';
export { hitPullDestination, hutSpawnPoints, canSkipReaction } from './commands/reactions';
export { availableGuardians, guardProtections, wardCovers } from './core/protection';
export {
  canRerollWith,
  rerollCommands,
  summonRerolls,
  summonPool,
  canChooseSummon,
  selectableSummons,
  commandSummonPool,
} from './setup/summoning';

export { SHRINE_POOL, FLAG_CELLS } from './catalog';
export {
  allegiance,
  passive,
  piercing,
  healingAttack,
  allPieces,
  attackEffectAmount,
  abilityKinds,
  isLandmark,
  isShrine,
  hasAura,
  aura,
  signedAttack,
  canDeployKind,
  isHookImmune,
  liveLandmark,
} from './core/traits';

export { inspectCommand, queryCommandError, canAttemptCommand } from './commands/game';
export type { CommandInspection } from './commands/game';
export { parseCommand, actorCommandError } from './commands/protocol';
export { applyPlayerCommand, canRebasePlayerCommand } from './online/authority';
export { getPlayerView, HAOJIE_RULESET, PLAYER_VIEW_VERSION } from './online/player-view';
export type { PlayerView } from './online/player-view';
