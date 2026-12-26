import { query } from '../wasm';
import type { GamePosition, Kind, Point } from '../types';
import rules from '../../../native/engine/data/rules.json';
export interface SynthesisRecipe {
  id: string;
  material: Kind;
  result: Kind;
  source: 'board' | 'hand';
}
export const SYNTHESIS_RECIPES = rules.recipes as readonly SynthesisRecipe[];
export function synthesisMaterials(s: GamePosition, recipe: SynthesisRecipe): string[] {
  return query(s, 'materials', recipe.id);
}
export function availableSyntheses(s: GamePosition) {
  return SYNTHESIS_RECIPES.map((recipe) => ({ recipe, ids: synthesisMaterials(s, recipe) })).filter(
    (v) => v.ids.length >= 3,
  );
}
export function synthesisPlacement(
  s: GamePosition,
  recipe: SynthesisRecipe,
  ids: string[],
  to: Point,
) {
  return query<boolean>(s, 'placement', recipe.id, ids, to);
}
export function synthesisDestinations(
  s: GamePosition,
  recipe: SynthesisRecipe,
  ids: string[],
): Point[] {
  return query(s, 'destinations', recipe.id, ids);
}
