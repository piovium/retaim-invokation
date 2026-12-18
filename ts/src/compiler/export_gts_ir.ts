// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Standalone, zero-side-effect GamingTS (.gts) + Live GameData IR Exporter.
// Combines upstream `@gi-tcg/data` live `GameData` (already expanded by
// `packages/core/src/gts/vm_impl/`) with `@gi-tcg/gts-transpiler::parse()` AST
// analysis across all active `.gts` files to produce a complete, deterministic
// JSON IR for Design C Rust codegen (FastOp tables + AOT NativeHook functions).

import console from "node:console";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const SATIATED_STATUS_ID = 303300;
const DEFAULT_VARIABLE_UPPER_BOUND = 2 ** 31 - 1;

const USAGE_PER_ROUND_NAMES: ReadonlySet<string> = new Set([
  "usagePerRound",
  "usagePerRound1",
  "usagePerRound2",
  "usagePerRound3",
  "usagePerRound4",
  "usagePerRound5",
  "usagePerRound6",
  "usagePerRound7",
  "usagePerRound8",
  "usagePerRound9",
  "usagePerRound10",
  "usagePerRound11",
  "usagePerRound12",
  "usagePerRound13",
  "usagePerRound14",
  "usagePerRound15",
]);

// Mirror of packages/core/src/runtime/skill.ts `detailedEventDictionary` -> triggerOn
const DETAILED_EVENT_TO_TRIGGER_ON: Readonly<Record<string, string>> = {
  roll: "modifyRoll",
  addDice: "modifyAction0",
  deductElementDice: "modifyAction1",
  deductOmniDice: "modifyAction2",
  deductOmniDiceSwitch: "modifyAction2",
  deductOmniDiceCard: "modifyAction2",
  deductAllDiceCard: "modifyAction3",
  deductVoidDiceSkill: "modifyAction0",
  deductElementDiceSkill: "modifyAction1",
  deductOmniDiceSkill: "modifyAction2",
  deductOmniDiceTechnique: "modifyAction2",
  beforeFastSwitch: "modifyAction4",
  modifySkillDamageType: "modifyDamage0",
  increaseDamage: "modifyDamage1",
  increaseSkillDamage: "modifyDamage1",
  increaseTechniqueDamage: "modifyDamage1",
  multiplySkillDamage: "modifyDamage2",
  increaseDamaged: "modifyDamage1",
  multiplyDamaged: "modifyDamage2",
  decreaseDamaged: "modifyDamage3",
  cancelHealed: "modifyHeal0",
  decreaseHealed: "modifyHeal1",
  beforeDefeated: "modifyZeroHealth",
  roundBegin: "onRoundBegin",
  roundEnd: "onRoundEnd",
  actionPhase: "onActionPhase",
  endPhase: "onEndPhase",
  beforeAction: "onBeforeAction",
  replaceActionBySkill: "replaceAction",
  action: "onAction",
  playCard: "onPlayCard",
  beforeSkill: "onBeforeUseSkill",
  beforeTechnique: "onBeforeUseSkill",
  useSkill: "onUseSkill",
  useTechnique: "onUseSkill",
  useSkillOrTechnique: "onUseSkill",
  declareEnd: "onDeclareEnd",
  switchActive: "onSwitchActive",
  discard: "onDispose",
  discardOrTuneCard: "onDispose",
  selfDiscard: "onDispose",
  dealDamage: "onDamageOrHeal",
  skillDamage: "onDamageOrHeal",
  damaged: "onDamageOrHeal",
  healed: "onDamageOrHeal",
  damagedOrHealed: "onDamageOrHeal",
  modifyReaction: "modifyReaction",
  reaction: "onReaction",
  dealReaction: "onReaction",
  selfEnter: "onEnter",
  entityEnter: "onEnter",
  selfDispose: "onDispose",
  entityDispose: "onDispose",
  defeated: "onDamageOrHeal",
  generateDice: "onGenerateDice",
  cancelConsumeNightsoul: "modifyChangeVariable",
  consumeNightsoul: "onChangeVariable",
  gainNightsoul: "onChangeVariable",
  consumeUsage: "onChangeVariable",
  gainUsage: "onChangeVariable",
  consumeEffect: "onChangeVariable",
  gainEffect: "onChangeVariable",
  selectCard: "onSelectCard",
  selectOption: "onSelectOption",
  adventure: "onAdventure",
  selfActivated: "onEntrySettled",
  selfHandCardInserted: "onEntrySettled",
  handCardInserted: "onEntrySettled",
  drawCard: "onEntrySettled",
};

const SIMPLE_EVENT_REF_FIELDS: ReadonlySet<string> = new Set([
  "target",
  "source",
  "skillCaller",
  "techniqueCaller",
  "entity",
  "card",
  "from",
  "to",
  "character",
  "caller",
]);

const NATIVE_ONLY_SHORTCUTS: ReadonlySet<string> = new Set([
  "variables",
  "extensionState",
  "setExtensionState",
  "self",
  "query",
  "queryAll",
  "state",
  "rawState",
  "player",
  "opponent",
  "callSnippet",
  "countOfSkill",
  "getVariable",
  "setVariable",
  "addVariable",
  "resolutionMode",
  "random",
  "choose",
  "selectOption",
]);

// --- AST & Upstream Types ---

interface AstNodeBase {
  type: string;
  start?: number;
  end?: number;
}

interface IdentifierNode extends AstNodeBase {
  type: "Identifier";
  name: string;
}

interface LiteralNode extends AstNodeBase {
  type: "Literal";
  value: unknown;
}

interface UnaryExpressionNode extends AstNodeBase {
  type: "UnaryExpression";
  operator: string;
  argument: AstNode;
}

interface WrapperExpressionNode extends AstNodeBase {
  type:
    | "TSAsExpression"
    | "TSTypeAssertion"
    | "TSSatisfiesExpression"
    | "TSNonNullExpression"
    | "ParenthesizedExpression";
  expression: AstNode;
}

interface MemberExpressionNode extends AstNodeBase {
  type: "MemberExpression";
  computed: boolean;
  object: AstNode;
  property: AstNode;
}

interface CallExpressionNode extends AstNodeBase {
  type: "CallExpression";
  callee: AstNode;
  arguments: AstNode[];
}

interface ArrayExpressionNode extends AstNodeBase {
  type: "ArrayExpression";
  elements: Array<AstNode | null>;
}

interface SpreadElementNode extends AstNodeBase {
  type: "SpreadElement";
  argument: AstNode;
}

interface PropertyNode extends AstNodeBase {
  type: "Property";
  computed: boolean;
  key: AstNode;
  value: AstNode;
}

interface ObjectExpressionNode extends AstNodeBase {
  type: "ObjectExpression";
  properties: AstNode[];
}

interface FunctionLikeNode extends AstNodeBase {
  type: "ArrowFunctionExpression" | "FunctionExpression";
  params: AstNode[];
  body: AstNode;
}

interface ExpressionStatementNode extends AstNodeBase {
  type: "ExpressionStatement";
  expression: AstNode;
}

interface ImportSpecifierNode extends AstNodeBase {
  type: "ImportSpecifier";
  local: IdentifierNode;
  imported: IdentifierNode;
}

interface ImportDeclarationNode extends AstNodeBase {
  type: "ImportDeclaration";
  source: LiteralNode;
  specifiers: AstNode[];
}

interface VariableDeclaratorNode extends AstNodeBase {
  type: "VariableDeclarator";
  id: AstNode;
  init: AstNode | null;
}

interface VariableDeclarationNode extends AstNodeBase {
  type: "VariableDeclaration";
  declarations: VariableDeclaratorNode[];
}

interface ExportNamedDeclarationNode extends AstNodeBase {
  type: "ExportNamedDeclaration";
  declaration: AstNode | null;
}

interface GTSShortcutArgumentExpressionNode extends AstNodeBase {
  type: "GTSShortcutArgumentExpression";
  property: IdentifierNode;
}

interface GTSDirectFunctionNode extends AstNodeBase {
  type: "GTSDirectFunction";
  body: AstNode[];
}

interface GTSNamedAttributesBlock {
  attributes?: GTSAttributeNode[];
  directAction?: { body: AstNode[] } | null;
}

interface GTSPositionalAttributesBlock {
  attributes: AstNode[];
}

interface GTSAttributeNode extends AstNodeBase {
  name: IdentifierNode | LiteralNode;
  bindingName?: IdentifierNode | null;
  bindingAccessModifier?: string | null;
  body: {
    positionalAttributes?: GTSPositionalAttributesBlock | null;
    namedAttributes?: GTSNamedAttributesBlock | null;
  };
}

interface GTSDefineStatementNode extends AstNodeBase {
  type: "GTSDefineStatement";
  body: GTSAttributeNode;
}

interface GenericAstNode extends AstNodeBase {
  type: "__Unknown__";
}

type AstNode =
  | IdentifierNode
  | LiteralNode
  | UnaryExpressionNode
  | WrapperExpressionNode
  | MemberExpressionNode
  | CallExpressionNode
  | ArrayExpressionNode
  | SpreadElementNode
  | PropertyNode
  | ObjectExpressionNode
  | FunctionLikeNode
  | ExpressionStatementNode
  | ImportSpecifierNode
  | ImportDeclarationNode
  | VariableDeclaratorNode
  | VariableDeclarationNode
  | ExportNamedDeclarationNode
  | GTSShortcutArgumentExpressionNode
  | GTSDirectFunctionNode
  | GTSDefineStatementNode
  | GenericAstNode;

interface ProgramNode {
  body: AstNode[];
}

type DollarFn = (...args: unknown[]) => unknown;

interface DollarObject {
  (...args: unknown[]): DollarObject;
  readonly my: DollarObject;
  readonly not: DollarObject;
  readonly has: DollarObject;
  readonly any: DollarObject;
  readonly character: DollarObject;
  readonly typeStatus: DollarObject;
  id(id: number): DollarObject;
  def(id: unknown): DollarObject;
  tag(t: unknown): DollarObject;
  var(...args: unknown[]): DollarObject;
  intersection(other: unknown): DollarObject;
  union(...args: unknown[]): DollarObject;
  exclude(other: unknown): DollarObject;
  readonly [key: string]: unknown;
}

type SExpr = number | string | boolean | null | SExpr[] | { [key: string]: unknown };

interface LiveVarConfig {
  initialValue: number;
  lowerBound: number;
  upperBound: number;
  recreateBehavior: unknown;
}

interface SerializedVarConfig {
  initialValue: number;
  lowerBound: number;
  upperBound: number;
  recreateBehavior: unknown;
}

interface LiveInitiativeSkillConfig {
  requiredCost: Map<number, number>;
  computed$costSize: number;
  computed$diceCostSize: number;
  gainEnergy: number;
  shouldFast: boolean;
  alwaysCharged: boolean;
  alwaysPlunging: boolean;
  hidden: boolean;
  omitEvents: boolean;
}

interface LiveSkill {
  id: number;
  ownerType: string;
  skillType: string;
  triggerOn: string;
  usagePerRoundVariableName: string | null;
  initiativeSkillConfig?: LiveInitiativeSkillConfig | null;
}

interface LiveCharacter {
  id: number;
  version: unknown;
  tags: Iterable<string>;
  varConfigs: Record<string, LiveVarConfig>;
  associatedNightsoulsBlessing?: { id: number } | null;
  enabledLunarReactions: Iterable<unknown>;
  specialEnergy: unknown;
  skills: LiveSkill[];
}

interface LiveEntityLike {
  type: string;
  varConfigs?: Record<string, LiveVarConfig>;
  disposeOnMasterDefeated?: boolean;
}

interface LiveEntity extends LiveEntityLike {
  id: number;
  version: unknown;
  obtainable: boolean;
  disableTuning: boolean;
  visibleVarName: string | null;
  hintText: unknown;
  tags: Iterable<string>;
  varConfigs: Record<string, LiveVarConfig>;
  disposeWhenUsageIsZero: boolean;
  disposeOnMasterDefeated: boolean;
  conflictWith: unknown;
  descriptionDictionary: Record<string, unknown>;
  skills: LiveSkill[];
}

interface LiveAttachment extends LiveEntityLike {
  id: number;
  version: unknown;
  tags: Iterable<string>;
  visibleVarName: string | null;
  varConfigs: Record<string, LiveVarConfig>;
  descriptionDictionary: Record<string, unknown>;
  skills: LiveSkill[];
}

interface LiveExtension {
  id: number;
  version: unknown;
  description: unknown;
  schema: unknown;
  initialState: unknown;
  skills: LiveSkill[];
}

interface LiveGameData {
  characters: Map<number, LiveCharacter>;
  entities: Map<number, LiveEntity>;
  attachments: Map<number, LiveAttachment>;
  extensions: Map<number, LiveExtension>;
}

interface LiveInitSkillEntry {
  version: unknown;
  skill: LiveSkill;
}

interface LivePassiveSkillEntry {
  version: unknown;
  varConfigs: Record<string, LiveVarConfig>;
  skills: LiveSkill[];
}

interface LiveCharEntry {
  skillIds: number[];
}

interface LiveRegistry {
  dataStore: {
    initiativeSkills: Map<number, LiveInitSkillEntry[]>;
    passiveSkills: Map<number, LivePassiveSkillEntry[]>;
    characters: Map<number, LiveCharEntry[]>;
  };
}

interface CoreModule {
  $: DollarObject;
  queryToExpression: (q: unknown) => SExpr;
  DamageType: Record<string, unknown>;
  DiceType: Record<string, unknown>;
  Aura: Record<string, unknown>;
  Reaction: Record<string, unknown>;
  createOfficialVersionResolver: (version?: string) => <T>(defs: T[]) => T | undefined;
}

interface CoreDataModule {
  ListenTo: Record<string, unknown>;
  EXTENSION_ID_OFFSET: number;
}

interface DataModule {
  default: (version?: string) => LiveGameData;
  registry: LiveRegistry;
}

interface TranspilerModule {
  parse: (src: string) => ProgramNode;
}

// --- Internal IR & Analysis Types ---

interface CliOptions {
  giRepo: string;
  out: string | null;
  stats: boolean;
  version: string | undefined;
  pretty: boolean;
  help: boolean;
}

interface QueryParam {
  index: number;
  kind: "ident" | "where" | "expr";
  code: string;
}

interface QueryPoolEntry {
  queryId: number;
  sexpr: SExpr;
  sexprString: string;
  shape: string;
  isDynamic: boolean;
  paramCount: number;
  useCount: number;
}

interface QueryRefPending {
  kind?: string;
  _entry: QueryPoolEntry;
  params: QueryParam[];
}

interface DynMarker {
  __dyn: number;
  id: number;
}

type EvalStaticResult =
  | { ok: true; value: unknown; symbol?: string; enumRef?: string }
  | { ok: false; reason: string };

type EvalDollarQueryResult =
  | { ok: true; entry: QueryPoolEntry; params: QueryParam[] }
  | { ok: false; reason: string };

type LookupFn = (name: string) => unknown;

interface CustomEventInfo {
  bindingName: string;
  name: string;
  inline: boolean;
  sourceFile: string;
}

interface ImportAliasTarget {
  imported: string;
  rel: string | null;
}

interface DefineInfo {
  kind: string;
  id: number | null;
  idHint: number | null;
  bindingName: string | null;
  bindingAccess: string | null;
  reserved: boolean;
  rel: string;
  src: string;
  stmt: GTSDefineStatementNode;
}

interface IndexedDefineInfo extends DefineInfo {
  fileInfo: ParsedFileInfo;
}

interface ParsedFileInfo {
  rel: string;
  src: string;
  ast: ProgramNode;
  localBindings: Map<string, number>;
  defines: DefineInfo[];
  customEvents: CustomEventInfo[];
  importAliases: Map<string, ImportAliasTarget>;
}

interface FilterExprIr {
  kind: string;
  source: string;
  ast: unknown;
  referencedSymbols: Record<string, unknown>;
  queries: QueryRefPending[];
}

interface DecodedOpIr {
  op: string;
  args: unknown[];
}

interface FastOpHookIr {
  classification: "FastOp";
  ops: DecodedOpIr[];
  queries: QueryRefPending[];
  filters?: FilterExprIr[];
}

interface NativeHookIr {
  classification: "NativeHook";
  reasons: string[];
  source: string;
  ast: unknown;
  referencedSymbols: Record<string, unknown>;
  queries: QueryRefPending[];
  filters?: FilterExprIr[];
}

type HookIr = FastOpHookIr | NativeHookIr;

interface DynamicTargetFnIr {
  kind: "dynamicFn";
  source: string;
  ast: unknown;
  referencedSymbols: Record<string, unknown>;
  queries: QueryRefPending[];
}

type TargetQueryIr = QueryRefPending | DynamicTargetFnIr;

interface BuiltinSkillOrigin {
  kind: "builtin";
  builtin: string;
  params: Record<string, unknown>;
}

interface AstSkillOrigin {
  kind: "ast";
  astKind: string;
  detailedEvent?: string | null;
  customEvent?: string;
  customEventInline?: boolean;
  listenTo?: unknown;
  enableHandTriggering?: boolean;
  enablePileTriggering?: boolean;
  bypassDefeatedFilter?: boolean;
  asSkillType?: unknown;
  abortPreview?: boolean;
  usages?: Record<string, unknown>[];
  onlySelfHci?: boolean;
  event?: unknown;
}

type SkillOriginIr = BuiltinSkillOrigin | AstSkillOrigin;

interface ExpectedSkillSpec {
  expectedTriggerOn: string | null;
  targetQueries?: TargetQueryIr[];
  origin: SkillOriginIr;
  hook: HookIr | null;
}

interface InitiativeConfigIr {
  requiredCost: Array<[number, number]>;
  costSize: number;
  diceCostSize: number;
  gainEnergy: number;
  shouldFast: boolean;
  alwaysCharged: boolean;
  alwaysPlunging: boolean;
  hidden: boolean;
  omitEvents: boolean;
  targetQueries: TargetQueryIr[];
}

interface SkillIr {
  id: number;
  ownerType: string;
  skillType: string;
  triggerOn: string;
  usagePerRoundVariableName: string | null;
  origin: SkillOriginIr;
  initiativeConfig?: InitiativeConfigIr;
  hook?: HookIr;
}

interface SnippetIr {
  name: string;
  hook: HookIr;
}

interface InitiativeStandaloneSkillIr {
  id: number;
  kind: "initiative";
  name: string | null;
  sourceFile: string;
  version: unknown;
  associatedExtensionId: unknown;
  skill: SkillIr;
}

interface PassiveStandaloneSkillIr {
  id: number;
  kind: "passive";
  name: string | null;
  sourceFile: string;
  version: unknown;
  associatedExtensionId: unknown;
  varConfigs: Record<string, SerializedVarConfig>;
  snippets?: SnippetIr[];
  macros?: Record<string, unknown>;
  skills: SkillIr[];
}

type StandaloneSkillIr = InitiativeStandaloneSkillIr | PassiveStandaloneSkillIr;

interface CharacterIr {
  id: number;
  name: string | null;
  sourceFile: string | null;
  version: unknown;
  tags: string[];
  maxHealth: number;
  maxEnergy: number;
  varConfigs: Record<string, SerializedVarConfig>;
  associatedNightsoulsBlessingId: number | null;
  enabledLunarReactions: unknown[];
  specialEnergy: unknown;
  declaredSkillIds: number[];
  skills: SkillIr[];
}

interface EntityIr {
  id: number;
  type: string;
  name: string | null;
  sourceFile: string;
  version: unknown;
  obtainable: boolean;
  disableTuning: boolean;
  visibleVarName: string | null;
  hintText: unknown;
  tags: string[];
  varConfigs: Record<string, SerializedVarConfig>;
  disposeWhenUsageIsZero: boolean;
  disposeOnMasterDefeated: boolean;
  conflictWith: unknown;
  associatedExtensionId: unknown;
  descriptionKeys: string[];
  macros?: Record<string, unknown>;
  stagedHooks?: HookIr[];
  snippets?: SnippetIr[];
  skills: SkillIr[];
}

interface AttachmentModificationIr {
  type: string;
  kind: "static" | "dynamicFn";
  value?: number;
  source?: string;
  ast?: unknown;
  toType?: unknown;
  tuningTarget?: unknown;
}

interface AttachmentIr {
  id: number;
  type: string;
  name: string | null;
  sourceFile: string;
  version: unknown;
  tags: string[];
  visibleVarName: string | null;
  varConfigs: Record<string, SerializedVarConfig>;
  descriptionKeys: string[];
  associatedExtensionId: unknown;
  modifications: AttachmentModificationIr[];
  macros?: Record<string, unknown>;
  snippets?: SnippetIr[];
  skills: SkillIr[];
}

interface ExtensionIr {
  id: number;
  idHint: number | null;
  name: string | null;
  sourceFile: string;
  version: unknown;
  description: unknown;
  schema: unknown;
  initialState: unknown;
  skills: SkillIr[];
}

interface HookCategoryCount {
  total: number;
  FastOp: number;
  NativeHook: number;
}

interface AstEvaluator {
  evalStaticValue: (node: AstNode | undefined, src: string, lookup: LookupFn) => EvalStaticResult;
  evalDollarQuery: (node: AstNode, src: string, lookup: LookupFn) => EvalDollarQueryResult;
  collectQueriesAndSymbols: (
    rootNode: AstNode,
    src: string,
    lookup: LookupFn,
    errors: string[],
  ) => { queries: QueryRefPending[]; referencedSymbols: Record<string, unknown> };
  classifyHookBody: (
    stmts: AstNode[],
    src: string,
    lookup: LookupFn,
    errors: string[],
    forceNativeReason?: string | null,
  ) => HookIr;
  extractFilterExpr: (
    exprNode: AstNode,
    kind: string,
    src: string,
    lookup: LookupFn,
    errors: string[],
  ) => FilterExprIr;
}

// --- Helpers ---

function parseCliArgs(argv: string[]): CliOptions {
  const opts: CliOptions = {
    giRepo: "vendor/genius-invokation",
    out: null,
    stats: false,
    version: undefined,
    pretty: false,
    help: false,
  };
  let positionalCount = 0;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === undefined) {
      continue;
    }
    if (arg === "--gi-repo") {
      const next = argv[++i];
      if (next === undefined) {
        throw new Error("Missing value for --gi-repo");
      }
      opts.giRepo = next;
    } else if (arg.startsWith("--gi-repo=")) {
      opts.giRepo = arg.slice("--gi-repo=".length);
    } else if (arg === "--out" || arg === "-o") {
      const next = argv[++i];
      if (next === undefined) {
        throw new Error(`Missing value for ${arg}`);
      }
      opts.out = next;
    } else if (arg.startsWith("--out=")) {
      opts.out = arg.slice("--out=".length);
    } else if (arg === "--stats") {
      opts.stats = true;
    } else if (arg === "--version") {
      opts.version = argv[++i];
    } else if (arg.startsWith("--version=")) {
      opts.version = arg.slice("--version=".length);
    } else if (arg === "--pretty") {
      opts.pretty = true;
    } else if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (!arg.startsWith("-") && positionalCount === 0) {
      opts.giRepo = arg;
      positionalCount++;
    } else if (!arg.startsWith("-") && positionalCount === 1) {
      opts.out = arg;
      positionalCount++;
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }
  return opts;
}

function collectGtsFiles(dir: string, includeOldVersions = false, out: string[] = []): string[] {
  const entries = fs
    .readdirSync(dir, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name));
  for (const ent of entries) {
    if (!includeOldVersions && ent.name === "old_versions") {
      continue;
    }
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      collectGtsFiles(full, includeOldVersions, out);
    } else if (ent.name.endsWith(".gts")) {
      out.push(full);
    }
  }
  return out;
}

function isAstNode(val: unknown): val is AstNode {
  return typeof val === "object" && val !== null && typeof (val as { type?: unknown }).type === "string";
}

function isDynMarker(val: unknown): val is DynMarker {
  return typeof val === "object" && val !== null && "__dyn" in val;
}

function getIdentName(node: AstNode | undefined): string | undefined {
  return node?.type === "Identifier" ? node.name : undefined;
}

function getLiteralValue(node: AstNode | undefined): unknown {
  return node?.type === "Literal" ? node.value : undefined;
}

function getIdentOrLiteral(node: AstNode | undefined): unknown {
  if (!node) {
    return undefined;
  }
  if (node.type === "Identifier") {
    return node.name;
  }
  if (node.type === "Literal") {
    return node.value;
  }
  return undefined;
}

function attrName(attr: GTSAttributeNode): string {
  return attr.name.type === "Identifier" ? attr.name.name : String(attr.name.value);
}

function isDollarExpr(node: AstNode | null | undefined): boolean {
  if (!node || typeof node !== "object") {
    return false;
  }
  if (node.type === "Identifier" && node.name === "$") {
    return true;
  }
  if (node.type === "MemberExpression") {
    return isDollarExpr(node.object);
  }
  if (node.type === "CallExpression") {
    return isDollarExpr(node.callee);
  }
  return false;
}

function unwrapTs(node: AstNode): AstNode {
  let cur: AstNode = node;
  while (
    cur.type === "TSAsExpression" ||
    cur.type === "TSSatisfiesExpression" ||
    cur.type === "TSNonNullExpression" ||
    cur.type === "ParenthesizedExpression"
  ) {
    cur = cur.expression;
  }
  return cur;
}

function stripAstLocations(node: unknown): unknown {
  if (node === null || node === undefined) {
    return node;
  }
  if (typeof node !== "object") {
    return node;
  }
  if (Array.isArray(node)) {
    return node.map(stripAstLocations);
  }
  const rec = node as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(rec).sort()) {
    if (
      key === "start" ||
      key === "end" ||
      key === "loc" ||
      key === "range" ||
      key === "raw"
    ) {
      continue;
    }
    const val = rec[key];
    if (val !== undefined) {
      out[key] = stripAstLocations(val);
    }
  }
  return out;
}

function sortRecord<T extends Record<string, unknown>>(obj: T): T {
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(obj).sort()) {
    out[k] = obj[k];
  }
  return out as T;
}

function serializeVarConfigs(
  varConfigs: Record<string, LiveVarConfig>,
): Record<string, SerializedVarConfig> {
  const out: Record<string, SerializedVarConfig> = {};
  for (const name of Object.keys(varConfigs).sort()) {
    const cfg = varConfigs[name];
    if (!cfg) {
      continue;
    }
    out[name] = {
      initialValue: cfg.initialValue,
      lowerBound: cfg.lowerBound,
      upperBound: cfg.upperBound,
      recreateBehavior: cfg.recreateBehavior,
    };
  }
  return out;
}

function serializeCostMap(costMap: Map<number, number>): Array<[number, number]> {
  const entries: Array<[number, number]> = [];
  for (const [diceType, amount] of costMap.entries()) {
    entries.push([diceType, amount]);
  }
  entries.sort((a, b) => a[0] - b[0]);
  return entries;
}

function shapeOfSExpr(expr: SExpr): SExpr {
  if (typeof expr === "number") {
    return expr < 0 ? "$PARAM" : "$NUM";
  }
  if (typeof expr === "string") {
    return expr.startsWith("$param:") ? "$PARAM" : expr;
  }
  if (Array.isArray(expr)) {
    if (expr.length === 0) {
      return [];
    }
    const [head, ...rest] = expr;
    if (head === "id" || head === "definition") {
      return [head, typeof rest[0] === "number" && rest[0] < 0 ? "$PARAM" : "$ID"];
    }
    if (head === "tag") {
      return [
        head,
        typeof rest[0] === "string" && rest[0].startsWith("$param:") ? "$PARAM" : "$TAG",
      ];
    }
    if (head === "fn") {
      return [head, "$FN"];
    }
    return [head ?? null, ...rest.map(shapeOfSExpr)];
  }
  return expr;
}

function canonicalSExprString(expr: SExpr): string {
  if (typeof expr === "number") {
    return String(expr);
  }
  if (typeof expr === "string") {
    return JSON.stringify(expr);
  }
  if (Array.isArray(expr)) {
    return `(${expr.map(canonicalSExprString).join(" ")})`;
  }
  return JSON.stringify(expr);
}

class QueryPool {
  readonly $: DollarObject;
  readonly queryToExpression: (q: unknown) => SExpr;
  readonly bySExprString = new Map<string, QueryPoolEntry>();
  readonly byShape = new Set<string>();
  finalized = false;
  list: QueryPoolEntry[] = [];

  constructor(coreMod: CoreModule) {
    this.$ = coreMod.$;
    this.queryToExpression = coreMod.queryToExpression;
  }

  registerSExpr(sexpr: SExpr, paramCount = 0): QueryPoolEntry {
    const sexprString = canonicalSExprString(sexpr);
    const shapeString = canonicalSExprString(shapeOfSExpr(sexpr));
    this.byShape.add(shapeString);
    let entry = this.bySExprString.get(sexprString);
    if (!entry) {
      entry = {
        queryId: -1,
        sexpr,
        sexprString,
        shape: shapeString,
        isDynamic: paramCount > 0,
        paramCount,
        useCount: 0,
      };
      this.bySExprString.set(sexprString, entry);
    }
    entry.useCount++;
    return entry;
  }

  registerQueryObject(queryObj: unknown): QueryPoolEntry {
    const sexpr = this.queryToExpression(queryObj);
    return this.registerSExpr(sexpr, 0);
  }

  finalize(): void {
    if (this.finalized) {
      return;
    }
    const sorted = [...this.bySExprString.values()].sort((a, b) =>
      a.sexprString.localeCompare(b.sexprString),
    );
    for (let i = 0; i < sorted.length; i++) {
      const item = sorted[i];
      if (item) {
        item.queryId = i;
      }
    }
    this.list = sorted;
    this.finalized = true;
  }
}

interface AstEvaluatorDeps {
  coreMod: CoreModule;
  queryPool: QueryPool;
  enums: Record<string, Record<string, unknown>>;
  customEventsByBinding: Map<string, CustomEventInfo>;
  arrayConsts: Map<string, unknown[]>;
  queryConsts: Map<string, QueryPoolEntry>;
}

function createAstEvaluator({
  coreMod,
  queryPool,
  enums,
  customEventsByBinding,
  arrayConsts,
  queryConsts,
}: AstEvaluatorDeps): AstEvaluator {
  const { $ } = coreMod;

  function evalStaticValue(
    node: AstNode | undefined,
    src: string,
    lookup: LookupFn,
  ): EvalStaticResult {
    if (!node) {
      return { ok: false, reason: "empty" };
    }
    if (node.type === "Literal") {
      return { ok: true, value: node.value };
    }
    if (node.type === "UnaryExpression" && (node.operator === "-" || node.operator === "+")) {
      const inner = evalStaticValue(node.argument, src, lookup);
      if (inner.ok && typeof inner.value === "number") {
        return { ok: true, value: node.operator === "-" ? -inner.value : inner.value };
      }
      return { ok: false, reason: "UnaryExpression" };
    }
    if (
      node.type === "TSAsExpression" ||
      node.type === "TSTypeAssertion" ||
      node.type === "TSNonNullExpression"
    ) {
      return evalStaticValue(node.expression, src, lookup);
    }
    if (node.type === "Identifier") {
      if (node.name === "undefined") {
        return { ok: true, value: null };
      }
      if (node.name === "Infinity") {
        return { ok: true, value: DEFAULT_VARIABLE_UPPER_BOUND };
      }
      const bound = lookup(node.name);
      if (bound !== undefined) {
        return { ok: true, value: bound, symbol: node.name };
      }
      const ce = customEventsByBinding.get(node.name);
      if (ce) {
        return {
          ok: true,
          value: { kind: "customEvent", name: ce.name },
          symbol: node.name,
        };
      }
      const arr = arrayConsts.get(node.name);
      if (arr !== undefined) {
        return { ok: true, value: arr, symbol: node.name };
      }
      const qEntry = queryConsts.get(node.name);
      if (qEntry) {
        return {
          ok: true,
          value: { kind: "query", _entry: qEntry, params: [] },
          symbol: node.name,
        };
      }
      return { ok: false, reason: `unresolvedIdent:${node.name}` };
    }
    if (node.type === "MemberExpression" && !node.computed) {
      if (node.object.type === "Identifier" && node.property.type === "Identifier") {
        const enumObj = enums[node.object.name];
        if (enumObj) {
          const prop = node.property.name;
          if (Object.prototype.hasOwnProperty.call(enumObj, prop)) {
            return { ok: true, value: enumObj[prop], enumRef: `${node.object.name}.${prop}` };
          }
        }
      }
      if (isDollarExpr(node)) {
        const qRes = evalDollarQuery(node, src, lookup);
        if (qRes.ok && qRes.params.length === 0) {
          return { ok: true, value: { kind: "query", _entry: qRes.entry, params: [] } };
        }
        return { ok: false, reason: qRes.ok ? "dynamicQuery" : qRes.reason };
      }
      // Simple event target reference like :e.target, :e.source, :e.skillCaller
      if (
        node.object.type === "GTSShortcutArgumentExpression" &&
        node.object.property.name === "e" &&
        node.property.type === "Identifier" &&
        SIMPLE_EVENT_REF_FIELDS.has(node.property.name)
      ) {
        return {
          ok: true,
          value: { kind: "eventRef", path: node.property.name },
        };
      }
      return { ok: false, reason: "MemberExpression" };
    }
    if (node.type === "MemberExpression" && node.computed) {
      // :e.targets[0], :e.targets[1]
      if (
        node.object.type === "MemberExpression" &&
        !node.object.computed &&
        node.object.object.type === "GTSShortcutArgumentExpression" &&
        node.object.object.property.name === "e" &&
        node.object.property.type === "Identifier" &&
        node.object.property.name === "targets" &&
        node.property.type === "Literal" &&
        typeof node.property.value === "number"
      ) {
        return {
          ok: true,
          value: { kind: "eventTarget", index: node.property.value },
        };
      }
      return { ok: false, reason: "ComputedMemberExpression" };
    }
    if (node.type === "CallExpression" && isDollarExpr(node)) {
      const qRes = evalDollarQuery(node, src, lookup);
      if (qRes.ok && qRes.params.length === 0) {
        return { ok: true, value: { kind: "query", _entry: qRes.entry, params: [] } };
      }
      return { ok: false, reason: qRes.ok ? "dynamicQuery" : qRes.reason };
    }
    if (node.type === "ArrayExpression") {
      const out: unknown[] = [];
      for (const el of node.elements) {
        if (!el) {
          return { ok: false, reason: "ArrayHole" };
        }
        if (el.type === "SpreadElement") {
          const sp = evalStaticValue(el.argument, src, lookup);
          if (!sp.ok || !Array.isArray(sp.value)) {
            return { ok: false, reason: "ArraySpread" };
          }
          out.push(...sp.value);
        } else {
          const ev = evalStaticValue(el, src, lookup);
          if (!ev.ok) {
            return ev;
          }
          out.push(ev.value);
        }
      }
      return { ok: true, value: out };
    }
    if (node.type === "ObjectExpression") {
      const out: Record<string, unknown> = {};
      for (const prop of node.properties) {
        if (prop.type !== "Property" || prop.computed) {
          return { ok: false, reason: "ObjectDynamicProperty" };
        }
        const key =
          prop.key.type === "Identifier" ? prop.key.name : String(getLiteralValue(prop.key));
        const ev = evalStaticValue(prop.value, src, lookup);
        if (!ev.ok) {
          return ev;
        }
        out[key] = ev.value;
      }
      return { ok: true, value: sortRecord(out) };
    }
    return { ok: false, reason: node.type };
  }

  function evalDollarNode(
    node: AstNode,
    src: string,
    lookup: LookupFn,
    params: QueryParam[],
  ): unknown {
    if (node.type === "Identifier") {
      if (node.name === "$") {
        return $;
      }
      const v = lookup(node.name);
      if (v !== undefined) {
        return v;
      }
      const idx = params.length;
      params.push({ index: idx, kind: "ident", code: node.name });
      return { __dyn: idx, id: -(idx + 1) };
    }
    if (node.type === "Literal") {
      return node.value;
    }
    if (
      node.type === "TSAsExpression" ||
      node.type === "TSTypeAssertion" ||
      node.type === "TSNonNullExpression"
    ) {
      return evalDollarNode(node.expression, src, lookup, params);
    }
    if (node.type === "UnaryExpression" && (node.operator === "-" || node.operator === "+")) {
      const v = evalDollarNode(node.argument, src, lookup, params);
      return typeof v === "number" ? (node.operator === "-" ? -v : v) : v;
    }
    if (node.type === "MemberExpression" && node.computed && isDollarExpr(node.object)) {
      const obj = evalDollarNode(node.object, src, lookup, params) as DollarObject;
      const idx = params.length;
      params.push({
        index: idx,
        kind: "where",
        code: src.slice(node.property.start, node.property.end).replace(/\s+/g, " "),
      });
      return obj.my;
    }
    if (node.type === "MemberExpression" && !node.computed) {
      if (node.object.type === "Identifier" && node.property.type === "Identifier") {
        const enumObj = enums[node.object.name];
        if (enumObj) {
          return enumObj[node.property.name];
        }
      }
      if (isDollarExpr(node.object) && node.property.type === "Identifier") {
        const obj = evalDollarNode(node.object, src, lookup, params) as DollarObject;
        return obj[node.property.name];
      }
      const idx = params.length;
      params.push({
        index: idx,
        kind: "expr",
        code: src.slice(node.start, node.end).replace(/\s+/g, " "),
      });
      return { __dyn: idx, id: -(idx + 1) };
    }
    if (
      node.type === "CallExpression" &&
      isDollarExpr(node.callee) &&
      node.callee.type === "MemberExpression" &&
      node.callee.property.type === "Identifier"
    ) {
      const obj = evalDollarNode(node.callee.object, src, lookup, params) as DollarObject;
      const method = node.callee.property.name;
      const evalArgs: unknown[] = [];
      for (const arg of node.arguments) {
        if (arg.type === "SpreadElement") {
          const a = arg.argument;
          if (
            a.type === "CallExpression" &&
            a.callee.type === "MemberExpression" &&
            a.callee.property.type === "Identifier" &&
            a.callee.property.name === "map" &&
            a.callee.object.type === "Identifier"
          ) {
            const arr = arrayConsts.get(a.callee.object.name);
            const fn = a.arguments[0];
            if (
              arr !== undefined &&
              fn &&
              (fn.type === "ArrowFunctionExpression" || fn.type === "FunctionExpression")
            ) {
              const p0 = fn.params[0];
              const paramName = p0?.type === "Identifier" ? p0.name : "";
              for (const item of arr) {
                evalArgs.push(
                  evalDollarNode(
                    fn.body,
                    src,
                    (n) => (n === paramName ? item : lookup(n)),
                    params,
                  ),
                );
              }
              continue;
            }
          }
          throw new Error(`Unsupported spread in $ query: ${src.slice(arg.start, arg.end)}`);
        }
        if (
          (arg.type === "ArrowFunctionExpression" || arg.type === "FunctionExpression") &&
          (method === "var" || method === "orderBy")
        ) {
          const code = src.slice(arg.start, arg.end).replace(/\s+/g, " ");
          const fn = function (): void {};
          fn.toString = () => code;
          evalArgs.push(fn);
          continue;
        }
        const val = evalDollarNode(arg, src, lookup, params);
        if (isDynMarker(val)) {
          if (method === "def" || method === "id" || method === "var") {
            evalArgs.push(val.id);
          } else if (
            method === "at" ||
            method === "exclude" ||
            method === "intersection" ||
            method === "recentOppFrom" ||
            method === "tagOf" ||
            method === "has" ||
            method === "with" ||
            method === "on" ||
            method === "union" ||
            method === "orElse"
          ) {
            evalArgs.push($.id(val.id));
          } else if (method === "tag") {
            evalArgs.push(`$param:${val.__dyn}`);
          } else {
            evalArgs.push(val);
          }
        } else {
          evalArgs.push(val);
        }
      }
      const methodFn = obj[method];
      if (typeof methodFn !== "function") {
        throw new Error(`Dollar method '${method}' is not a function`);
      }
      return (obj as Record<string, DollarFn>)[method]!(...evalArgs);
    }
    const idx = params.length;
    params.push({
      index: idx,
      kind: "expr",
      code: src.slice(node.start, node.end).replace(/\s+/g, " "),
    });
    return { __dyn: idx, id: -(idx + 1) };
  }

  function evalDollarQuery(
    node: AstNode,
    src: string,
    lookup: LookupFn,
  ): EvalDollarQueryResult {
    const params: QueryParam[] = [];
    try {
      const q = evalDollarNode(node, src, lookup, params);
      const sexpr = coreMod.queryToExpression(q);
      const entry = queryPool.registerSExpr(sexpr, params.length);
      return { ok: true, entry, params };
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      return { ok: false, reason: `queryEvalError:${msg}` };
    }
  }

  function collectQueriesAndSymbols(
    rootNode: AstNode,
    src: string,
    lookup: LookupFn,
    errors: string[],
  ): { queries: QueryRefPending[]; referencedSymbols: Record<string, unknown> } {
    const queries: QueryRefPending[] = [];
    const referencedSymbols: Record<string, unknown> = {};
    function visit(node: AstNode, parentIsDollar = false): void {
      if (!node || typeof node !== "object") {
        return;
      }
      const isD = isDollarExpr(node);
      if (isD && !parentIsDollar) {
        const isBareDollar = node.type === "Identifier" && node.name === "$";
        const isKeysAccess =
          node.type === "MemberExpression" &&
          ((node.object.type === "Identifier" &&
            node.object.name === "$" &&
            node.property.type === "Identifier" &&
            node.property.name === "keys") ||
            (node.object.type === "MemberExpression" &&
              node.object.object.type === "Identifier" &&
              node.object.object.name === "$" &&
              node.object.property.type === "Identifier" &&
              node.object.property.name === "keys"));
        if (!isBareDollar && !isKeysAccess) {
          const res = evalDollarQuery(node, src, lookup);
          if (res.ok) {
            queries.push({ _entry: res.entry, params: res.params });
          } else {
            errors.push(
              `Failed to evaluate $ query \`${src.slice(node.start, node.end).replace(/\s+/g, " ")}\`: ${res.reason}`,
            );
          }
        }
      }
      if (node.type === "Identifier" && node.name !== "$") {
        const bound = lookup(node.name);
        if (bound !== undefined) {
          referencedSymbols[node.name] = bound;
        } else {
          const ce = customEventsByBinding.get(node.name);
          if (ce) {
            referencedSymbols[node.name] = `customEvent:${ce.name}`;
          }
        }
      }
      for (const [k, v] of Object.entries(node)) {
        if (k === "start" || k === "end" || k === "loc") {
          continue;
        }
        if (Array.isArray(v)) {
          for (const item of v) {
            if (isAstNode(item)) {
              visit(item, isD);
            }
          }
        } else if (isAstNode(v)) {
          visit(v, isD);
        }
      }
    }
    visit(rootNode, false);
    return { queries, referencedSymbols: sortRecord(referencedSymbols) };
  }

  function classifyHookBody(
    stmts: AstNode[],
    src: string,
    lookup: LookupFn,
    errors: string[],
    forceNativeReason: string | null = null,
  ): HookIr {
    const reasons: string[] = [];
    if (forceNativeReason) {
      reasons.push(forceNativeReason);
    }

    function scanComplex(node: AstNode): void {
      if (!node || typeof node !== "object") {
        return;
      }
      const nodeType: string = node.type;
      switch (nodeType) {
        case "IfStatement":
        case "ForStatement":
        case "ForOfStatement":
        case "ForInStatement":
        case "WhileStatement":
        case "DoWhileStatement":
        case "SwitchStatement":
        case "TryStatement":
        case "VariableDeclaration":
        case "FunctionDeclaration":
        case "FunctionExpression":
        case "ArrowFunctionExpression":
        case "GTSShortcutFunctionExpression":
        case "ConditionalExpression":
        case "LogicalExpression":
        case "AssignmentExpression":
        case "UpdateExpression":
        case "ReturnStatement":
        case "BinaryExpression":
        case "TemplateLiteral":
          reasons.push(nodeType);
          break;
        case "GTSShortcutArgumentExpression":
          if (
            node.type === "GTSShortcutArgumentExpression" &&
            NATIVE_ONLY_SHORTCUTS.has(node.property.name)
          ) {
            reasons.push(`shortcut:${node.property.name}`);
          }
          break;
      }
      for (const [k, v] of Object.entries(node)) {
        if (k === "start" || k === "end" || k === "loc") {
          continue;
        }
        if (Array.isArray(v)) {
          for (const item of v) {
            if (isAstNode(item)) {
              scanComplex(item);
            }
          }
        } else if (isAstNode(v)) {
          scanComplex(v);
        }
      }
    }

    const decodedOps: DecodedOpIr[] = [];
    if (reasons.length === 0) {
      for (const s of stmts) {
        if (s.type !== "ExpressionStatement") {
          reasons.push(s.type);
          continue;
        }
        scanComplex(s);
        if (reasons.length > 0) {
          continue;
        }
        const expr = s.expression;
        if (expr.type !== "CallExpression") {
          reasons.push(`nonCallStmt:${expr.type}`);
          continue;
        }
        let opName: string | null = null;
        if (expr.callee.type === "GTSShortcutArgumentExpression") {
          opName = `:${expr.callee.property.name}`;
        } else if (
          expr.callee.type === "MemberExpression" &&
          !expr.callee.computed &&
          expr.callee.object.type === "GTSShortcutArgumentExpression" &&
          expr.callee.object.property.name === "e" &&
          expr.callee.property.type === "Identifier"
        ) {
          opName = `:e.${expr.callee.property.name}`;
        } else {
          reasons.push("nonShortcutCallee");
          continue;
        }
        const args: unknown[] = [];
        for (const arg of expr.arguments) {
          const ev = evalStaticValue(arg, src, lookup);
          if (!ev.ok) {
            reasons.push(`dynamicArg:${ev.reason}`);
          } else {
            args.push(ev.value);
          }
        }
        if (reasons.length === 0) {
          decodedOps.push({ op: opName, args });
        }
      }
    }

    // Collect all queries & symbols inside the hook body regardless of classification
    const bodyNode: GTSDirectFunctionNode = { type: "GTSDirectFunction", body: stmts };
    const { queries, referencedSymbols } = collectQueriesAndSymbols(bodyNode, src, lookup, errors);

    if (reasons.length === 0) {
      return {
        classification: "FastOp",
        ops: decodedOps,
        queries,
      };
    }

    const firstStmt = stmts[0];
    const lastStmt = stmts[stmts.length - 1];
    const bodyStart = firstStmt?.start ?? 0;
    const bodyEnd = lastStmt?.end ?? 0;
    return {
      classification: "NativeHook",
      reasons: [...new Set(reasons)].sort(),
      source: stmts.length > 0 ? src.slice(bodyStart, bodyEnd) : "",
      ast: stripAstLocations(stmts),
      referencedSymbols,
      queries,
    };
  }

  function extractFilterExpr(
    exprNode: AstNode,
    kind: string,
    src: string,
    lookup: LookupFn,
    errors: string[],
  ): FilterExprIr {
    const { queries, referencedSymbols } = collectQueriesAndSymbols(exprNode, src, lookup, errors);
    return {
      kind,
      source: src.slice(exprNode.start, exprNode.end),
      ast: stripAstLocations(exprNode),
      referencedSymbols,
      queries,
    };
  }

  return {
    evalStaticValue,
    evalDollarQuery,
    collectQueriesAndSymbols,
    classifyHookBody,
    extractFilterExpr,
  };
}

function resolveQueryIdsValue(obj: unknown): unknown {
  if (obj === null || obj === undefined || typeof obj !== "object") {
    return obj;
  }
  if (Array.isArray(obj)) {
    return obj.map(resolveQueryIdsValue);
  }
  const rec = obj as Record<string, unknown>;
  const entry = rec._entry;
  if (
    entry &&
    typeof entry === "object" &&
    typeof (entry as { queryId?: unknown }).queryId === "number"
  ) {
    const out: Record<string, unknown> = {
      kind: rec.kind ?? "query",
      queryId: (entry as { queryId: number }).queryId,
    };
    if (Array.isArray(rec.params) && rec.params.length > 0) {
      out.params = rec.params;
    }
    return out;
  }
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(rec)) {
    out[k] = resolveQueryIdsValue(v);
  }
  return out;
}

function resolveQueryIds<T>(obj: T): T {
  return resolveQueryIdsValue(obj) as T;
}

function buildLookupForFile(
  fileInfo: ParsedFileInfo,
  fileBindings: Map<string, Map<string, number>>,
  globalBindings: Map<string, number>,
): LookupFn {
  const localMap = fileBindings.get(fileInfo.rel) ?? new Map<string, number>();
  const importAliasMap = fileInfo.importAliases;
  return (name: string): unknown => {
    if (localMap.has(name)) {
      return localMap.get(name);
    }
    const target = importAliasMap.get(name);
    if (target) {
      const targetMap = target.rel ? fileBindings.get(target.rel) : null;
      if (targetMap && targetMap.has(target.imported)) {
        return targetMap.get(target.imported);
      }
      if (globalBindings.has(target.imported)) {
        return globalBindings.get(target.imported);
      }
    }
    if (globalBindings.has(name)) {
      return globalBindings.get(name);
    }
    return undefined;
  };
}

function parseImportAliases(
  ast: ProgramNode,
  rel: string,
  srcDir: string,
): Map<string, ImportAliasTarget> {
  const aliases = new Map<string, ImportAliasTarget>();
  for (const stmt of ast.body) {
    if (stmt.type !== "ImportDeclaration") {
      continue;
    }
    const source = String(stmt.source.value);
    let targetRel: string | null = null;
    if (source.startsWith(".")) {
      const resolved = path.resolve(srcDir, path.dirname(rel), source);
      const withExt = resolved.endsWith(".gts") ? resolved : `${resolved}.gts`;
      targetRel = path.relative(srcDir, withExt);
    }
    for (const spec of stmt.specifiers) {
      if (spec.type === "ImportSpecifier") {
        aliases.set(spec.local.name, { imported: spec.imported.name, rel: targetRel });
      }
    }
  }
  return aliases;
}

function parseGtsFile(
  fullPath: string,
  srcDir: string,
  parseFn: (src: string) => ProgramNode,
  extensionIdOffset: number,
  errors: string[],
): ParsedFileInfo | null {
  const rel = path.relative(srcDir, fullPath);
  const src = fs.readFileSync(fullPath, "utf8");
  let ast: ProgramNode;
  try {
    ast = parseFn(src);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    errors.push(`Parse error in ${rel}: ${msg}`);
    return null;
  }
  const localBindings = new Map<string, number>();
  const defines: DefineInfo[] = [];
  const customEvents: CustomEventInfo[] = [];
  const importAliases = parseImportAliases(ast, rel, srcDir);

  for (const stmt of ast.body) {
    if (stmt.type === "GTSDefineStatement") {
      const kind = attrName(stmt.body);
      const attrs = stmt.body.body.namedAttributes?.attributes ?? [];
      let id: number | null = null;
      let idHint: number | null = null;
      let bindingName: string | null = null;
      let bindingAccess: string | null = null;
      let reserved = false;

      for (const a of attrs) {
        const an = attrName(a);
        if (an === "id") {
          const val = getLiteralValue(a.body.positionalAttributes?.attributes[0]);
          if (typeof val === "number") {
            id = val;
          }
          if (a.bindingName) {
            const bName = a.bindingName.name;
            bindingName = bName;
            bindingAccess = a.bindingAccessModifier ?? "public";
            if (id !== null) {
              localBindings.set(bName, id);
            }
          }
        } else if (an === "idHint") {
          const val = getLiteralValue(a.body.positionalAttributes?.attributes[0]);
          if (typeof val === "number") {
            idHint = val;
            id = extensionIdOffset + val;
          }
          if (a.bindingName) {
            const bName = a.bindingName.name;
            bindingName = bName;
            bindingAccess = a.bindingAccessModifier ?? "public";
            if (id !== null) {
              localBindings.set(bName, id);
            }
          }
        } else if (an === "technique") {
          const techAttrs = a.body.namedAttributes?.attributes ?? [];
          for (const ta of techAttrs) {
            if (attrName(ta) === "skill") {
              const skAttrs = ta.body.namedAttributes?.attributes ?? [];
              for (const ska of skAttrs) {
                if (attrName(ska) === "id" && ska.bindingName) {
                  const skId = getLiteralValue(ska.body.positionalAttributes?.attributes[0]);
                  if (typeof skId === "number") {
                    localBindings.set(ska.bindingName.name, skId);
                  }
                }
              }
            }
          }
        } else if (an === "reserved") {
          reserved = true;
        } else if (an === "skillType") {
          const stArg = a.body.positionalAttributes?.attributes[0];
          if (stArg?.type === "Identifier" && stArg.name === "passive") {
            const subAttrs = a.body.namedAttributes?.attributes ?? [];
            if (subAttrs.some((sa) => attrName(sa) === "reserved")) {
              reserved = true;
            }
          }
        }
      }

      defines.push({
        kind,
        id,
        idHint,
        bindingName,
        bindingAccess,
        reserved,
        rel,
        src,
        stmt,
      });
    } else {
      const decl = stmt.type === "ExportNamedDeclaration" ? stmt.declaration : stmt;
      if (decl?.type === "VariableDeclaration") {
        for (const d of decl.declarations) {
          if (
            d.id.type === "Identifier" &&
            d.init?.type === "CallExpression" &&
            d.init.callee.type === "Identifier" &&
            d.init.callee.name === "customEvent"
          ) {
            const nameArg = d.init.arguments[0];
            const optArg = d.init.arguments[1];
            let inline = false;
            if (optArg?.type === "ObjectExpression") {
              for (const p of optArg.properties) {
                if (
                  p.type === "Property" &&
                  getIdentOrLiteral(p.key) === "inline" &&
                  p.value.type === "Literal" &&
                  p.value.value === true
                ) {
                  inline = true;
                }
              }
            }
            const nameVal = getLiteralValue(nameArg);
            customEvents.push({
              bindingName: d.id.name,
              name: typeof nameVal === "string" ? nameVal : d.id.name,
              inline,
              sourceFile: rel,
            });
          }
        }
      }
    }
  }

  return { rel, src, ast, localBindings, defines, customEvents, importAliases };
}

function extractSimpleOptions(
  attr: GTSAttributeNode,
  src: string,
  lookup: LookupFn,
  evalStaticValue: AstEvaluator["evalStaticValue"],
): Record<string, unknown> {
  const subAttrs = attr.body.namedAttributes?.attributes ?? [];
  const opts: Record<string, unknown> = {};
  for (const sa of subAttrs) {
    const name = attrName(sa);
    const pos = sa.body.positionalAttributes?.attributes ?? [];
    if (pos.length === 0) {
      if (sa.body.namedAttributes) {
        opts[name] = extractSimpleOptions(sa, src, lookup, evalStaticValue);
      } else {
        opts[name] = true;
      }
    } else if (pos.length === 1) {
      const p0 = pos[0];
      if (p0) {
        const ev = evalStaticValue(p0, src, lookup);
        opts[name] = ev.ok ? ev.value : src.slice(p0.start, p0.end);
      }
    } else {
      opts[name] = pos.map((p) => {
        const ev = evalStaticValue(p, src, lookup);
        return ev.ok ? ev.value : src.slice(p.start, p.end);
      });
    }
  }
  return sortRecord(opts);
}

function buildTargetQueriesForInitiative(
  defInfo: DefineInfo,
  entityType: string,
  attrs: GTSAttributeNode[],
  src: string,
  lookup: LookupFn,
  evaluator: AstEvaluator,
  queryPool: QueryPool,
  coreMod: CoreModule,
  errors: string[],
): TargetQueryIr[] {
  const { $ } = coreMod;
  const targets: TargetQueryIr[] = [];

  // Default equipment target (may be overridden by weapon, talent, or technique.target)
  const hasEquipmentDefault = entityType === "equipment";
  let overrideEquipmentTargets: TargetQueryIr[] | null = null;

  for (const a of attrs) {
    const an = attrName(a);
    const pos = a.body.positionalAttributes?.attributes ?? [];

    if (an === "weapon" && entityType === "equipment") {
      const wType = getIdentOrLiteral(pos[0]);
      const entry = queryPool.registerQueryObject($.my.character.tag(wType));
      overrideEquipmentTargets = [{ kind: "query", _entry: entry, params: [] }];
    } else if (an === "talent") {
      const whoEv = evaluator.evalStaticValue(pos[0], src, lookup);
      const reqArg = pos[1];
      const defaultReq = entityType === "equipment" ? "actionSkill" : "action";
      const req = reqArg ? getIdentOrLiteral(reqArg) : defaultReq;
      const whoVal = whoEv.ok ? whoEv.value : undefined;
      const chs = Array.isArray(whoVal) ? whoVal : [whoVal];
      const extraCond =
        req === "actionSkill" ? $.not.has($.typeStatus.tag("disableSkill")) : $.any;
      const q = $.union(...chs.map((c) => $.my.character.def(c).intersection(extraCond)));
      const entry = queryPool.registerQueryObject(q);
      overrideEquipmentTargets = [{ kind: "query", _entry: entry, params: [] }];
      if (entityType === "eventCard") {
        targets.push({ kind: "query", _entry: entry, params: [] });
      }
    } else if (an === "food" && entityType === "eventCard") {
      const combatArg = pos[0];
      if (!combatArg) {
        const foodOpts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
        const qBase = foodOpts.injuredOnly
          ? $.my.character.var("health", "<", "maxHealth")
          : $.my.character;
        const q = qBase.exclude($.has.typeStatus.def(SATIATED_STATUS_ID));
        const entry = queryPool.registerQueryObject(q);
        targets.push({ kind: "query", _entry: entry, params: [] });
      }
    } else if (an === "addTarget") {
      const tArg = pos[0];
      if (!tArg) {
        continue;
      }
      if (isDollarExpr(tArg)) {
        const res = evaluator.evalDollarQuery(tArg, src, lookup);
        if (res.ok) {
          targets.push({ kind: "query", _entry: res.entry, params: res.params });
        } else {
          errors.push(`addTarget query failed in ${defInfo.rel} (${defInfo.id}): ${res.reason}`);
        }
      } else {
        const { queries, referencedSymbols } = evaluator.collectQueriesAndSymbols(
          tArg,
          src,
          lookup,
          errors,
        );
        targets.push({
          kind: "dynamicFn",
          source: src.slice(tArg.start, tArg.end),
          ast: stripAstLocations(tArg),
          referencedSymbols,
          queries,
        });
      }
    } else if (an === "technique" && entityType === "equipment") {
      for (const ta of a.body.namedAttributes?.attributes ?? []) {
        if (attrName(ta) === "target") {
          const tArg = ta.body.positionalAttributes?.attributes?.[0];
          if (tArg && isDollarExpr(tArg)) {
            const res = evaluator.evalDollarQuery(tArg, src, lookup);
            if (res.ok) {
              overrideEquipmentTargets = [{ kind: "query", _entry: res.entry, params: res.params }];
            } else {
              errors.push(
                `technique.target query failed in ${defInfo.rel} (${defInfo.id}): ${res.reason}`,
              );
            }
          } else if (tArg) {
            const { queries, referencedSymbols } = evaluator.collectQueriesAndSymbols(
              tArg,
              src,
              lookup,
              errors,
            );
            overrideEquipmentTargets = [
              {
                kind: "dynamicFn",
                source: src.slice(tArg.start, tArg.end),
                ast: stripAstLocations(tArg),
                referencedSymbols,
                queries,
              },
            ];
          }
        }
      }
    }
  }

  if (entityType === "equipment") {
    if (overrideEquipmentTargets) {
      return overrideEquipmentTargets;
    }
    if (hasEquipmentDefault) {
      const entry = queryPool.registerQueryObject($.my.character);
      return [{ kind: "query", _entry: entry, params: [] }];
    }
  }
  return targets;
}

function extractTriggeredSkillSpec(
  attr: GTSAttributeNode,
  isOnce: boolean,
  defInfo: DefineInfo,
  src: string,
  lookup: LookupFn,
  evaluator: AstEvaluator,
  customEventsByBinding: Map<string, CustomEventInfo>,
  errors: string[],
): { expectedTriggerOn: string | null; origin: AstSkillOrigin; hook: HookIr } {
  const pos = attr.body.positionalAttributes?.attributes ?? [];
  const evNode = pos[0];
  let detailedEvent: string | null = null;
  let customEventInfo: CustomEventInfo | null = null;
  let expectedTriggerOn: string | null = null;

  if (evNode?.type === "Identifier") {
    const name = evNode.name;
    if (Object.prototype.hasOwnProperty.call(DETAILED_EVENT_TO_TRIGGER_ON, name)) {
      detailedEvent = name;
      expectedTriggerOn = DETAILED_EVENT_TO_TRIGGER_ON[name] ?? null;
    } else {
      const ce = customEventsByBinding.get(name);
      if (ce) {
        customEventInfo = ce;
        detailedEvent = `customEvent:${ce.name}`;
        expectedTriggerOn = ce.inline ? "onCustomEventInline" : "onCustomEvent";
      } else {
        errors.push(`Unknown event '${name}' in ${defInfo.rel} (${defInfo.id})`);
      }
    }
  } else if (evNode?.type === "Literal") {
    detailedEvent = String(evNode.value);
    expectedTriggerOn = DETAILED_EVENT_TO_TRIGGER_ON[detailedEvent] ?? null;
  }

  const subBlock = attr.body.namedAttributes;
  const subAttrs = subBlock?.attributes ?? [];
  let listenTo: unknown = "sameArea";
  let enableHandTriggering = defInfo.kind === "attachment" || defInfo.kind === "eventCard";
  let enablePileTriggering = defInfo.kind === "attachment";
  let bypassDefeatedFilter = false;
  let asSkillType: unknown = null;
  let abortPreview = false;
  const usages: Record<string, unknown>[] = [];
  const filters: FilterExprIr[] = [];

  for (const sa of subAttrs) {
    const san = attrName(sa);
    const spos = sa.body.positionalAttributes?.attributes ?? [];
    if (san === "listenTo") {
      const ev = evaluator.evalStaticValue(spos[0], src, lookup);
      listenTo = ev.ok ? ev.value : (getIdentOrLiteral(spos[0]) ?? "sameArea");
    } else if (san === "enableHandTriggering") {
      enableHandTriggering = true;
    } else if (san === "enablePileTriggering") {
      enablePileTriggering = true;
    } else if (san === "bypassDefeatedFilter") {
      bypassDefeatedFilter = true;
    } else if (san === "asSkillType") {
      asSkillType = getIdentOrLiteral(spos[0]) ?? null;
    } else if (san === "abortPreview") {
      abortPreview = true;
    } else if (san === "when") {
      if (spos[0]) {
        filters.push(evaluator.extractFilterExpr(spos[0], "when", src, lookup, errors));
      }
    } else if (san === "usage") {
      const opts = extractSimpleOptions(sa, src, lookup, evaluator.evalStaticValue);
      if (spos[0]?.type === "Identifier" && spos[0].name === "perRound") {
        usages.push({ perRound: true, count: getLiteralValue(spos[1]) ?? 1, ...opts });
      } else if (spos[0]?.type === "Literal" && spos[0].value === "perRound") {
        usages.push({ perRound: true, count: getLiteralValue(spos[1]) ?? 1, ...opts });
      } else {
        usages.push({ perRound: false, count: getLiteralValue(spos[0]) ?? 1, ...opts });
      }
    }
  }

  if (isOnce) {
    usages.push({ perRound: false, count: 1, visible: false, autoDecrease: true });
  }

  const stmts = subBlock?.directAction?.body ?? [];
  const hook = evaluator.classifyHookBody(stmts, src, lookup, errors);
  if (filters.length > 0) {
    hook.filters = filters;
  }

  const origin: AstSkillOrigin = {
    kind: "ast",
    astKind: isOnce ? "once" : "on",
    detailedEvent,
    ...(customEventInfo
      ? { customEvent: customEventInfo.name, customEventInline: customEventInfo.inline }
      : {}),
    listenTo,
    enableHandTriggering,
    enablePileTriggering,
    bypassDefeatedFilter,
    ...(asSkillType ? { asSkillType } : {}),
    ...(abortPreview ? { abortPreview: true } : {}),
    ...(usages.length > 0 ? { usages } : {}),
  };

  return {
    expectedTriggerOn,
    origin,
    hook,
  };
}

interface BuildEntitySkillsArgs {
  defInfo: DefineInfo;
  liveEntity: LiveEntityLike;
  attrs: GTSAttributeNode[];
  directActionStmts: AstNode[] | null;
  src: string;
  lookup: LookupFn;
  evaluator: AstEvaluator;
  queryPool: QueryPool;
  coreMod: CoreModule;
  customEventsByBinding: Map<string, CustomEventInfo>;
  errors: string[];
  isCard: boolean;
}

function buildExpectedEntitySkillsAndMeta({
  defInfo,
  liveEntity,
  attrs,
  directActionStmts,
  src,
  lookup,
  evaluator,
  queryPool,
  coreMod,
  customEventsByBinding,
  errors,
  isCard,
}: BuildEntitySkillsArgs): {
  expectedSkills: ExpectedSkillSpec[];
  associatedExtensionId: unknown;
  snippets: SnippetIr[];
  stagedHooks: HookIr[];
  macros: Record<string, unknown>;
} {
  const expectedSkillList: ExpectedSkillSpec[] = [];
  const handSkills: ExpectedSkillSpec[] = [];
  let doSameWhenDisposedSpec: ExpectedSkillSpec | null = null;
  let onlySelfHci = false;
  const stagedHooks: HookIr[] = [];
  const snippets: SnippetIr[] = [];
  const macros: Record<string, unknown> = {};
  const cardFilters: FilterExprIr[] = [];
  let associatedExtensionId: unknown = null;

  for (const a of attrs) {
    const an = attrName(a);
    const pos = a.body.positionalAttributes?.attributes ?? [];

    if (an === "associateExtension") {
      const ev = evaluator.evalStaticValue(pos[0], src, lookup);
      if (ev.ok) {
        associatedExtensionId = ev.value;
      }
    } else if (an === "filter") {
      if (pos[0]) {
        cardFilters.push(evaluator.extractFilterExpr(pos[0], "filter", src, lookup, errors));
      }
    } else if (an === "defineSnippet") {
      let name = "default";
      if (pos[0]?.type === "Literal" && typeof pos[0].value === "string") {
        name = pos[0].value;
      } else if (pos[0]?.type === "Identifier" && pos.length === 2) {
        name = pos[0].name;
      }
      const stmts = a.body.namedAttributes?.directAction?.body ?? [];
      const hook = evaluator.classifyHookBody(stmts, src, lookup, errors, "snippet");
      snippets.push({ name, hook });
    } else if (an === "shield") {
      const count = getLiteralValue(pos[0]) ?? 0;
      const maxArg = pos[1];
      const max =
        maxArg === undefined
          ? count
          : maxArg.type === "Literal" && maxArg.value === "open"
            ? "open"
            : getLiteralValue(maxArg);
      macros.shield = { count, max };
      expectedSkillList.push({
        expectedTriggerOn: "modifyDamage3",
        origin: {
          kind: "builtin",
          builtin: "shield",
          params: { count, max, entityType: liveEntity.type },
        },
        hook: null,
      });
    } else if (an === "prepare") {
      const skEv = evaluator.evalStaticValue(pos[0], src, lookup);
      const skillTarget =
        pos[0]?.type === "Literal" && pos[0].value === "normal"
          ? "normal"
          : skEv.ok
            ? skEv.value
            : getIdentName(pos[0]);
      const prepOpts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.prepare = { skill: skillTarget, ...prepOpts };
      expectedSkillList.push({
        expectedTriggerOn: "replaceAction",
        origin: {
          kind: "builtin",
          builtin: "prepareReplace",
          params: { skill: skillTarget, ...prepOpts },
        },
        hook: null,
      });
      expectedSkillList.push({
        expectedTriggerOn: "onSwitchActive",
        origin: {
          kind: "builtin",
          builtin: "prepareSwitch",
          params: { skill: skillTarget },
        },
        hook: null,
      });
    } else if (an === "nightsoulsBlessing") {
      const count = getLiteralValue(pos[0]) ?? 0;
      const nsOpts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.nightsoulsBlessing = { count, ...nsOpts };
      if (nsOpts.autoDispose) {
        expectedSkillList.push({
          expectedTriggerOn: "onBeforeAction",
          origin: {
            kind: "builtin",
            builtin: "nightsoulAutoDispose",
            params: { count },
          },
          hook: null,
        });
      }
    } else if (an === "duration") {
      const val = getLiteralValue(pos[0]) ?? 1;
      const opts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.duration = { value: val, ...opts };
    } else if (an === "oneDuration") {
      const opts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.oneDuration = { value: 1, visible: false, ...opts };
    } else if (an === "hint") {
      const iconEv = evaluator.evalStaticValue(pos[0], src, lookup);
      const hintOpts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.hint = {
        icon: iconEv.ok ? iconEv.value : null,
        ...hintOpts,
      };
      if (hintOpts.dynamicPreset === "swirled") {
        expectedSkillList.push({
          expectedTriggerOn: "onDamageOrHeal",
          origin: {
            kind: "builtin",
            builtin: "hintSwirled",
            params: { icon: iconEv.ok ? iconEv.value : null },
          },
          hook: null,
        });
      } else if (hintOpts.dynamicPreset === "chpeDamaged") {
        expectedSkillList.push({
          expectedTriggerOn: "onDamageOrHeal",
          origin: {
            kind: "builtin",
            builtin: "hintChpeDamaged",
            params: { icon: iconEv.ok ? iconEv.value : null },
          },
          hook: null,
        });
      }
    } else if (an === "food" && liveEntity.type === "eventCard") {
      const isCombat = pos[0]?.type === "Literal" && pos[0].value === "combat";
      const opts = extractSimpleOptions(a, src, lookup, evaluator.evalStaticValue);
      macros.food = { combat: isCombat, ...opts };
      if (isCombat) {
        // Also register upstream's satiated query in QueryPool
        queryPool.registerQueryObject(
          coreMod.$.my.character.exclude(coreMod.$.has.typeStatus.def(SATIATED_STATUS_ID)),
        );
      }
    } else if (an === "talent") {
      const whoEv = evaluator.evalStaticValue(pos[0], src, lookup);
      const defaultReq = liveEntity.type === "equipment" ? "actionSkill" : "action";
      const req = pos[1] ? getIdentOrLiteral(pos[1]) : defaultReq;
      const whoVal = whoEv.ok ? whoEv.value : undefined;
      macros.talent = {
        characters: Array.isArray(whoVal) ? whoVal : [whoVal],
        requires: req,
      };
    } else if (an === "weapon") {
      macros.weapon = getIdentOrLiteral(pos[0]) ?? null;
    } else if (an === "artifact") {
      macros.artifact = true;
    } else if (an === "adventureSpot") {
      macros.adventureSpot = true;
    } else if (an === "elementalBlessing") {
      const t1 = evaluator.evalStaticValue(pos[0], src, lookup);
      const t2 = evaluator.evalStaticValue(pos[1], src, lookup);
      const blessingParams: Record<string, unknown> = {
        diceType1: t1.ok ? t1.value : null,
        diceType2: t2.ok ? t2.value : null,
      };
      macros.elementalBlessing = blessingParams;
      expectedSkillList.push({
        expectedTriggerOn: "onActionPhase",
        origin: {
          kind: "builtin",
          builtin: "elementalBlessingAutoPlay",
          params: blessingParams,
        },
        hook: null,
      });
    } else if (an === "technique") {
      const techAttrs = a.body.namedAttributes?.attributes ?? [];
      const techMeta: Record<string, unknown> = {};
      for (const ta of techAttrs) {
        const tan = attrName(ta);
        if (tan === "nightsoul") {
          const nOpts = extractSimpleOptions(ta, src, lookup, evaluator.evalStaticValue);
          const alsoDispose = nOpts.alsoDisposeNightsoulsBlessing !== false;
          techMeta.nightsoul = { alsoDisposeNightsoulsBlessing: alsoDispose };
          expectedSkillList.push({
            expectedTriggerOn: "onBeforeAction",
            origin: {
              kind: "builtin",
              builtin: "techniqueNightsoulDispose",
              params: {},
            },
            hook: null,
          });
          if (alsoDispose) {
            expectedSkillList.push({
              expectedTriggerOn: "onDispose",
              origin: {
                kind: "builtin",
                builtin: "techniqueNightsoulSelfDispose",
                params: {},
              },
              hook: null,
            });
          }
        } else if (tan === "skill") {
          const skBlock = ta.body.namedAttributes;
          const skAttrs = skBlock?.attributes ?? [];
          const skStmts = skBlock?.directAction?.body ?? [];
          const skFilters: FilterExprIr[] = [];
          const skUsages: Record<string, unknown>[] = [];
          for (const sa of skAttrs) {
            const san = attrName(sa);
            const spos = sa.body.positionalAttributes?.attributes ?? [];
            if (san === "filter" && spos[0]) {
              skFilters.push(evaluator.extractFilterExpr(spos[0], "filter", src, lookup, errors));
            } else if (san === "usage") {
              const opts = extractSimpleOptions(sa, src, lookup, evaluator.evalStaticValue);
              if (getIdentOrLiteral(spos[0]) === "perRound") {
                skUsages.push({ perRound: true, count: getLiteralValue(spos[1]) ?? 1, ...opts });
              } else {
                skUsages.push({ perRound: false, count: getLiteralValue(spos[0]) ?? 1, ...opts });
              }
            }
          }
          const skHook = evaluator.classifyHookBody(skStmts, src, lookup, errors);
          if (skFilters.length > 0) {
            skHook.filters = skFilters;
          }
          const skTargetQueries = buildTargetQueriesForInitiative(
            defInfo,
            "technique",
            skAttrs,
            src,
            lookup,
            evaluator,
            queryPool,
            coreMod,
            errors,
          );
          expectedSkillList.push({
            expectedTriggerOn: "initiative",
            targetQueries: skTargetQueries,
            origin: {
              kind: "ast",
              astKind: "techniqueSkill",
              ...(skUsages.length > 0 ? { usages: skUsages } : {}),
            },
            hook: skHook,
          });
        }
      }
      macros.technique = techMeta;
    } else if (an === "on" || an === "once") {
      const evNode = pos[0];
      const markNode = pos[1];
      const evName = getIdentOrLiteral(evNode);

      if (an === "on" && evName === "staged") {
        const stmts = a.body.namedAttributes?.directAction?.body ?? [];
        stagedHooks.push(evaluator.classifyHookBody(stmts, src, lookup, errors));
      } else if (
        an === "on" &&
        liveEntity.type === "eventCard" &&
        evName === "selfDiscard" &&
        markNode?.type === "Literal" &&
        markNode.value === "=play"
      ) {
        const subAttrs = a.body.namedAttributes?.attributes ?? [];
        const filters: FilterExprIr[] = [];
        let abortPreview = false;
        for (const sa of subAttrs) {
          const san = attrName(sa);
          const firstPos = sa.body.positionalAttributes?.attributes?.[0];
          if (san === "when" && firstPos) {
            filters.push(evaluator.extractFilterExpr(firstPos, "when", src, lookup, errors));
          } else if (san === "abortPreview") {
            abortPreview = true;
          }
        }
        doSameWhenDisposedSpec = {
          expectedTriggerOn: "onDispose",
          origin: {
            kind: "builtin",
            builtin: "selfDiscardEqualsPlay",
            params: { abortPreview },
          },
          hook:
            filters.length > 0
              ? { classification: "FastOp", ops: [], queries: [], filters }
              : null,
        };
      } else {
        const spec = extractTriggeredSkillSpec(
          a,
          an === "once",
          defInfo,
          src,
          lookup,
          evaluator,
          customEventsByBinding,
          errors,
        );
        if (liveEntity.type === "eventCard") {
          if (
            an === "on" &&
            evName === "selfHandCardInserted" &&
            markNode?.type === "Literal" &&
            markNode.value === "only"
          ) {
            onlySelfHci = true;
            spec.origin.onlySelfHci = true;
          }
          handSkills.push(spec);
        } else {
          expectedSkillList.push(spec);
        }
      }
    }
  }

  // Replicate upstream EntityModel.getSkills() & CardModel.getSkills() exact ordering!
  const entitySkills = [...expectedSkillList];
  if (liveEntity.disposeOnMasterDefeated) {
    entitySkills.unshift({
      expectedTriggerOn: "onDamageOrHeal",
      origin: {
        kind: "builtin",
        builtin: "disposeOnMasterDefeated",
        params: {},
      },
      hook: null,
    });
  }

  const varNames = Object.keys(liveEntity.varConfigs ?? {});
  const usagePerRoundVars = varNames.filter((n) => USAGE_PER_ROUND_NAMES.has(n)).sort();
  const hasDuration = Object.prototype.hasOwnProperty.call(liveEntity.varConfigs ?? {}, "duration");
  if (usagePerRoundVars.length > 0 || hasDuration) {
    entitySkills.push({
      expectedTriggerOn: "onRoundEnd",
      origin: {
        kind: "builtin",
        builtin: "roundEndCleanup",
        params: {
          resetUsagePerRound: usagePerRoundVars,
          decreaseDuration: hasDuration,
        },
      },
      hook: null,
    });
  }

  let finalExpected = entitySkills;
  if (isCard) {
    const playTargetQueries = buildTargetQueriesForInitiative(
      defInfo,
      liveEntity.type,
      attrs,
      src,
      lookup,
      evaluator,
      queryPool,
      coreMod,
      errors,
    );
    let playSpec: ExpectedSkillSpec;
    if (liveEntity.type === "eventCard") {
      const playHook = evaluator.classifyHookBody(directActionStmts ?? [], src, lookup, errors);
      if (cardFilters.length > 0) {
        playHook.filters = cardFilters;
      }
      playSpec = {
        expectedTriggerOn: "initiative",
        targetQueries: playTargetQueries,
        origin: {
          kind: "ast",
          astKind: "playCardEvent",
          ...(onlySelfHci ? { onlySelfHci: true } : {}),
        },
        hook: playHook,
      };
    } else {
      playSpec = {
        expectedTriggerOn: "initiative",
        targetQueries: playTargetQueries,
        origin: {
          kind: "builtin",
          builtin: liveEntity.type === "equipment" ? "playCardEquipment" : "playCardSupport",
          params: {
            hasStagedHooks: stagedHooks.length > 0,
            ...(macros.adventureSpot ? { emitsOnAdventure: true } : {}),
          },
        },
        hook:
          cardFilters.length > 0
            ? { classification: "FastOp", ops: [], queries: [], filters: cardFilters }
            : null,
      };
    }

    const finalHandSkills = [...handSkills];
    if (doSameWhenDisposedSpec) {
      finalHandSkills.push(doSameWhenDisposedSpec);
    }
    finalExpected = [...finalHandSkills, playSpec, ...entitySkills];
  }

  return {
    expectedSkills: finalExpected,
    associatedExtensionId,
    snippets,
    stagedHooks,
    macros: sortRecord(macros),
  };
}

function alignSkillsWithLive(
  ownerLabel: string,
  liveSkills: LiveSkill[],
  expectedSkills: ExpectedSkillSpec[],
  errors: string[],
): SkillIr[] {
  if (liveSkills.length !== expectedSkills.length) {
    errors.push(
      `Skill count mismatch for ${ownerLabel}: live GameData has ${liveSkills.length}, AST+vm_impl produced ${expectedSkills.length} (live=[${liveSkills.map((s) => s.triggerOn).join(",")}], expected=[${expectedSkills.map((s) => s.expectedTriggerOn).join(",")}])`,
    );
  }
  const out: SkillIr[] = [];
  const count = Math.min(liveSkills.length, expectedSkills.length);
  for (let i = 0; i < count; i++) {
    const live = liveSkills[i];
    const exp = expectedSkills[i];
    if (!live || !exp) {
      continue;
    }
    if (exp.expectedTriggerOn !== live.triggerOn) {
      errors.push(
        `Skill triggerOn mismatch for ${ownerLabel}[${i}] (id=${live.id}): live=${live.triggerOn}, expected=${exp.expectedTriggerOn}`,
      );
    }
    const entry: SkillIr = {
      id: live.id,
      ownerType: live.ownerType,
      skillType: live.skillType,
      triggerOn: live.triggerOn,
      usagePerRoundVariableName: live.usagePerRoundVariableName,
      origin: exp.origin,
    };
    if (live.initiativeSkillConfig) {
      const ic = live.initiativeSkillConfig;
      entry.initiativeConfig = {
        requiredCost: serializeCostMap(ic.requiredCost),
        costSize: ic.computed$costSize,
        diceCostSize: ic.computed$diceCostSize,
        gainEnergy: ic.gainEnergy,
        shouldFast: ic.shouldFast,
        alwaysCharged: ic.alwaysCharged,
        alwaysPlunging: ic.alwaysPlunging,
        hidden: ic.hidden,
        omitEvents: ic.omitEvents,
        targetQueries: exp.targetQueries ?? [],
      };
    }
    if (exp.hook) {
      entry.hook = exp.hook;
    }
    out.push(entry);
  }
  return out;
}

interface SkillContainer {
  skills: SkillIr[];
  stagedHooks?: HookIr[];
  snippets?: SnippetIr[];
}

interface VarContainer {
  id: number;
  type: string;
  name: string | null;
  varConfigs: Record<string, SerializedVarConfig>;
}

async function main(): Promise<void> {
  const tStart = performance.now();
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      [
        "Usage: node ts/src/compiler/export_gts_ir.ts [options]",
        "",
        "Options:",
        "  --gi-repo <path>   Path to genius-invokation repo (default: ../genius-invokation)",
        "  --out <path>       Write deterministic JSON IR to file",
        "  --stats            Print verified summary statistics",
        "  --version <ver>    GI version to resolve (default: latest v7.3.0)",
        "  --pretty           Pretty-print JSON output (2-space indent)",
        "  -h, --help         Show this help",
      ].join("\n"),
    );
    return;
  }

  const giRepo = path.resolve(opts.giRepo);
  const dataPkgJson = JSON.parse(
    fs.readFileSync(path.join(giRepo, "packages/data/package.json"), "utf8"),
  ) as { version: string };

  // 1. Load live upstream @gi-tcg/core, @gi-tcg/data, and @gi-tcg/gts-transpiler
  const [coreMod, coreDataMod, dataMod, transpilerMod] = (await Promise.all([
    import(pathToFileURL(path.join(giRepo, "packages/core/dist/index.js")).href),
    import(pathToFileURL(path.join(giRepo, "packages/core/dist/data.js")).href),
    import(pathToFileURL(path.join(giRepo, "packages/data/dist/index.js")).href),
    import(
      pathToFileURL(
        path.join(
          giRepo,
          "packages/data/node_modules/@gi-tcg/gts-transpiler/dist/index.js",
        ),
      ).href
    ),
  ])) as [CoreModule, CoreDataModule, DataModule, TranspilerModule];

  const gameData = dataMod.default(opts.version);
  const registry = dataMod.registry;
  const { DamageType, DiceType, Aura, Reaction } = coreMod;
  const { ListenTo, EXTENSION_ID_OFFSET } = coreDataMod;
  const enums: Record<string, Record<string, unknown>> = {
    DamageType,
    DiceType,
    Aura,
    Reaction,
    ListenTo,
  };

  const parseErrors: string[] = [];
  const extractionErrors: string[] = [];

  // 2. Parse all 166 active .gts files
  const srcDir = path.join(giRepo, "packages/data/src");
  const activeFiles = collectGtsFiles(srcDir, false);
  const parsedFiles: ParsedFileInfo[] = [];
  const fileBindings = new Map<string, Map<string, number>>();
  const globalBindings = new Map<string, number>();
  const customEventsByBinding = new Map<string, CustomEventInfo>();
  const definesByKey = new Map<string, IndexedDefineInfo>(); // `${category}:${id}` -> defInfo

  function indexParsedFile(info: ParsedFileInfo): void {
    parsedFiles.push(info);
    fileBindings.set(info.rel, info.localBindings);
    for (const def of info.defines) {
      if (def.bindingName && def.bindingAccess !== "private" && def.id !== null) {
        globalBindings.set(def.bindingName, def.id);
      }
      if (!def.reserved && def.id !== null) {
        const key = `${def.kind}:${def.id}`;
        if (!definesByKey.has(key)) {
          definesByKey.set(key, { ...def, fileInfo: info });
        }
      }
    }
    for (const ce of info.customEvents) {
      customEventsByBinding.set(ce.bindingName, ce);
    }
  }

  for (const fullPath of activeFiles) {
    const info = parseGtsFile(
      fullPath,
      srcDir,
      transpilerMod.parse,
      EXTENSION_ID_OFFSET,
      parseErrors,
    );
    if (info) {
      indexParsedFile(info);
    }
  }

  // Fallback: resolve any live GameData entities whose definition lives in old_versions/
  // (e.g., 303172 and 303228 manually pinned as `since` without `until` in upstream)
  const missingEntityIds = new Set<number>();
  for (const [id, ent] of gameData.entities) {
    if (!definesByKey.has(`${ent.type}:${id}`)) {
      missingEntityIds.add(id);
    }
  }
  const fallbackOldVersionFiles: string[] = [];
  if (missingEntityIds.size > 0) {
    const oldDir = path.join(srcDir, "old_versions");
    if (fs.existsSync(oldDir)) {
      for (const fullPath of collectGtsFiles(oldDir, true)) {
        const src = fs.readFileSync(fullPath, "utf8");
        let needed = false;
        for (const mid of missingEntityIds) {
          if (src.includes(String(mid))) {
            needed = true;
            break;
          }
        }
        if (!needed) {
          continue;
        }
        const info = parseGtsFile(
          fullPath,
          srcDir,
          transpilerMod.parse,
          EXTENSION_ID_OFFSET,
          parseErrors,
        );
        if (!info) {
          continue;
        }
        let matched = false;
        for (const def of info.defines) {
          if (!def.reserved && def.id !== null && missingEntityIds.has(def.id)) {
            definesByKey.set(`${def.kind}:${def.id}`, { ...def, fileInfo: info });
            missingEntityIds.delete(def.id);
            matched = true;
          }
        }
        if (matched) {
          fallbackOldVersionFiles.push(info.rel);
          fileBindings.set(info.rel, info.localBindings);
        }
      }
    }
  }

  // 3. Resolve static top-level array/query constants (e.g., SIMULANKA_SUMMONS, SIMULANKA_QUERY)
  const queryPool = new QueryPool(coreMod);
  const arrayConsts = new Map<string, unknown[]>();
  const queryConsts = new Map<string, QueryPoolEntry>();
  const exportedConstants: Record<string, unknown> = {};

  for (const info of parsedFiles) {
    const lookup = buildLookupForFile(info, fileBindings, globalBindings);
    for (const stmt of info.ast.body) {
      const decl = stmt.type === "ExportNamedDeclaration" ? stmt.declaration : stmt;
      if (decl?.type !== "VariableDeclaration") {
        continue;
      }
      for (const d of decl.declarations) {
        if (d.id.type !== "Identifier" || !d.init) {
          continue;
        }
        let initNode = unwrapTs(d.init);
        if (initNode.type === "ArrowFunctionExpression" && initNode.params.length === 0) {
          initNode = unwrapTs(initNode.body);
        }
        if (initNode.type === "ArrayExpression") {
          const vals: unknown[] = [];
          let ok = true;
          for (const el of initNode.elements) {
            if (!el) {
              ok = false;
              break;
            }
            const uel = unwrapTs(el);
            if (uel.type === "SpreadElement" && uel.argument.type === "Identifier") {
              const spreadArr = arrayConsts.get(uel.argument.name);
              if (spreadArr !== undefined) {
                vals.push(...spreadArr);
              } else {
                ok = false;
                break;
              }
            } else if (uel.type === "Identifier" && lookup(uel.name) !== undefined) {
              vals.push(lookup(uel.name));
            } else if (uel.type === "Literal") {
              vals.push(uel.value);
            } else {
              ok = false;
              break;
            }
          }
          if (ok) {
            arrayConsts.set(d.id.name, vals);
            exportedConstants[d.id.name] = { kind: "array", values: vals, sourceFile: info.rel };
          }
        }
      }
    }
  }

  const evaluator = createAstEvaluator({
    coreMod,
    queryPool,
    enums,
    customEventsByBinding,
    arrayConsts,
    queryConsts,
  });

  // Second pass for top-level query constants (SIMULANKA_QUERY) and static maps (sampleMap, dmgBonusMap)
  for (const info of parsedFiles) {
    const lookup = buildLookupForFile(info, fileBindings, globalBindings);
    for (const stmt of info.ast.body) {
      const decl = stmt.type === "ExportNamedDeclaration" ? stmt.declaration : stmt;
      if (decl?.type !== "VariableDeclaration") {
        continue;
      }
      for (const d of decl.declarations) {
        if (d.id.type !== "Identifier" || !d.init) {
          continue;
        }
        const initNode = unwrapTs(d.init);
        if (isDollarExpr(initNode)) {
          const res = evaluator.evalDollarQuery(initNode, info.src, lookup);
          if (res.ok && res.params.length === 0) {
            queryConsts.set(d.id.name, res.entry);
            exportedConstants[d.id.name] = {
              kind: "query",
              _entry: res.entry,
              sourceFile: info.rel,
            };
          }
        } else if (initNode.type === "ObjectExpression") {
          const entries: Record<string, unknown> = {};
          let ok = true;
          for (const prop of initNode.properties) {
            if (prop.type !== "Property") {
              ok = false;
              break;
            }
            let key: string;
            if (prop.computed) {
              const kev = evaluator.evalStaticValue(prop.key, info.src, lookup);
              if (!kev.ok) {
                ok = false;
                break;
              }
              key = String(kev.value);
            } else {
              key =
                prop.key.type === "Identifier"
                  ? prop.key.name
                  : String(getLiteralValue(prop.key));
            }
            const vev = evaluator.evalStaticValue(prop.value, info.src, lookup);
            if (!vev.ok) {
              ok = false;
              break;
            }
            entries[key] = vev.value;
          }
          if (ok && Object.keys(entries).length > 0) {
            exportedConstants[d.id.name] = {
              kind: "map",
              entries: sortRecord(entries),
              sourceFile: info.rel,
            };
          }
        }
      }
    }
  }

  // 4. Resolve standalone character initiativeSkills & passiveSkills from upstream registry
  const resolver = coreMod.createOfficialVersionResolver(opts.version);
  function resolveStoreMap<T>(storeMap: Map<number, T[]>): Map<number, T> {
    const out = new Map<number, T>();
    for (const [id, defs] of storeMap) {
      const chosen = resolver(defs);
      if (chosen) {
        out.set(id, chosen);
      }
    }
    return out;
  }

  const resolvedInitSkills = resolveStoreMap(registry.dataStore.initiativeSkills);
  const resolvedPassiveSkills = resolveStoreMap(registry.dataStore.passiveSkills);
  const resolvedCharEntries = resolveStoreMap(registry.dataStore.characters);

  // Build standalone skills IR (indexed by skill id for reuse in characters + top-level skills array)
  const standaloneSkills: StandaloneSkillIr[] = [];
  const initSkillIrById = new Map<number, SkillIr>();
  const passiveSkillIrById = new Map<number, PassiveStandaloneSkillIr>();

  for (const id of [...resolvedInitSkills.keys()].sort((a, b) => a - b)) {
    const entry = resolvedInitSkills.get(id);
    if (!entry) {
      continue;
    }
    const liveSkill = entry.skill;
    const defInfo = definesByKey.get(`skill:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for initiativeSkill ${id}`);
      continue;
    }
    const lookup = buildLookupForFile(defInfo.fileInfo, fileBindings, globalBindings);
    const block = defInfo.stmt.body.body.namedAttributes;
    const attrs = block?.attributes ?? [];
    const stmts = block?.directAction?.body ?? [];

    let associatedExtensionId: unknown = null;
    const filters: FilterExprIr[] = [];
    for (const a of attrs) {
      const an = attrName(a);
      const pos = a.body.positionalAttributes?.attributes ?? [];
      if (an === "associateExtension") {
        const ev = evaluator.evalStaticValue(pos[0], defInfo.src, lookup);
        if (ev.ok) {
          associatedExtensionId = ev.value;
        }
      } else if (an === "filter" && pos[0]) {
        filters.push(
          evaluator.extractFilterExpr(pos[0], "filter", defInfo.src, lookup, extractionErrors),
        );
      }
    }

    const hook = evaluator.classifyHookBody(stmts, defInfo.src, lookup, extractionErrors);
    if (filters.length > 0) {
      hook.filters = filters;
    }
    const targetQueries = buildTargetQueriesForInitiative(
      defInfo,
      "character",
      attrs,
      defInfo.src,
      lookup,
      evaluator,
      queryPool,
      coreMod,
      extractionErrors,
    );

    const ic = liveSkill.initiativeSkillConfig;
    if (!ic) {
      extractionErrors.push(`Missing initiativeSkillConfig for initiativeSkill ${id}`);
      continue;
    }
    const skillIr: SkillIr = {
      id: liveSkill.id,
      ownerType: liveSkill.ownerType,
      skillType: liveSkill.skillType,
      triggerOn: liveSkill.triggerOn,
      usagePerRoundVariableName: liveSkill.usagePerRoundVariableName,
      origin: {
        kind: "ast",
        astKind: "characterSkill",
      },
      initiativeConfig: {
        requiredCost: serializeCostMap(ic.requiredCost),
        costSize: ic.computed$costSize,
        diceCostSize: ic.computed$diceCostSize,
        gainEnergy: ic.gainEnergy,
        shouldFast: ic.shouldFast,
        alwaysCharged: ic.alwaysCharged,
        alwaysPlunging: ic.alwaysPlunging,
        hidden: ic.hidden,
        omitEvents: ic.omitEvents,
        targetQueries,
      },
      hook,
    };

    initSkillIrById.set(id, skillIr);
    standaloneSkills.push({
      id,
      kind: "initiative",
      name: defInfo.bindingName,
      sourceFile: defInfo.rel,
      version: entry.version,
      associatedExtensionId,
      skill: skillIr,
    });
  }

  for (const id of [...resolvedPassiveSkills.keys()].sort((a, b) => a - b)) {
    const entry = resolvedPassiveSkills.get(id);
    if (!entry) {
      continue;
    }
    const defInfo = definesByKey.get(`skill:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for passiveSkill ${id}`);
      continue;
    }
    const lookup = buildLookupForFile(defInfo.fileInfo, fileBindings, globalBindings);
    const outerAttrs = defInfo.stmt.body.body.namedAttributes?.attributes ?? [];
    const skillTypeAttr = outerAttrs.find((a) => attrName(a) === "skillType");
    const passiveAttrs = skillTypeAttr?.body.namedAttributes?.attributes ?? [];

    let outerExtId: unknown = null;
    for (const a of outerAttrs) {
      if (attrName(a) === "associateExtension") {
        const ev = evaluator.evalStaticValue(
          a.body.positionalAttributes?.attributes?.[0],
          defInfo.src,
          lookup,
        );
        if (ev.ok) {
          outerExtId = ev.value;
        }
      }
    }

    const { expectedSkills, associatedExtensionId, snippets, macros } =
      buildExpectedEntitySkillsAndMeta({
        defInfo,
        liveEntity: {
          type: "character",
          varConfigs: entry.varConfigs,
          disposeOnMasterDefeated: false,
        },
        attrs: passiveAttrs,
        directActionStmts: null,
        src: defInfo.src,
        lookup,
        evaluator,
        queryPool,
        coreMod,
        customEventsByBinding,
        errors: extractionErrors,
        isCard: false,
      });

    const alignedSkills = alignSkillsWithLive(
      `passiveSkill:${id}`,
      entry.skills,
      expectedSkills,
      extractionErrors,
    );

    const passiveIr: PassiveStandaloneSkillIr = {
      id,
      kind: "passive",
      name: defInfo.bindingName,
      sourceFile: defInfo.rel,
      version: entry.version,
      associatedExtensionId: associatedExtensionId ?? outerExtId,
      varConfigs: serializeVarConfigs(entry.varConfigs),
      ...(snippets.length > 0 ? { snippets } : {}),
      ...(Object.keys(macros).length > 0 ? { macros } : {}),
      skills: alignedSkills,
    };
    passiveSkillIrById.set(id, passiveIr);
    standaloneSkills.push(passiveIr);
  }

  standaloneSkills.sort((a, b) => a.id - b.id);

  // 5. Extract Characters
  const characters: CharacterIr[] = [];
  for (const id of [...gameData.characters.keys()].sort((a, b) => a - b)) {
    const ch = gameData.characters.get(id);
    if (!ch) {
      continue;
    }
    const chEntry = resolvedCharEntries.get(id);
    const defInfo = definesByKey.get(`character:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for character ${id}`);
    }

    // Reconstruct exact expanded skills list matching registry.ts resolve()
    const expandedSkills: SkillIr[] = [];
    for (const sid of chEntry?.skillIds ?? []) {
      const initSk = initSkillIrById.get(sid);
      if (initSk) {
        expandedSkills.push(initSk);
      } else {
        const passiveSk = passiveSkillIrById.get(sid);
        if (passiveSk) {
          expandedSkills.push(...passiveSk.skills);
        }
      }
    }
    if (expandedSkills.length !== ch.skills.length) {
      extractionErrors.push(
        `Character ${id} expanded skills mismatch: live=${ch.skills.length}, built=${expandedSkills.length}`,
      );
    } else {
      for (let i = 0; i < ch.skills.length; i++) {
        const expSk = expandedSkills[i];
        const liveSk = ch.skills[i];
        if (expSk && liveSk && (expSk.id !== liveSk.id || expSk.triggerOn !== liveSk.triggerOn)) {
          extractionErrors.push(
            `Character ${id} skill[${i}] mismatch: live=(${liveSk.id},${liveSk.triggerOn}), built=(${expSk.id},${expSk.triggerOn})`,
          );
        }
      }
    }

    characters.push({
      id: ch.id,
      name: defInfo?.bindingName ?? null,
      sourceFile: defInfo?.rel ?? null,
      version: ch.version,
      tags: [...ch.tags],
      maxHealth: ch.varConfigs.maxHealth?.initialValue ?? 0,
      maxEnergy: ch.varConfigs.maxEnergy?.initialValue ?? 0,
      varConfigs: serializeVarConfigs(ch.varConfigs),
      associatedNightsoulsBlessingId: ch.associatedNightsoulsBlessing?.id ?? null,
      enabledLunarReactions: [...ch.enabledLunarReactions],
      specialEnergy: ch.specialEnergy,
      declaredSkillIds: [...(chEntry?.skillIds ?? [])],
      skills: expandedSkills,
    });
  }

  // 6. Extract Entities (cards: eventCard/equipment/support, summons, statuses, combatStatuses)
  const cards: EntityIr[] = [];
  const summons: EntityIr[] = [];
  const statuses: EntityIr[] = [];
  const combatStatuses: EntityIr[] = [];

  for (const id of [...gameData.entities.keys()].sort((a, b) => a - b)) {
    const ent = gameData.entities.get(id);
    if (!ent) {
      continue;
    }
    const defInfo = definesByKey.get(`${ent.type}:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for ${ent.type}:${id}`);
      continue;
    }
    const lookup = buildLookupForFile(defInfo.fileInfo, fileBindings, globalBindings);
    const block = defInfo.stmt.body.body.namedAttributes;
    const attrs = block?.attributes ?? [];
    const directActionStmts = block?.directAction?.body ?? null;
    const isCard =
      ent.type === "eventCard" || ent.type === "equipment" || ent.type === "support";

    const { expectedSkills, associatedExtensionId, snippets, stagedHooks, macros } =
      buildExpectedEntitySkillsAndMeta({
        defInfo,
        liveEntity: ent,
        attrs,
        directActionStmts,
        src: defInfo.src,
        lookup,
        evaluator,
        queryPool,
        coreMod,
        customEventsByBinding,
        errors: extractionErrors,
        isCard,
      });

    const alignedSkills = alignSkillsWithLive(
      `${ent.type}:${id}`,
      ent.skills,
      expectedSkills,
      extractionErrors,
    );

    const entityIr: EntityIr = {
      id: ent.id,
      type: ent.type,
      name: defInfo.bindingName,
      sourceFile: defInfo.rel,
      version: ent.version,
      obtainable: ent.obtainable,
      disableTuning: ent.disableTuning,
      visibleVarName: ent.visibleVarName,
      hintText: ent.hintText,
      tags: [...ent.tags],
      varConfigs: serializeVarConfigs(ent.varConfigs),
      disposeWhenUsageIsZero: ent.disposeWhenUsageIsZero,
      disposeOnMasterDefeated: ent.disposeOnMasterDefeated,
      conflictWith: ent.conflictWith,
      associatedExtensionId,
      descriptionKeys: Object.keys(ent.descriptionDictionary).sort(),
      ...(Object.keys(macros).length > 0 ? { macros } : {}),
      ...(stagedHooks.length > 0 ? { stagedHooks } : {}),
      ...(snippets.length > 0 ? { snippets } : {}),
      skills: alignedSkills,
    };

    if (isCard) {
      cards.push(entityIr);
    } else if (ent.type === "summon") {
      summons.push(entityIr);
    } else if (ent.type === "status") {
      statuses.push(entityIr);
    } else if (ent.type === "combatStatus") {
      combatStatuses.push(entityIr);
    } else {
      extractionErrors.push(`Unexpected entity type '${ent.type}' for id ${id}`);
    }
  }

  // 7. Extract Attachments
  const attachments: AttachmentIr[] = [];
  for (const id of [...gameData.attachments.keys()].sort((a, b) => a - b)) {
    const att = gameData.attachments.get(id);
    if (!att) {
      continue;
    }
    const defInfo = definesByKey.get(`attachment:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for attachment:${id}`);
      continue;
    }
    const lookup = buildLookupForFile(defInfo.fileInfo, fileBindings, globalBindings);
    const block = defInfo.stmt.body.body.namedAttributes;
    const attrs = block?.attributes ?? [];

    const modifications: AttachmentModificationIr[] = [];
    for (const a of attrs) {
      const an = attrName(a);
      const pos = a.body.positionalAttributes?.attributes ?? [];
      if (an === "addCost" || an === "deductCost") {
        const modType = an === "addCost" ? "increaseCardCost" : "decreaseCardCost";
        const p0 = pos[0];
        const ev = evaluator.evalStaticValue(p0, defInfo.src, lookup);
        if (ev.ok && typeof ev.value === "number") {
          modifications.push({ type: modType, kind: "static", value: ev.value });
        } else if (p0) {
          modifications.push({
            type: modType,
            kind: "dynamicFn",
            source: defInfo.src.slice(p0.start, p0.end),
            ast: stripAstLocations(p0),
          });
        }
      } else if (an === "changeCostType") {
        const ev = evaluator.evalStaticValue(pos[0], defInfo.src, lookup);
        modifications.push({
          type: "changeCardCostType",
          kind: "static",
          toType: ev.ok ? ev.value : undefined,
        });
      } else if (an === "changeTuningTarget") {
        const ev = evaluator.evalStaticValue(pos[0], defInfo.src, lookup);
        modifications.push({
          type: "changeCardTuningTarget",
          kind: "static",
          tuningTarget: ev.ok ? ev.value : undefined,
        });
      } else if (an === "makeEffectless") {
        modifications.push({ type: "makeEffectless", kind: "static" });
      } else if (an === "disableTuning") {
        modifications.push({ type: "disableCardTuning", kind: "static" });
      }
    }

    const { expectedSkills, associatedExtensionId, snippets, macros } =
      buildExpectedEntitySkillsAndMeta({
        defInfo,
        liveEntity: { ...att, disposeOnMasterDefeated: false },
        attrs,
        directActionStmts: null,
        src: defInfo.src,
        lookup,
        evaluator,
        queryPool,
        coreMod,
        customEventsByBinding,
        errors: extractionErrors,
        isCard: false,
      });

    const alignedSkills = alignSkillsWithLive(
      `attachment:${id}`,
      att.skills,
      expectedSkills,
      extractionErrors,
    );

    attachments.push({
      id: att.id,
      type: att.type,
      name: defInfo.bindingName,
      sourceFile: defInfo.rel,
      version: att.version,
      tags: [...att.tags],
      visibleVarName: att.visibleVarName,
      varConfigs: serializeVarConfigs(att.varConfigs),
      descriptionKeys: Object.keys(att.descriptionDictionary).sort(),
      associatedExtensionId,
      modifications,
      ...(Object.keys(macros).length > 0 ? { macros } : {}),
      ...(snippets.length > 0 ? { snippets } : {}),
      skills: alignedSkills,
    });
  }

  // 8. Extract Extensions
  const extensions: ExtensionIr[] = [];
  for (const id of [...gameData.extensions.keys()].sort((a, b) => a - b)) {
    const ext = gameData.extensions.get(id);
    if (!ext) {
      continue;
    }
    const defInfo = definesByKey.get(`extension:${id}`);
    if (!defInfo) {
      extractionErrors.push(`Missing .gts AST for extension:${id}`);
      continue;
    }
    const lookup = buildLookupForFile(defInfo.fileInfo, fileBindings, globalBindings);
    const attrs = defInfo.stmt.body.body.namedAttributes?.attributes ?? [];
    const expectedSkills: ExpectedSkillSpec[] = [];
    for (const a of attrs) {
      if (attrName(a) !== "mutateWhen") {
        continue;
      }
      const pos = a.body.positionalAttributes?.attributes ?? [];
      const evName = getIdentOrLiteral(pos[0]);
      const fnNode = pos[1];
      if (!fnNode) {
        continue;
      }
      const { queries, referencedSymbols } = evaluator.collectQueriesAndSymbols(
        fnNode,
        defInfo.src,
        lookup,
        extractionErrors,
      );
      expectedSkills.push({
        expectedTriggerOn: typeof evName === "string" ? evName : null,
        origin: {
          kind: "ast",
          astKind: "extensionMutate",
          event: evName,
        },
        hook: {
          classification: "NativeHook",
          reasons: ["extensionMutate"],
          source: defInfo.src.slice(fnNode.start, fnNode.end),
          ast: stripAstLocations(fnNode),
          referencedSymbols,
          queries,
        },
      });
    }

    const alignedSkills = alignSkillsWithLive(
      `extension:${id}`,
      ext.skills,
      expectedSkills,
      extractionErrors,
    );

    extensions.push({
      id: ext.id,
      idHint: defInfo.idHint,
      name: defInfo.bindingName,
      sourceFile: defInfo.rel,
      version: ext.version,
      description: ext.description,
      schema: ext.schema,
      initialState: ext.initialState,
      skills: alignedSkills,
    });
  }

  // 9. Finalize deterministic QueryPool and patch all `_entry` -> `queryId`
  queryPool.finalize();

  const queriesOut = queryPool.list.map((q) => ({
    queryId: q.queryId,
    sexpr: q.sexpr,
    sexprString: q.sexprString,
    shape: q.shape,
    isDynamic: q.isDynamic,
    paramCount: q.paramCount,
  }));

  const resolvedCharacters = resolveQueryIds(characters);
  const resolvedStandaloneSkills = resolveQueryIds(standaloneSkills);
  const resolvedCards = resolveQueryIds(cards);
  const resolvedSummons = resolveQueryIds(summons);
  const resolvedStatuses = resolveQueryIds(statuses);
  const resolvedCombatStatuses = resolveQueryIds(combatStatuses);
  const resolvedAttachments = resolveQueryIds(attachments);
  const resolvedExtensions = resolveQueryIds(extensions);
  const resolvedConstants = resolveQueryIds(sortRecord(exportedConstants));
  const resolvedCustomEvents = [...customEventsByBinding.values()].sort((a, b) =>
    a.name.localeCompare(b.name),
  );

  // 10. Compute exact verified statistics
  let totalExpandedSkills = 0;
  let builtinSkillCount = 0;
  let astSkillCount = 0;
  let fastOpHooks = 0;
  let nativeHooks = 0;
  const hooksByCategory: Record<string, HookCategoryCount> = {};

  function countHook(category: string, hook: HookIr): void {
    let bucket = hooksByCategory[category];
    if (!bucket) {
      bucket = { total: 0, FastOp: 0, NativeHook: 0 };
      hooksByCategory[category] = bucket;
    }
    bucket.total++;
    if (hook.classification === "FastOp") {
      fastOpHooks++;
      bucket.FastOp++;
    } else {
      nativeHooks++;
      bucket.NativeHook++;
    }
  }

  const allSkillContainers: readonly (readonly SkillContainer[])[] = [
    resolvedCards,
    resolvedSummons,
    resolvedStatuses,
    resolvedCombatStatuses,
    resolvedAttachments,
    resolvedExtensions,
  ];

  // Count total expanded SkillDefinitions across GameData (matches GameData directly)
  for (const ch of resolvedCharacters) {
    totalExpandedSkills += ch.skills.length;
  }
  for (const arr of allSkillContainers) {
    for (const ent of arr) {
      totalExpandedSkills += ent.skills.length;
    }
  }

  // Count unique executable hooks (avoid double-counting shared character initiative skills)
  for (const sk of resolvedStandaloneSkills) {
    if (sk.kind === "initiative") {
      astSkillCount++;
      if (sk.skill.hook) {
        countHook("characterSkill", sk.skill.hook);
      }
    } else {
      for (const sub of sk.skills) {
        if (sub.origin.kind === "builtin") {
          builtinSkillCount++;
        } else {
          astSkillCount++;
          if (sub.hook) {
            countHook(sub.origin.astKind, sub.hook);
          }
        }
      }
      for (const sn of sk.snippets ?? []) {
        countHook("snippet", sn.hook);
      }
    }
  }

  for (const arr of allSkillContainers) {
    for (const ent of arr) {
      for (const sk of ent.skills) {
        if (sk.origin.kind === "builtin") {
          builtinSkillCount++;
        } else {
          astSkillCount++;
          if (sk.hook) {
            countHook(sk.origin.astKind, sk.hook);
          }
        }
      }
      for (const sh of ent.stagedHooks ?? []) {
        countHook("staged", sh);
      }
      for (const sn of ent.snippets ?? []) {
        countHook("snippet", sn.hook);
      }
    }
  }

  let maxVarsPerEntity = 0;
  let maxVarsOwner: string | null = null;
  let maxVarsNonChar = 0;
  let maxVarsNonCharOwner: string | null = null;

  for (const ch of resolvedCharacters) {
    const n = Object.keys(ch.varConfigs).length;
    if (n > maxVarsPerEntity) {
      maxVarsPerEntity = n;
      maxVarsOwner = `character:${ch.id} (${ch.name})`;
    }
  }
  const nonCharVarContainers: readonly (readonly VarContainer[])[] = [
    resolvedCards,
    resolvedSummons,
    resolvedStatuses,
    resolvedCombatStatuses,
    resolvedAttachments,
  ];
  for (const arr of nonCharVarContainers) {
    for (const ent of arr) {
      const n = Object.keys(ent.varConfigs).length;
      if (n > maxVarsPerEntity) {
        maxVarsPerEntity = n;
        maxVarsOwner = `${ent.type}:${ent.id} (${ent.name})`;
      }
      if (n > maxVarsNonChar) {
        maxVarsNonChar = n;
        maxVarsNonCharOwner = `${ent.type}:${ent.id} (${ent.name})`;
      }
    }
  }

  const cardBreakdown = {
    eventCard: resolvedCards.filter((c) => c.type === "eventCard").length,
    equipment: resolvedCards.filter((c) => c.type === "equipment").length,
    support: resolvedCards.filter((c) => c.type === "support").length,
  };

  const stats = {
    giVersion: opts.version ?? "latest (v7.3.0)",
    dataPackageVersion: dataPkgJson.version,
    activeGtsFiles: activeFiles.length,
    fallbackOldVersionFiles: fallbackOldVersionFiles.sort(),
    entitiesByKind: {
      characters: resolvedCharacters.length,
      skills: {
        total: resolvedStandaloneSkills.length,
        initiative: resolvedInitSkills.size,
        passive: resolvedPassiveSkills.size,
      },
      cards: {
        total: resolvedCards.length,
        ...cardBreakdown,
      },
      summons: resolvedSummons.length,
      statuses: resolvedStatuses.length,
      combatStatuses: resolvedCombatStatuses.length,
      attachments: resolvedAttachments.length,
      extensions: resolvedExtensions.length,
    },
    totalExpandedSkillDefinitions: totalExpandedSkills,
    uniqueSkillOrigins: {
      astAuthored: astSkillCount,
      upstreamBuiltin: builtinSkillCount,
    },
    hooks: {
      total: fastOpHooks + nativeHooks,
      FastOp: fastOpHooks,
      NativeHook: nativeHooks,
      byCategory: sortRecord(hooksByCategory),
    },
    variables: {
      maxPerEntity: maxVarsPerEntity,
      maxPerEntityOwner: maxVarsOwner,
      maxPerNonCharacterEntity: maxVarsNonChar,
      maxPerNonCharacterEntityOwner: maxVarsNonCharOwner,
    },
    queries: {
      totalUniqueSExprs: queriesOut.length,
      totalUniqueShapes: queryPool.byShape.size,
      staticSExprs: queriesOut.filter((q) => !q.isDynamic).length,
      dynamicSExprs: queriesOut.filter((q) => q.isDynamic).length,
    },
    customEvents: resolvedCustomEvents.length,
    errors: {
      parseErrors: parseErrors.length,
      extractionErrors: extractionErrors.length,
    },
  };

  const ir = {
    meta: {
      schemaVersion: 1,
      giVersion: stats.giVersion,
      dataPackageVersion: stats.dataPackageVersion,
      activeGtsFiles: stats.activeGtsFiles,
      fallbackOldVersionFiles: stats.fallbackOldVersionFiles,
      stats,
    },
    queries: queriesOut,
    customEvents: resolvedCustomEvents,
    constants: resolvedConstants,
    characters: resolvedCharacters,
    skills: resolvedStandaloneSkills,
    cards: resolvedCards,
    summons: resolvedSummons,
    statuses: resolvedStatuses,
    combatStatuses: resolvedCombatStatuses,
    attachments: resolvedAttachments,
    extensions: resolvedExtensions,
  };

  if (opts.out) {
    const json = opts.pretty ? JSON.stringify(ir, null, 2) + "\n" : JSON.stringify(ir) + "\n";
    fs.mkdirSync(path.dirname(path.resolve(opts.out)), { recursive: true });
    fs.writeFileSync(opts.out, json, "utf8");
  }

  const elapsedMs = performance.now() - tStart;

  if (opts.stats) {
    console.log(`=== GTS IR Export Stats (${elapsedMs.toFixed(1)} ms) ===`);
    console.log(`Data Package: ${stats.dataPackageVersion} | Resolved: ${stats.giVersion}`);
    console.log(
      `GTS Files Parsed: ${stats.activeGtsFiles} active` +
        (stats.fallbackOldVersionFiles.length > 0
          ? ` (+${stats.fallbackOldVersionFiles.length} legacy fallback: ${stats.fallbackOldVersionFiles.join(", ")})`
          : ""),
    );
    console.log("");
    console.log("Entities by Kind:");
    console.log(`  characters:     ${stats.entitiesByKind.characters}`);
    console.log(
      `  skills:         ${stats.entitiesByKind.skills.total} (${stats.entitiesByKind.skills.initiative} initiative + ${stats.entitiesByKind.skills.passive} passive)`,
    );
    console.log(
      `  cards:          ${stats.entitiesByKind.cards.total} (${stats.entitiesByKind.cards.eventCard} eventCard + ${stats.entitiesByKind.cards.equipment} equipment + ${stats.entitiesByKind.cards.support} support)`,
    );
    console.log(`  summons:        ${stats.entitiesByKind.summons}`);
    console.log(`  statuses:       ${stats.entitiesByKind.statuses}`);
    console.log(`  combatStatuses: ${stats.entitiesByKind.combatStatuses}`);
    console.log(`  attachments:    ${stats.entitiesByKind.attachments}`);
    console.log(`  extensions:     ${stats.entitiesByKind.extensions}`);
    console.log("");
    console.log(
      `Total Expanded SkillDefinitions (live GameData): ${stats.totalExpandedSkillDefinitions}`,
    );
    console.log(
      `  Unique Skill Origins: ${stats.uniqueSkillOrigins.astAuthored} AST-authored + ${stats.uniqueSkillOrigins.upstreamBuiltin} upstream-builtin`,
    );
    console.log("");
    console.log(
      `Executable Hooks (${stats.hooks.total} total): ${stats.hooks.FastOp} FastOp (${((100 * stats.hooks.FastOp) / stats.hooks.total).toFixed(1)}%) | ${stats.hooks.NativeHook} NativeHook (${((100 * stats.hooks.NativeHook) / stats.hooks.total).toFixed(1)}%)`,
    );
    for (const [cat, c] of Object.entries(stats.hooks.byCategory)) {
      console.log(
        `  ${cat.padEnd(18)} total=${String(c.total).padStart(4)}  FastOp=${String(c.FastOp).padStart(4)}  NativeHook=${String(c.NativeHook).padStart(4)}`,
      );
    }
    console.log("");
    console.log(
      `Max Variables per Entity: ${stats.variables.maxPerEntity} (${stats.variables.maxPerEntityOwner}) | non-character max: ${stats.variables.maxPerNonCharacterEntity} (${stats.variables.maxPerNonCharacterEntityOwner})`,
    );
    console.log(
      `Queries (SExprSchema.Query): ${stats.queries.totalUniqueSExprs} unique S-expressions (${stats.queries.staticSExprs} static, ${stats.queries.dynamicSExprs} dynamic) | ${stats.queries.totalUniqueShapes} unique Query shapes`,
    );
    console.log(`Custom Events: ${stats.customEvents}`);
    console.log(
      `Errors: ${stats.errors.parseErrors} parse errors, ${stats.errors.extractionErrors} extraction errors`,
    );
    if (opts.out) {
      console.log(`Wrote IR to: ${path.resolve(opts.out)}`);
    }
  } else if (!opts.out) {
    const json = opts.pretty ? JSON.stringify(ir, null, 2) + "\n" : JSON.stringify(ir) + "\n";
    process.stdout.write(json);
  }

  if (parseErrors.length > 0 || extractionErrors.length > 0) {
    for (const e of parseErrors) {
      console.error("[PARSE ERROR]", e);
    }
    for (const e of extractionErrors) {
      console.error("[EXTRACTION ERROR]", e);
    }
    process.exitCode = 1;
  }
}

await main();
