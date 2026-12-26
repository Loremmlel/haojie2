// 由 src/engine/commands/{timing,action-plans}.ts 生成，请勿手改。
command_kinds! {
    Move => "move",
    FinishMode => "finish-mode",
    Attack => "attack",
    React => "react",
    Summon => "summon",
    ExtraSummon => "extra-summon",
    ChooseSummons => "choose-summons",
    Deploy => "deploy",
    Charge => "charge",
    Equip => "equip",
    ActivateAura => "activate-aura",
    Reroll => "reroll",
    Begin => "begin",
    SkipSynthesis => "skip-synthesis",
    End => "end",
    Synthesize => "synthesize",
    Craft => "craft",
    ChooseShrine => "choose-shrine",
    FinishShrineSetup => "finish-shrine-setup",
    Skill => "skill",
    Cast => "cast",
    Clock => "clock",
    Shatter => "shatter",
}
enum Condition {
    Pending,
    Closing,
    Transit,
    Draft,
    Setup,
    Offer,
    Synthesis,
    BeforePlay,
}
fn check_timing(kind: CommandKind, mut active: impl FnMut(Condition) -> bool) -> Result<(), Failure> {
    if !matches!(kind, CommandKind::React) && active(Condition::Pending) {
        return Err(Failure::Invalid("请先处理当前待结算效果。"));
    }
    if !matches!(kind, CommandKind::React) && active(Condition::Closing) {
        return Err(Failure::Invalid("当前正在结算回合结束效果。"));
    }
    if !matches!(kind, CommandKind::React) && active(Condition::Transit) {
        return Err(Failure::Invalid("冲撞移动正在经过其他占位，必须先完成弹出或回到空地。"));
    }
    if !matches!(kind, CommandKind::ChooseShrine) && active(Condition::Draft) {
        return Err(Failure::Invalid("请先秘密选择神龛。"));
    }
    if !matches!(kind, CommandKind::Deploy | CommandKind::Equip | CommandKind::ActivateAura | CommandKind::FinishShrineSetup) && active(Condition::Setup) {
        return Err(Failure::Invalid("第0回合仅能部署、装备、启用或储存神龛。"));
    }
    if !matches!(kind, CommandKind::ChooseSummons) && active(Condition::Offer) {
        return Err(Failure::Invalid("请先从候选召唤中选出两个结果。"));
    }
    if !matches!(kind, CommandKind::Synthesize | CommandKind::SkipSynthesis | CommandKind::Craft | CommandKind::React) && active(Condition::Synthesis) {
        return Err(Failure::Invalid("请先选择合成，或跳过合成进入召唤。"));
    }
    if !matches!(kind, CommandKind::ChooseShrine | CommandKind::FinishShrineSetup | CommandKind::ActivateAura | CommandKind::ExtraSummon | CommandKind::ChooseSummons | CommandKind::Summon | CommandKind::Begin | CommandKind::Reroll | CommandKind::React | CommandKind::Synthesize | CommandKind::SkipSynthesis | CommandKind::Craft) && active(Condition::BeforePlay) {
        return Err(Failure::Invalid("先完成回合开始的召唤选择，再进入行动阶段。"));
    }
    Ok(())
}
pub(crate) fn reaction_preempts(kind: &str) -> bool {
    matches!(kind, "bounce")
}
