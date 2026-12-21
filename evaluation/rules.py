"""Apply the common evaluation rule during lift, transfer and hover."""
from hand_transfer_task import HandTransferPhase as Phase, HandTransferTaskEvaluator
from grasp_envelope import GraspEnvelopeEvaluator

RULES = ('Continue',)
DYNAMIC = (Phase.LIFT, Phase.TRANSFER, Phase.HOVER)
TERMINAL = (Phase.SUCCESS, Phase.FAILURE)


class TransferEvaluationTask(GraspEnvelopeEvaluator):
    """Continue scheduled motion during transient instability and detect drops."""
    def __init__(self, model, config, envelope_bounds_m, rule):
        if rule not in RULES:
            raise ValueError(rule)
        self.rule = rule
        super().__init__(model, config=config, envelope_bounds_m=envelope_bounds_m)

    def _advance(self, stable, support_active, fruit_in_target, dt):
        if self.phase in DYNAMIC:
            if self._current_envelope.get('outside_without_contact', False):
                self._drop_subreason = 'conservative_envelope_exit_no_hand_contact'
                self._fail('FRUIT_DROPPED')
                return
            if self.rule == 'Continue':
                duration, next_phase = {
                    Phase.LIFT: (self.config.lift_duration_s, Phase.TRANSFER),
                    Phase.TRANSFER: (self.config.transfer_duration_s, Phase.HOVER),
                    Phase.HOVER: (self.config.hover_duration_s, Phase.RELEASE),
                }[self.phase]
                if self.phase_elapsed_s >= duration:
                    self._set_phase(next_phase)
                return
        return HandTransferTaskEvaluator._advance(self, stable, support_active, fruit_in_target, dt)
