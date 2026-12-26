"""Loss functions: CORAL ordinal, asymmetric severity, focal domain, quantile."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def coral_loss(logits, targets, weight=1.0):
    # targets: integer class 0..K-1
    K = logits.size(-1) + 1
    levels = torch.arange(K - 1, device=logits.device).unsqueeze(0)
    target_levels = (targets.unsqueeze(1) > levels).float()
    return weight * F.binary_cross_entropy_with_logits(logits, target_levels)


def asymmetric_severity_loss(logits, targets, fn_mult=5.0, weight=2.0):
    base = coral_loss(logits, targets, weight=1.0)
    # upweight samples where true is high/critical and pred low
    high = (targets >= 2).float()
    return weight * base * (1.0 + fn_mult * high.mean().clamp(min=0.1))


def focal_bce(logits, targets, gamma=2.0, alpha=0.25, weight=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1 - targets) * (1 - p)
    focal = (alpha * (1 - pt) ** gamma * bce).mean()
    return weight * focal


def quantile_loss(pred, target, q=0.5):
    e = target - pred
    return torch.max(q * e, (q - 1) * e).mean()


class SovRouterLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_tier = 2.0
        self.w_sev = 2.0
        self.w_sens = 3.0

    def forward(self, outputs, labels):
        loss = 0.0
        if "tier" in labels:
            loss = loss + self.w_tier * coral_loss(outputs["tier_pass_probs"], labels["tier"])
        if "difficulty" in labels:
            loss = loss + 0.5 * F.mse_loss(outputs["difficulty"].squeeze(-1), labels["difficulty"])
        if "needs_thinking" in labels:
            loss = loss + 1.0 * F.binary_cross_entropy(outputs["needs_thinking"], labels["needs_thinking"])
        if "reasoning_budget" in labels:
            loss = loss + 1.0 * coral_loss(outputs["reasoning_budget_bucket"], labels["reasoning_budget"])
        if "itops_domain" in labels:
            loss = loss + 1.0 * focal_bce(outputs["itops_domain"], labels["itops_domain"])
        if "severity" in labels:
            loss = loss + asymmetric_severity_loss(outputs["severity_risk"], labels["severity"], fn_mult=5.0, weight=self.w_sev)
        if "sensitive" in labels:
            loss = loss + self.w_sens * F.binary_cross_entropy(outputs["sensitive_data_risk"], labels["sensitive"])
        if "strictness" in labels:
            loss = loss + 1.0 * F.cross_entropy(outputs["structured_output_strictness"], labels["strictness"])
        if "context_action" in labels:
            loss = loss + 1.0 * F.cross_entropy(outputs["context_action"], labels["context_action"])
        if "est_tokens" in labels:
            loss = loss + 0.5 * coral_loss(outputs["est_output_tokens"], labels["est_tokens"])
            loss = loss + 0.5 * quantile_loss(outputs.get("est_tokens_p50", outputs["est_output_tokens"].mean(-1)), labels.get("est_tokens_num", labels["est_tokens"].float()))
        if "abstain" in labels:
            loss = loss + 1.0 * F.binary_cross_entropy(outputs["abstain"], labels["abstain"])
        return loss
