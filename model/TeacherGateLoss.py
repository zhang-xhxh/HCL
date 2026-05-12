import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class TeacherGateLoss(nn.Module):
    def __init__(self, num_teachers=9):
        super().__init__()
        self.gates = nn.Parameter(torch.ones(num_teachers) * 0.5)
        self.gate_reg = 1e-4

    def forward(self, teacher_losses):
        gate_weights = F.gumbel_softmax(self.gates, tau=1.0, hard=True)

        gated_teacher_loss = sum(w * l for w, l in zip(gate_weights, teacher_losses))

        reg_loss = self.gate_reg * torch.sum(gate_weights ** 2)

        total_loss = gated_teacher_loss + reg_loss
        return total_loss
