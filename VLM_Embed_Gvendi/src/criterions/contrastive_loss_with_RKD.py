import torch
import torch.nn as nn 
import torch.distributed as dist
import torch.nn.functional as F

class ContrastiveLossWithRKD(nn.Module):
    def __init__(self, args):
        super(ContrastiveLossWithRKD, self).__init__()
        self.args = args
        self.kd_loss_weight = self.args.kd_weight
        self.distance_weight = self.args.rkd_distance_weight
        self.angle_weight = self.args.rkd_angle_weight
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.process_rank = dist.get_rank()
        else:
            self.world_size = 1
            self.process_rank = 0

    def _dist_gather_tensor(self, t: torch.Tensor):
        t = t.contiguous()
        t_detached = t.detach()
        all_tensors = [torch.empty_like(t_detached) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t_detached)
        all_tensors[self.process_rank] = t
        return torch.cat(all_tensors, dim=0)
        
    def forward(self, distiller, input_data):
        self.distiller = distiller
        student_model = distiller.student
        teacher_model = distiller.teacher
        
        student_input_qry = input_data['student_inputs']['qry']
        student_input_pos = input_data['student_inputs']['pos']
        
        teacher_input_qry = input_data['teacher_inputs']['qry']
        teacher_input_pos = input_data['teacher_inputs']['pos']
        with torch.no_grad():
            teacher_model.eval()
            teacher_qry_reps, _, _, output_hidden_states = teacher_model.encode_input(teacher_input_qry)
            teacher_pos_reps, _, _, output_hidden_states = teacher_model.encode_input(teacher_input_pos)

        student_qry_reps, _, _, output_hidden_states = student_model.encode_input(student_input_qry)
        student_pos_reps, _, _, output_hidden_states = student_model.encode_input(student_input_pos)

        if self.world_size > 1:
            all_student_qry_reps = self._dist_gather_tensor(student_qry_reps)
            all_student_pos_reps = self._dist_gather_tensor(student_pos_reps)
            all_teacher_qry_reps = self._dist_gather_tensor(teacher_qry_reps)
            all_teacher_pos_reps = self._dist_gather_tensor(teacher_pos_reps)
        else:
            all_student_qry_reps = student_qry_reps
            all_student_pos_reps = student_pos_reps
            all_teacher_qry_reps = teacher_qry_reps
            all_teacher_pos_reps = teacher_pos_reps

        scores = student_model.compute_similarity(all_student_qry_reps, all_student_pos_reps)
        scores = scores.view(all_student_qry_reps.size(0), -1)
        target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
        target = target * (all_student_qry_reps.size(0) // all_student_pos_reps.size(0))
        contrastive_loss = nn.CrossEntropyLoss()(scores / self.distiller.temperature, target)
        
        distance_loss = self.compute_distance_loss(all_student_qry_reps, all_student_pos_reps, all_teacher_qry_reps, all_teacher_pos_reps)
        angle_loss = self.compute_angle_loss(all_student_qry_reps, all_student_pos_reps, all_teacher_qry_reps, all_teacher_pos_reps)

        kd_loss = (0.5 * distance_loss + 0.5 * angle_loss)

        total_loss = contrastive_loss + self.kd_loss_weight * kd_loss
        return {
            "loss": total_loss,
            "contrastive_loss": contrastive_loss,
            "kd_loss": kd_loss,
        }
    
    def pairwise_distance(self, x):
        x = x.float()
        norm = (x**2).sum(dim=1, keepdim=True)
        dist = (norm + norm.t() - 2.0 * torch.mm(x, x.t())).clamp_min(0.0)
        return dist
    
    def compute_distance_loss(self, student_qry, student_pos, teacher_qry, teacher_pos):
        
        student_repr = torch.cat([student_qry, student_pos], dim=0)
        teacher_repr = torch.cat([teacher_qry, teacher_pos], dim=0)
        
        dist_student = self.pairwise_distance(student_repr)
        dist_teacher = self.pairwise_distance(teacher_repr)
        
        mask = torch.triu(torch.ones_like(dist_student), diagonal=1).bool()
        dist_student = dist_student[mask]
        dist_teacher = dist_teacher[mask]
        
        mean_td = dist_teacher.mean().detach() + 1e-8
        mean_sd = dist_student.mean().detach() + 1e-8
        
        dist_student = dist_student / mean_sd
        dist_teacher = dist_teacher / mean_td
        
        diff = dist_student - dist_teacher
        abs_diff = torch.abs(diff)
        quadratic = 0.5 * (abs_diff ** 2)
        linear = abs_diff - 0.5
        
        loss = torch.where(abs_diff < 1.0, quadratic, linear)
        loss = loss.mean()
        return loss
    
    def angle_potentials(self, x):
        x = x.float()
        diffs = x.unsqueeze(0) - x.unsqueeze(1)
        e = F.normalize(diffs, p=2, dim=-1, eps=1e-8)
        
        cos_angles = torch.einsum('ijd,kjd->ijk', e, e)
        return cos_angles
    
    def compute_angle_loss(self, student_qry, student_pos, teacher_qry, teacher_pos):
        
        student_repr = torch.cat([student_qry, student_pos], dim=0)
        teacher_repr = torch.cat([teacher_qry, teacher_pos], dim=0)
        
        psi_student = self.angle_potentials(student_repr)
        psi_teacher = self.angle_potentials(teacher_repr)
        
        n = psi_student.size(0)
        mask = torch.ones((n, n, n), dtype=torch.bool, device=psi_student.device)
        idx = torch.arange(n, device=psi_student.device)
        mask[idx, idx, :] = 0
        mask[idx, :, idx] = 0
        mask[:, idx, idx] = 0
        
        psi_teacher = psi_teacher[mask]
        psi_student = psi_student[mask]
        
        diff = psi_student - psi_teacher
        abs_diff = torch.abs(diff)
        quadratic = 0.5 * (abs_diff ** 2)
        linear = abs_diff - 0.5
        loss = torch.where(abs_diff < 1.0, quadratic, linear)
        loss = loss.mean()
        return loss
        