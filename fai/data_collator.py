import re

import torch
from chat_prompts import apply_generation_prompt


def last_boxed_span(text):
    """Return character bounds of the last complete, nonempty LaTeX box."""
    for match in reversed(list(re.finditer(r"\\boxed\s*\{", text))):
        depth = 1
        for brace in re.finditer(r"\\[{}]|[{}]", text[match.end():]):
            if brace[0].startswith("\\"):
                continue
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                close = match.end() + brace.start()
                if text[match.end():close].strip():
                    return match.start(), close + 1
                break
    return None


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Student: sees only the problem (with chat template)
    Teacher: sees problem + solution + transition prompt (with chat template)

    To enable batch-level operations (like original GKD), we pad prompts to the same length
    within each batch, and track the actual (unpadded) prompt lengths for loss masking.
    """

    def __init__(
        self,
        tokenizer,
        max_length=2048,
        reason_first=True,
        student_thinking=False,
        teacher_thinking=True,
        fai=False,
        fai_log_stats=False,
        cat=False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reason_first = reason_first
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking
        self.fai = fai
        self.fai_log_stats = fai_log_stats
        self.cat = cat
        if fai and (reason_first or not tokenizer.is_fast):
            raise ValueError("FAI requires a fast tokenizer and does not support reason_first.")

        # Prompt for reasoning about the solution before teaching
        self.reason_first_prompt = (
            "\n\nThe reference reasoning above arrives at the correct answer. "
            "Please analyze this solution and explain the key reasoning steps and problem-solving strategies employed. "
            "Do NOT use <think> tags. Do NOT derive your own solution. "
            "Simply analyze and explain the reference solution provided above.\n"
        )
        # Prompt for transitioning to teaching mode after reasoning
        self.transition_prompt = (
            "\n\nAfter reading the reference solution above, make sure you truly understand "
            "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
            "own words and independent reasoning, derive the same final answer to the problem above. "
            "Think step by step, explore different approaches, and don't be afraid to backtrack "
            "or reconsider if something doesn't work out:\n"
        )

        # Set padding side explicitly for consistency
        print(f"[DataCollator] Original padding_side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "right"
        print(f"[DataCollator] Set padding_side to: {self.tokenizer.padding_side}")
        print(f"[DataCollator] Reason first mode: {self.reason_first}")

    def __call__(self, features):

        batch_size = len(features)

        # Prepare student and teacher prompts using chat template (matching evaluation)
        student_prompts = []
        teacher_prompts = []
        reference_spans = []
        question_spans = []
        answer_spans = []
        teacher_reasoning_prompts = []  # NEW: for reason_first mode

        for feature in features:
            # Extract problem and solution from dataset
            # Handle different possible column names
            problem = feature["problem"]
            solution = feature["solution"]

            # Student prompt: just the problem with instruction (matching evaluation format)
            student_user_message = f"Problem: {problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            student_messages = [{"role": "user", "content": student_user_message}]

            # Apply chat template for student (matching evaluation)
            student_prompt = apply_generation_prompt(self.tokenizer, student_messages, self.student_thinking)
            student_prompts.append(student_prompt)

            if self.reason_first:
                # Reasoning prompt: ask teacher to analyze the solution
                reasoning_user_message = (
                    f"Problem: {problem}\n\n"
                    f"Here is a correct reasoning to this problem:"
                    f"=== Reference Reasoning Start ===\n"
                    f"{solution}\n"
                    f"=== Reference Reasoning End ===\n\n"
                    f"{self.reason_first_prompt}"
                )
                reasoning_messages = [{"role": "user", "content": reasoning_user_message}]
                reasoning_prompt = self.tokenizer.apply_chat_template(
                    reasoning_messages, tokenize=False, add_generation_prompt=True
                )
                teacher_reasoning_prompts.append(reasoning_prompt)

                # Teacher prompt will be constructed during training after reasoning
                # For now, create placeholder (will be replaced in training_step)
                teacher_prompts.append("")  # Placeholder
            else:
                # Original teacher prompt (unchanged)
                teacher_prefix = (
                    f"Problem: {problem}\n\n"
                    f"Here is a reference solution to this problem:\n"
                    f"=== Reference Solution Begin ===\n"
                )
                teacher_user_message = teacher_prefix + solution + (
                    f"\n=== Reference Solution End ===\n"
                    f"{self.transition_prompt}\n"
                    f"Please reason step by step, and put your final answer within \\boxed{{}}."
                )
                teacher_messages = [{"role": "user", "content": teacher_user_message}]

                # Apply chat template for teacher
                teacher_prompt = apply_generation_prompt(self.tokenizer, teacher_messages, self.teacher_thinking)
                teacher_prompts.append(teacher_prompt)
                if self.fai:
                    if not solution.strip() or teacher_prompt.count(teacher_user_message) != 1:
                        raise ValueError("FAI could not locate a nonempty reference in the rendered teacher prompt.")
                    start = teacher_prompt.index(teacher_user_message) + len(teacher_prefix)
                    reference_spans.append((start, start + len(solution)))
                    if self.cat:
                        question_start = start - len(teacher_prefix) + len("Problem: ")
                        question_spans.append((question_start, question_start + len(problem)))
                    if self.fai_log_stats:
                        box = last_boxed_span(solution)
                        answer_spans.append((start + box[0], start + box[1]) if box else (0, 0))

        # Tokenize WITHOUT padding first to get true lengths
        student_encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        student_prompt_lengths = [len(ids) for ids in student_encoded_no_pad["input_ids"]]

        # Find max lengths in this batch
        max_student_prompt_len = max(student_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        student_encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_prompt_len,
            return_tensors="pt",
        )

        result = {
            "student_prompts": student_encoded["input_ids"],
            "student_prompt_attention_mask": student_encoded["attention_mask"],
            "student_prompt_length": max_student_prompt_len,  # Single value for batch!
            # Keep individual lengths for proper masking
            "student_prompt_lengths_per_example": torch.tensor(student_prompt_lengths),
        }

        if self.reason_first:
            # Tokenize reasoning prompts
            reasoning_encoded_no_pad = self.tokenizer(
                teacher_reasoning_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            reasoning_prompt_lengths = [len(ids) for ids in reasoning_encoded_no_pad["input_ids"]]
            max_reasoning_prompt_len = max(reasoning_prompt_lengths)

            reasoning_encoded = self.tokenizer(
                teacher_reasoning_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_reasoning_prompt_len,
                return_tensors="pt",
            )

            # Tokenize transition prompt (this will be appended after reasoning)
            # Don't use chat template here - just the raw text
            transition_text = f"\n{self.transition_prompt}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            transition_encoded = self.tokenizer(
                [transition_text] * batch_size,
                padding=False,
                truncation=False,
                return_tensors="pt",
            )

            result.update(
                {
                    "teacher_reasoning_prompts": reasoning_encoded["input_ids"],
                    "teacher_reasoning_attention_mask": reasoning_encoded["attention_mask"],
                    "teacher_reasoning_prompt_length": max_reasoning_prompt_len,
                    "teacher_transition_tokens": transition_encoded["input_ids"],
                }
            )
        else:
            # Normal mode: tokenize teacher prompts
            teacher_encoded_no_pad = self.tokenizer(
                teacher_prompts,
                padding=False,
                truncation=not self.fai,
                max_length=None if self.fai else self.max_length,
            )
            teacher_prompt_lengths = [len(ids) for ids in teacher_encoded_no_pad["input_ids"]]
            max_teacher_prompt_len = max(teacher_prompt_lengths)
            if self.fai and max_teacher_prompt_len > self.max_length:
                raise ValueError("FAI teacher prompt exceeds max_length; truncation could invalidate the reference or assistant boundary.")

            teacher_encoded = self.tokenizer(
                teacher_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_teacher_prompt_len,
                return_tensors="pt",
                padding_side="left" if self.fai else None,
                return_offsets_mapping=self.fai,
            )

            result.update(
                {
                    "teacher_prompts": teacher_encoded["input_ids"],
                    "teacher_prompt_attention_mask": teacher_encoded["attention_mask"],
                    "teacher_prompt_length": max_teacher_prompt_len,
                    "teacher_prompt_lengths_per_example": torch.tensor(teacher_prompt_lengths),
                }
            )
            if self.fai:
                offsets = teacher_encoded["offset_mapping"]
                spans = torch.tensor(reference_spans)
                left, right = offsets.unbind(-1)
                reference = (right > spans[:, :1]) & (left < spans[:, 1:]) & (right > left)
                # A subword may include a newline at a span boundary, but it
                # must not include text from a delimiter or the instructions.
                for i, (start, end) in enumerate(reference_spans):
                    for j in (reference[i] & ((left[i] < start) | (right[i] > end))).nonzero().flatten().tolist():
                        a, b = offsets[i, j].tolist()
                        text = teacher_prompts[i]
                        if (a < start and text[a:start].strip()) or (b > end and text[end:b].strip()):
                            raise ValueError("FAI found a token spanning both the reference and non-reference text.")
                if not reference.any(dim=-1).all() or reference[:, -1].any() or not teacher_encoded["attention_mask"][:, -1].all():
                    raise ValueError("FAI requires reference tokens and a final, non-reference teacher prompt token.")
                result["teacher_reference_mask"] = reference
                if self.cat:
                    questions = torch.tensor(question_spans)
                    question = (right > questions[:, :1]) & (left < questions[:, 1:]) & (right > left)
                    if not question.any(dim=-1).all() or (question & reference).any():
                        raise ValueError("CAT requires a nonempty question span disjoint from the reference.")
                    result["teacher_question_mask"] = question
                if self.fai_log_stats:
                    boxes = torch.tensor(answer_spans)
                    result["teacher_answer_mask"] = reference & (right > boxes[:, :1]) & (left < boxes[:, 1:])

        return result
