# This is responsible for scheduling the inference tasks across available resources.
import asyncio
import logging
import time
from collections.abc import AsyncGenerator

import torch

from tinyinfra.engine.cache_manager import KVCacheManager
from tinyinfra.models.qwen_2 import Qwen2ForCausalLM

logger = logging.getLogger("inference_engine")
_END_OF_STREAM = object()


class BackpressureError(RuntimeError):
    """Request queue is full."""


class DrainingError(RuntimeError):
    """Server is shutting down and not accepting requests."""


# Class to hold user generation request information
class GenerationRequest:
    def __init__(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float = 0.7,
        p_value: float = 0.9,
        top_k: int = 20,
    ):

        self.prompt_tokens = prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.p_value = p_value
        self.top_k = top_k

        self.generated_tokens: list[int] = []
        self.token_queue = asyncio.Queue()
        self.completion_event = asyncio.Event()
        self.error: Exception | None = None
        self.is_prefilled: bool = False
        self.is_cancelled: bool = False
        self.finish_reason: str | None = None

        self.created_at: float = time.monotonic()
        self.first_token_at: float | None = None
        self.last_token_at: float | None = None


class ContinuousBatcher:
    def __init__(
        self, model: Qwen2ForCausalLM, kv_cache: KVCacheManager,
        eos_token_id: int | None = None, graph_runner=None,
        eos_token_ids: list[int] | None = None, max_queue_size: int | None = None,
    ):
        self.model = model
        self.graph_runner = graph_runner
        self.kv_cache = kv_cache
        self.max_batch_size = kv_cache.max_batch_size
        self.max_queue_size = max_queue_size or self.max_batch_size * 4
        self.requests_queue: asyncio.Queue[GenerationRequest] = asyncio.Queue(
            maxsize=self.max_queue_size
        )
        self.draining = False
        # List to represent the physical cache slots, initialized with zeroes
        self.active_slots: list[GenerationRequest | None] = [None] * self.max_batch_size
        self.device = kv_cache.device
        self.cos_cache, self.sin_cache = self._init_rope_cache()
        ids = eos_token_ids if eos_token_ids is not None else (
            [eos_token_id] if eos_token_id is not None else []
        )
        self.eos_token_ids = set(ids)
        self.eos_token_id = eos_token_id
        self.total_generated_tokens = 0
        # Engine-Level Throughput Tracking (vLLM style)
        self.report_interval: float = 1.0  # seconds
        self.throughput_window_start: float = time.monotonic()
        # Window counters (resets every report_interval)
        self.window_prefill_tokens: int = 0
        self.window_decode_tokens: int = 0
        # Cumulative lifetime counters
        self.total_prefill_tokens: int = 0
        self.total_decode_tokens: int = 0

    def _init_rope_cache(self):
        # precompute the RoPE cache for the model and store it in the KVCacheManager
        max_seq_len = self.kv_cache.max_seq_len
        head_dim = self.kv_cache.head_dim

        inv_freq = 1.0 / (
            1000000.0 ** (torch.arange(0, head_dim, 2, device=self.device).float() / head_dim)
        )
        t = torch.arange(max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)

        # Compute the sine and cosine values for the RoPE cache
        cos = freqs.cos().to(torch.float32)
        sin = freqs.sin().to(torch.float32)
        return cos, sin

    def _record_token_emission(self, req: GenerationRequest, token_id: int):
        now = time.monotonic()

        # Capture Time to First Token (TTFT) anchor once
        if req.first_token_at is None:
            req.first_token_at = now

        # Continuously update last token timestamp
        req.last_token_at = now

        # Append and push token
        req.generated_tokens.append(token_id)
        self.total_generated_tokens += 1
        req.token_queue.put_nowait(token_id)

    async def generate_stream(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float = 0.7,
        p_value: float = 0.9,
        top_k: int = 20,
    ) -> AsyncGenerator[int]:

        # Guard against exceeding the maximum sequence length
        if len(prompt_tokens) >= self.kv_cache.max_seq_len:
            raise ValueError(
                f"Prompt length ({len(prompt_tokens)}) exceeds or matches maximum "
                f"allowed sequence length ({self.kv_cache.max_seq_len})."
            )

        # Create a new generation request
        request = GenerationRequest(prompt_tokens, max_new_tokens, temperature, p_value, top_k)
        # Add the request to the bounded queue
        self.check_admission()
        try:
            self.requests_queue.put_nowait(request)
        except asyncio.QueueFull:
            raise BackpressureError("Request queue is full") from None

        try:
            while True:
                # Wait for the next token to be available in the token queue
                next_token = await request.token_queue.get()
                if next_token is _END_OF_STREAM:
                    if request.error is not None:
                        raise request.error
                    break
                yield next_token
        except (GeneratorExit, asyncio.CancelledError):
            request.is_cancelled = True
            logger.info("Generation stream cancelled by client. Marking request as cancelled.")
            raise

    async def generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float = 0.7,
        p_value: float = 0.9,
        top_k: int = 20,
    ) -> list[int]:
        tokens = []
        async for token in self.generate_stream(
            prompt_tokens, max_new_tokens, temperature, p_value, top_k
        ):
            tokens.append(token)
        return tokens

    def check_admission(self):
        if self.draining:
            raise DrainingError("Server is shutting down")
        if self.requests_queue.full():
            raise BackpressureError("Request queue is full")

    def begin_drain(self):
        self.draining = True

    def is_idle(self) -> bool:
        return self.requests_queue.empty() and not self._has_active_requests()

    async def wait_idle(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not self.is_idle() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        return self.is_idle()

    def force_shutdown(self, reason: str = "Server shutting down"):
        while not self.requests_queue.empty():
            req = self.requests_queue.get_nowait()
            req.error = RuntimeError(reason)
            req.finish_reason = "error"
            req.completion_event.set()
            req.token_queue.put_nowait(_END_OF_STREAM)
        for slot_idx in range(self.max_batch_size):
            if self.active_slots[slot_idx] is not None:
                self._finish_request(slot_idx, reason=reason, error=RuntimeError(reason))

    async def run_loop(self):
        logger.info("ContinuousBatcher background loop started.")
        while True:
            # Try to fill the active slots with requests from the queue
            self._fill_active_slots()

            # Check if there are any active requests to process
            if self._has_active_requests():
                # Trigger a single generation step through the model
                self._step_generation()
            else:
                # If there is no active requests briefly yield control to avoid cpu cycles
                await asyncio.sleep(0.01)

            self._report_throughput()
            await asyncio.sleep(0)

    def _report_throughput(self):
        now = time.monotonic()
        elapsed = now - self.throughput_window_start

        if elapsed >= self.report_interval:
            now = time.monotonic()
            elapsed = now - self.throughput_window_start

            prefill_rate = self.window_prefill_tokens / elapsed
            decode_rate = self.window_decode_tokens / elapsed
            total_rate = (self.window_prefill_tokens + self.window_decode_tokens) / elapsed

            active_req_count = sum(1 for req in self.active_slots if req is not None)

            if self.window_prefill_tokens > 0 or self.window_decode_tokens > 0:
                logger.info(
                    f"[Throughput] Active Slots: {active_req_count}/{self.max_batch_size} | "
                    f"Decode: {decode_rate:.1f} tok/s | Prefill: {prefill_rate:.1f} tok/s | Total: {total_rate:.1f} tok/s"
                )

            # Reset window state
            self.window_prefill_tokens = 0
            self.window_decode_tokens = 0
            self.throughput_window_start = now

    def _sample_next_token(
        self, logits: torch.Tensor, requests: list[GenerationRequest]
    ) -> list[int]:

        # Applies Temperature, Top-K, and Top-P sampling
        next_token_logits = logits[:, -1, :].clone()
        batch_size, vocab_size = next_token_logits.shape
        temperature_values = []
        top_k_values = []
        p_values = []

        for req in requests:
            temperature_values.append(req.temperature)
            top_k_values.append(min(req.top_k, vocab_size) if req.top_k > 0 else vocab_size)
            p_values.append(req.p_value)

        temps = torch.tensor(temperature_values, device=self.device, dtype=logits.dtype).unsqueeze(
            1
        )
        top_k_tensor = torch.tensor(top_k_values, device=self.device, dtype=torch.long)
        p_values = torch.tensor(p_values, device=self.device, dtype=logits.dtype)

        safe_temps = torch.where(temps == 0.0, 1.0, temps)
        next_token_logits = next_token_logits / safe_temps

        restricted_top_k = [top_k for top_k in top_k_values if top_k < vocab_size]
        max_k = max(restricted_top_k, default=vocab_size)

        # Top-K sampling
        if restricted_top_k:
            top_k_logits, _ = torch.topk(next_token_logits, max_k, dim=-1)

            restricted_rows = top_k_tensor < vocab_size
            k = top_k_tensor.clamp(min=1, max=max_k)
            k_idx = (k - 1).unsqueeze(1)
            cutoff_per_row = top_k_logits.gather(1, k_idx)
            next_token_logits[restricted_rows] = next_token_logits[restricted_rows].masked_fill(
                next_token_logits[restricted_rows] < cutoff_per_row[restricted_rows],
                float("-inf"),
            )
            # # Create row mask for varying top_k parameters per request
            # k_mask = torch.arange(max_k, device=self.device).unsqueeze(0) < top_k_tensor.unsqueeze(1)
            # # Replace masked out top_k positions with -inf
            # cutoff_per_row = torch.full((batch_size, 1), float('-inf'), device=self.device, dtype=logits.dtype)
            # cutoff_per_row = torch.where(k_mask, top_k_logits, cutoff_per_row).min(dim=-1, keepdim=True).values
            # restricted_rows = top_k_tensor < vocab_size
            # next_token_logits[restricted_rows] = torch.where(
            #     next_token_logits[restricted_rows] < cutoff_per_row[restricted_rows],
            #     float('-inf'),
            #     next_token_logits[restricted_rows],
            # )

        # P_value (nucleus) sampling
        if (p_values < 1.0).any():
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            # Shift the cumulative probabilities to the right to keep the first token above threshold
            sorted_indices_to_remove = cumulative_probs > p_values.unsqueeze(1)
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            # Scatter mask back to the original indices
            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1, index=sorted_indices, src=sorted_indices_to_remove
            )
            next_token_logits[indices_to_remove] = float("-inf")

        # Greedy vs. Multinomial Sampling
        probs = torch.softmax(next_token_logits, dim=-1)

        # Batched multinomial sampling
        sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
        greedy_tokens = torch.argmax(next_token_logits, dim=-1)
        is_greedy = temps.squeeze(-1) == 0.0
        final_tokens = torch.where(is_greedy, greedy_tokens, sampled_tokens)
        return final_tokens.tolist()

    def _fill_active_slots(self):
        for i in range(self.max_batch_size):
            if self.active_slots[i] is None and not self.requests_queue.empty():
                new_request = self.requests_queue.get_nowait()
                if new_request.is_cancelled:
                    continue
                # graph padding leaves a reserved block and seq_len=1 on idle slots
                if (self.graph_runner is not None
                        and self.kv_cache.block_tables[i, 0].item() == self.kv_cache.reserved_block):
                    torch.cuda.synchronize()
                    self.kv_cache.block_tables[i, 0] = -1
                    self.kv_cache.seq_len[i] = 0
                self.active_slots[i] = new_request
                logger.info(f"Assigned new request to Cache slot {i}")

    def _has_active_requests(self) -> bool:
        return any(req is not None for req in self.active_slots)

    # Main method to calculate next token for all active requests
    def _step_generation(self):
        prefill_indices = []
        decode_indices = []
        for slot_idx, req in enumerate(self.active_slots):
            # Check if the slot has an active request
            if req is not None:
                if req.is_cancelled:
                    self._finish_request(slot_idx, reason="Cancelled by client")
                    continue
                # Check if the req is new or does it needs processing
                if not req.is_prefilled:
                    prefill_indices.append(slot_idx)
                else:
                    decode_indices.append(slot_idx)

        successful_prefills = 0

        prefill_tokens = 0
        for slot_idx in prefill_indices:
            try:
                prefill_tokens += len(self.active_slots[slot_idx].prompt_tokens)
                self._execute_prefill(slot_idx)
                successful_prefills += 1
            except Exception as e:
                self._finish_request(slot_idx, reason="Error during prefill", error=e)

        self.window_prefill_tokens += prefill_tokens
        self.total_prefill_tokens += prefill_tokens

        # we batch all decode requests together for efficiency to maximize paged_attn
        if decode_indices:
            try:
                self._execute_decode(decode_indices)
                successful_decodes = len(decode_indices)
                self.window_decode_tokens += successful_decodes
                self.total_decode_tokens += successful_decodes
            except Exception as e:
                for slot_idx in decode_indices:
                    self._finish_request(slot_idx, reason="Error during decode", error=e)

    def _finish_request(self, slot_idx: int, reason: str, error: Exception | None = None):
        req = self.active_slots[slot_idx]
        if req is None:
            return
        req.error = error
        req.finish_reason = "error" if error else reason
        req.completion_event.set()
        req.token_queue.put_nowait(_END_OF_STREAM)

        self.kv_cache.free_batch_slot(slot_idx)
        # release the CPU tail cache when offload is active
        offload = getattr(getattr(self.model, "model", None), "offload", None)
        if offload is not None:
            offload.free_batch_slot(slot_idx)
        self.active_slots[slot_idx] = None

        if error:
            logger.error(f"Slot {slot_idx} request terminated due to error: {error}")
        else:
            total_tokens = len(req.generated_tokens)

            # Compute TTFT (Queueing time + Prefill latency)
            ttft = (req.first_token_at - req.created_at) if req.first_token_at else 0.0

            # Compute Decode Throughput (excluding prefill token)
            decode_tokens = total_tokens - 1
            decode_time = (
                (req.last_token_at - req.first_token_at)
                if (req.last_token_at and req.first_token_at)
                else 0.0
            )
            decode_rate = (
                f"{decode_tokens / decode_time:.2f} tok/s"
                if (decode_tokens > 0 and decode_time > 0)
                else "N/A"
            )

            logger.info(
                f"[Slot {slot_idx}] Completed ({reason}) | Tokens: {total_tokens} | "
                f"TTFT: {ttft * 1000:.1f}ms | Decode: {decode_rate}"
            )

    def _execute_prefill(self, slot_idx: int):
        req = self.active_slots[slot_idx]

        # feed the entire prompt into the model
        input_idx = torch.tensor([req.prompt_tokens], device=self.device, dtype=torch.int32)
        batch_indices = torch.tensor([slot_idx], device=self.device, dtype=torch.int32)

        with torch.no_grad():
            logits = self.model(
                input_idx, batch_indices, self.kv_cache, self.cos_cache, self.sin_cache
            )

        self.kv_cache.seq_len[batch_indices] += input_idx.size(1)
        # grab the prediction for the final token in the prompt
        next_token = self._sample_next_token(logits, [req])[0]
        self._record_token_emission(req, next_token)
        # req.generated_tokens.append(next_token)
        # req.token_queue.put_nowait(next_token)

        hit_eos = next_token in self.eos_token_ids
        hit_max_tokens = len(req.generated_tokens) >= req.max_new_tokens

        if hit_eos or hit_max_tokens:
            stop_reason = "EOS Token" if hit_eos else "Max Tokens"
            self._finish_request(slot_idx, reason=f"prefill ({stop_reason})")
        else:
            # Only flag for the decode phase if generation needs to continue
            req.is_prefilled = True

    def _execute_decode(self, decode_indices: list[int]):
        current_tokens = []
        active_requests = []
        for slot_idx in decode_indices:
            req = self.active_slots[slot_idx]
            # Get the last generated token for each active request
            current_tokens.append(req.generated_tokens[-1])
            active_requests.append(req)

        # Batch them together into [Batch, 1] tensor
        input_idx = torch.tensor(current_tokens, device=self.device, dtype=torch.int32).view(-1, 1)
        batch_indices = torch.tensor(decode_indices, device=self.device, dtype=torch.int32)

        if self.graph_runner is not None:
            logits = self.graph_runner.replay(input_idx, batch_indices)
        else:
            with torch.no_grad():
                logits = self.model(
                    input_idx, batch_indices, self.kv_cache, self.cos_cache, self.sin_cache
                )

        self.kv_cache.seq_len[batch_indices] += 1

        # stop requests at the KV context limit before the next step
        at_limit = (self.kv_cache.seq_len[batch_indices] >= self.kv_cache.max_seq_len).tolist()
        if any(at_limit):
            keep = [i for i, hit in enumerate(at_limit) if not hit]
            for i, hit in enumerate(at_limit):
                if hit:
                    self._finish_request(decode_indices[i], reason="Max Context Length")
            decode_indices = [decode_indices[i] for i in keep]
            active_requests = [active_requests[i] for i in keep]
            if not decode_indices:
                return

        next_tokens = self._sample_next_token(logits, active_requests)

        for i, slot_idx in enumerate(decode_indices):
            req = self.active_slots[slot_idx]
            new_token = next_tokens[i]
            self._record_token_emission(req, new_token)

            hit_eos = new_token in self.eos_token_ids
            hit_max_tokens = len(req.generated_tokens) >= req.max_new_tokens

            if hit_eos or hit_max_tokens:
                stop_reason = "EOS Token" if hit_eos else "Max Tokens"
                self._finish_request(slot_idx, reason=stop_reason)
