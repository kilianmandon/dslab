import copy
from dataclasses import dataclass
import dataclasses
import json
import random
import re
import threading
import time

import openai
import httpx2

from rate_limiter import RateLimiter
from think_splitter import ThinkSplitter

time_limit_suffix = '\n\n----------------\n Time Limit Exceeded. Interrupting task \n----------------\n\n'

@dataclass
class CallResult:
    response: str
    thinking: str
    t_start: float
    t_first_token: float|None
    t_thinking_end: float|None
    t_end: float
    finish_reason: str|None
    usage: dict|None
    error: str|None
    native_tool_calls: list|None = None

class StreamingClient:
    def __init__(self, client):
        self.client = client
        self.rate_limiter = RateLimiter(max_concurrent=14, max_calls=12)
        self.stall_timeout = 120

    def _query_model(self, config, query, thinking_stream, response_stream, timeout, stage_name, run_log, **kwargs) -> CallResult:
        model = config.model
        if run_log:
            run_log.event(
                    kind='llm_call_progress',
                    stage_name=stage_name,
                    think_chunks=0,
                    response_chunks=0,
                    chunks_per_second=0,
            )

        kwargs = dict(kwargs)
        extra_body = {**kwargs.pop('extra_body', {}), 'reasoning_effort': config.reasoning_effort}


        stream = self.client.chat.completions.create(
                    messages=query,
                    stream=True,
                    model=model,
                    stream_options={'include_usage': True},
                    extra_body=extra_body,
                    # timeout=httpx2.Timeout(connect=15, read=self.stall_timeout, write=30, pool=30),
                    **kwargs
                )
        
        response = ''
        splitter = ThinkSplitter()
        thinking_text, response = '', ''
        native_calls = {}
        t_first_token = None
        t_thinking_end = None
        finish_reason = None
        err = None
        usage = None

        def emit(th, ct):
            nonlocal thinking_text, response, t_thinking_end, n_think_chunks, n_response_chunks, n_since_last
            if th:
                n_think_chunks += 1
                n_since_last += 1
                thinking_text += th
                if thinking_stream is not None:
                    thinking_stream.write(th); thinking_stream.flush()
            if ct:
                n_response_chunks += 1
                n_since_last += 1
                response += ct
                if t_thinking_end is None and len(thinking_text) > 0:
                    t_thinking_end = time.time()
                if response_stream is not None:
                    response_stream.write(ct); response_stream.flush()

        t0 = time.time()

        t_last_progress_emit = t_last_token = time.time()
        progress_interval = 5
        n_think_chunks = 0
        n_response_chunks = 0
        n_since_last = 0

        try:
            for chunk in stream:
                t = time.time()

                t_last_token = t

                if chunk.usage is not None:
                    usage = chunk.usage

                if t-t0 > timeout:
                    finish_reason = 'timeout'
                    break
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta

                thinking = getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None)
                if thinking:
                    emit(thinking, "")
                    
                if delta.content:
                    emit(*splitter.feed(delta.content))

                toolcalls = getattr(delta, 'tool_calls', None) or []
                for tc in toolcalls:
                    idx = tc.index if tc.index is not None else len(native_calls)
                    c = native_calls.setdefault(idx, {'id': None, 'name': '', 'arguments': ''})
                    if tc.id:
                        c['id'] = tc.id
                    if tc.function is not None:
                        c['name'] += tc.function.name or ''
                        c['arguments'] += tc.function.arguments or ''

                    n_response_chunks += 1
                    n_since_last += 1

                if t_first_token is None and (thinking or delta.content or toolcalls):
                    t_first_token = t

                

                if run_log and (t_last_token - t_last_progress_emit) > progress_interval:

                    run_log.event(
                        kind='llm_call_progress',
                        stage_name=stage_name,
                        think_chunks=n_think_chunks,
                        response_chunks=n_response_chunks,
                        chunks_per_second=n_since_last/(t_last_token-t_last_progress_emit),
                    )

                    n_since_last = 0
                    t_last_progress_emit = t_last_token

        except Exception as e:
            err = str(e)
            finish_reason = 'error'
            print(f'[{stage_name}] stream error: {err}')
        finally:
            emit(*splitter.flush())
            stream.close()

        t_end = time.time()
        time_elapsed = t_end - t0

        if usage is not None:
            details = getattr(usage, 'completion_tokens_details', None)
            usage = {
                'prompt_tokens': usage.prompt_tokens,
                'completion_tokens': usage.completion_tokens,
                'total_tokens': usage.total_tokens,
                'reasoning_tokens': getattr(details, 'reasoning_tokens', None)
            }

        native_tool_calls = [native_calls[i] for i in sorted(native_calls)] or None

        out = CallResult(
            response=response,
            thinking=thinking_text,
            t_start=t0,
            t_first_token=t_first_token,
            t_thinking_end=t_thinking_end,
            t_end=t_end,
            finish_reason=finish_reason,
            usage=usage,
            error=err,
            native_tool_calls=native_tool_calls,
        )

        query_stripped = copy.deepcopy(query)
        for msg in query_stripped:
            if not isinstance(msg['content'], list):
                continue
            for item in msg['content']:
                if 'image_url' in item:
                    item['image_url'] = 'image_stripped_from_log'
        

        if run_log is not None:
            run_log.event(
                kind='llm_call',
                stage_name=stage_name,
                query=query_stripped,
                model_output=dataclasses.asdict(out),
            )

        return out


    @staticmethod
    def retry_after(err):
        try:
            h = err.response.headers.get("retry-after")
            if h:
                return float(h)
        except Exception:
            pass

        m = re.search(r"Retry after (\d+) seconds", str(err))
        return float(m.group(1)) if m else None


    def stream_query(self, config, query, thinking_stream=None, response_stream=None, timeout=1e9, stage_name=None, run_log=None, max_attempts=8, **kwargs):

        for attempt in range(max_attempts):

            try:
                with self.rate_limiter:
                    out = self._query_model(config, query, thinking_stream, response_stream, timeout, stage_name, run_log, **kwargs)
                return out
            except openai.RateLimitError as e:
                print(f'[{stage_name}] rate limit error: {e}')
                wait = self.retry_after(e) or 15
                self.rate_limiter.block_for(wait+2)

                if run_log:
                    run_log.event("rate_limited", stage_name=stage_name, attempt=attempt, wait=wait)

            except openai.APITimeoutError:
                if run_log:
                    run_log.event('stalled_retry', stage_name=stage_name, attempt=attempt)
                continue

        raise RuntimeError(f"Still rate limited after {max_attempts} retries.")


            

        