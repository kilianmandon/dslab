import copy
import json
import re
import subprocess
import sys

from streaming_client import CallResult, StreamingClient
from utils import RunConfig




tool_overview = f"""
You have access to the tools specified below. To call a tool, simply write its input between <tool_name>...</tool_name> tags, then stop and wait.
The output will be provided as <output>...</output>. Never write the output yourself. You may use tools several times. Give your final answer without tags.
"""


def generate_tool_string(tools):
    if not tools:
        return ''

    tools_str = f'\n\n{tool_overview}\n\n'

    for tool in tools:
        tools_str += f'{tool["name"]}:\n{tool["description"]}\n\n'

    return tools_str


def run_python(code: str, timeout: int=30, max_chars: int=4000):
    if isinstance(code, dict):
        code = code.get('code')

    VENV =  sys.prefix
    cmd = [
        "bwrap",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--ro-bind", VENV, VENV,
        "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--proc", "/proc", "--dev", "/dev",
        "--unshare-all",
        "--die-with-parent",
        "--clearenv", "--setenv", "PATH", f"{VENV}/bin:/usr/bin",
        "--setenv", "HOME", "/tmp",
        "prlimit", "--as=1500000000", "--nproc=32", "--fsize=50000000", "--",
        f"{VENV}/bin/python", "-I", "-"
    ]

    try:
        p = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=timeout)

        out = p.stdout
        if p.stderr:
            out += f'\n[stderr]\n{p.stderr}'
        if p.returncode not in (0, 1) and not p.stderr:
            out += f'\n[exited with code {p.returncode}]'
    except subprocess.TimeoutExpired:
        out = f"[timed out after {timeout} s]"

    if len(out) > max_chars:
        out = out[:max_chars//2] + "\n...[truncated]...\n" + out[-max_chars//2:]

    if not out:
        out = "[no output - use print()]"

    return out

ALL_TOOLS = {
    "run_python": {
        "name": "run_python",
        "description": """Runs your code between the <run_python> and </run_python> tags and returns the stdout and stderr. Variables are not persisted between different runs. The packages numpy, sympy, and scipy are installed. Use print() for output values.
Example: 
<run_python>
import math
print(-math.log10(1.3e-6))
</run_python>

Use run_python for every numerical calculation beyond trivial arithmetic. Batch multiple calculations (e.g. for different subtasks) into one tool call by using multiple print statements.
""",
        "native_description": (
            "Executes Python code given in the `code` argument and returns stdout and stderr. "
            "Variables are not persisted between different runs. "
            "The packages numpy, sympy, and scipy are installed. "
            "Use print for output values. Use this tool for every numerical calculation "
            "beyond trivial arithmetic. Batch several calculations into one call. "
        ),
        "method": run_python
    }
}

NATIVE_TOOL_SCHEMAS = {
    "run_python": {
    "type": "function", "function": {
        "name": "run_python",
        "description": ALL_TOOLS["run_python"]["native_description"],
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
    }
}
}


def query_with_nonnative_tool_calls(client: StreamingClient, model, tool_query, available_tools, config, turn, stage_name=None, run_log=None, **kwargs):
    if len(available_tools) > 0:
        kwargs['stop'] = [f"</{t['name']}>" for t in available_tools]
        kwargs['extra_body']={"include_stop_str_in_output": True}

    client_response = stream_with_recovery(client, config, tool_query, stage_name, run_log, **kwargs)


    for tool in available_tools:
        opening_tag = f'<{tool["name"]}>'
        closing_tag = f'</{tool["name"]}>'
        stripped = client_response.response.rstrip()
        start = stripped.rfind(opening_tag)
        if stripped.endswith(closing_tag) and start!=-1:
            tool_inp = stripped[start+len(opening_tag):-len(closing_tag)]
            tool_out = tool['method'](tool_inp)

            if run_log:
                run_log.event(kind='tool_call', stage_name=stage_name, tool_name=tool['name'], tool_input=tool_inp, tool_output=tool_out)

            io = [f'Tool use [{tool["name"]}]: \nOutput:\n{tool_out}']
            user_content = [{"type": "text", "text": f"<output>{tool_out}</output>"}]

            tool_messages = [
                continuation_messages(client_response, config, interrupted=False)
            ]

            if turn==config.max_tool_turns-1:
                user_content.append({"type": "text", "text": f"\n Tool budget exhausted. Give your final answer now."})

            tool_messages.append({"role": "user", "content": user_content})

            return client_response, tool_messages, io

    return client_response, [], []

def query_with_native_tool_calls(client: StreamingClient, model, tool_query, available_tools, config, turn, stage_name=None, run_log=None, **kwargs):
    tools = [NATIVE_TOOL_SCHEMAS[tool['name']] for tool in available_tools]
    extra = {}
    if tools:
        extra = {'tools': tools, 'tool_choice': 'none' if turn==config.max_tool_turns else 'auto' }

    client_response = stream_with_recovery(client, config, tool_query, stage_name, run_log, **extra, **kwargs)

    calls = client_response.native_tool_calls or []
    for i, call in enumerate(calls):
        call['id'] = call['id'] or f'call_{turn}_{i}'

    if not calls:
        return client_response, [], []

    io = []

    tool_messages = []
    cont_msg = continuation_messages(client_response, config, interrupted=False)
    cont_msg['tool_calls'] = [{
            "id": c['id'], "type": "function", "function": {
                "name": c['name'], "arguments": c['arguments']
            }
        } for c in calls]

    tool_messages.append(cont_msg)


    for i, c in enumerate(calls):
        call_id = c['id']
        try:
            # TODO: Doesnt the structure kind of tell it to put <run_python> tags around it?
            args = json.loads(c['arguments'] or '{}')
            tool = ALL_TOOLS[c['name']]
            out = tool['method'](args)
        except Exception as e:
            args, out = c['arguments'], f"[invalid tool call: {type(e).__name__}: {e}]"

        if turn==config.max_tool_turns-1 and i==len(calls)-1:
            out += '\n\nTool budget exhausted. Give your final answer now.'

        tool_messages.append({"role": "tool", "tool_call_id": call_id, "content": out})
        
        arg_str = ''
        if isinstance(args, dict):
            for arg_name, arg_val in args.items():
                arg_str += f'{arg_name}:\n{arg_val}\n'
        else:
            arg_str += str(args)

        io.append(f'Tool use [{c["name"]}]: \nInput:\n{arg_str}\n\nOutput:\n{out}')

        if run_log is not None:
            run_log.event(kind='tool_call', stage_name=stage_name, tool_name=c['name'], tool_input=args, tool_output=out) 

    return client_response, tool_messages, io

    


def query_with_tool_calls_loop(client: StreamingClient, model, messages, config, available_tools, stage_name=None, run_log=None, **kwargs):
    messages = copy.deepcopy(messages)

    if not config.native_tool_calls and len(available_tools) > 0:
        system_prompt = next(a for a in messages if a['role']=='system')
        if not isinstance(system_prompt['content'], list):
            system_prompt['content'] = [{"type": "text", "text": f"{system_prompt['content']}"}]

        system_prompt['content'].append({"type": "text", "text": generate_tool_string(available_tools)})

    transcript = []
    

    for turn in range(config.max_tool_turns+1):
        substage_name = None if not stage_name else f'{stage_name}_turn_{turn:02d}'

        last = turn==config.max_tool_turns


        if not config.native_tool_calls:
            if last: 
                available_tools = []
            client_response, tool_messages, io = query_with_nonnative_tool_calls(client, model, messages, available_tools, config, turn, stage_name=substage_name, run_log=run_log, **kwargs)
        else:
            client_response, tool_messages, io = query_with_native_tool_calls(client, model, messages, available_tools, config, turn, stage_name=substage_name, run_log=run_log, **kwargs)
            

        transcript.append(client_response.response)
        if io:
            transcript.append('\n\n'.join(io))

        if not tool_messages or last:
            break

        messages += tool_messages
        

    return "\n\n".join(transcript)

def continuation_messages(resp: CallResult, config: RunConfig, interrupted=True):
    if config.history_reasoning == 'native' and not interrupted:
        return {"role": "assistant", "content": resp.response, "reasoning_content": resp.thinking}

    if config.history_reasoning == 'none' and not interrupted:
        return {"role": "assistant", "content": resp.response}
    
    partial = ''
    if resp.thinking:
        partial += f'---- Reasoning ----\n{resp.thinking}\n---- End of reasoning ----\n\n'
    if resp.response:
        if interrupted:
            partial += f'---- Answer so far ----\n{resp.response}\n---- End of answer ----\n\n'
        else:
            partial += resp.response

    return {"role": "assistant", "content": partial or "(no output)"}

def recovery_turn(resp: CallResult, config):
    return [
        continuation_messages(resp, config, interrupted=True),
        {"role": "user", "content": 
            "Your previous output was cut off before it was finished (time or length limit, or empty output generated). "
            "Continue from your reasoning above and now write the complete solution to the task. "
            "Keep any further reasoning short."
         }
    ]

def was_cut(resp):
    has_calls = bool(resp.native_tool_calls)
    empty_response = len((resp.response or '').strip()) == 0

    return resp.finish_reason not in ('stop', 'tool_calls') or (not has_calls and empty_response)



def stream_with_recovery(client, config: RunConfig, messages, stage_name, run_log, **kwargs):
    model = config.model
    MAX_RECOVERIES=2
    resp = client.stream_query(model, messages, stage_name=stage_name, run_log=run_log, **kwargs)
    for attempt in range(1, MAX_RECOVERIES+1):
        if not was_cut(resp):
            return resp
        if run_log is not None:
            run_log.event(kind='recovery', stage_name=stage_name, attempt=attempt, 
                          finish_reason=resp.finish_reason, error=resp.error,
                          thinking_chars=len(resp.thinking or ''), 
                          response_chars=len(resp.response or '')
                          )
        resp = client.stream_query(model, messages+recovery_turn(resp, config),
                                   stage_name=f'{stage_name}_recovery_{attempt}',
                                   run_log=run_log, **kwargs
                                   )
    if was_cut(resp):
        raise TimeoutError(f'Output still cut off after {MAX_RECOVERIES} recovery attempts.')

    return resp