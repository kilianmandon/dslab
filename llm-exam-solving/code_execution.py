import copy
import re
import subprocess
import sys

from streaming_client import StreamingClient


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
        "method": run_python
    }
}

def query_with_tool_calls(client: StreamingClient, model, tool_query, available_tools, stage_name=None, run_log=None, **kwargs):
    

    stop = [f"</{t['name']}>" for t in available_tools]
    extra_body={"include_stop_str_in_output": True}

    client_response = client.stream_query(model, tool_query, stage_name=stage_name, run_log=run_log, stop=stop, extra_body=extra_body, **kwargs)

    if client_response.finish_reason=='timeout':
                raise TimeoutError('Tool call loop failed due to timeout.')

    tool_out = None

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
            break

    return client_response, tool_out


def query_with_tool_calls_loop(client: StreamingClient, model, messages, config, available_tools, stage_name=None, run_log=None, **kwargs):
    messages = copy.deepcopy(messages)
    system_prompt = next(a for a in messages if a['role']=='system')
    if not isinstance(system_prompt['content'], list):
        system_prompt['content'] = [{"type": "text", "text": f"{system_prompt['content']}"}]

    system_prompt['content'].append({"type": "text", "text": generate_tool_string(available_tools)})

    transcript = []
    

    for turn in range(config.max_tool_turns+1):
        substage_name = None if not stage_name else f'{stage_name}_turn_{turn:02d}'
        client_response, tool_out = query_with_tool_calls(client, model, messages, available_tools, stage_name=substage_name, run_log=run_log, **kwargs)

        

        transcript.append(client_response.response)

        if tool_out is None or turn==config.max_tool_turns:
            break

        messages.append({"role": "assistant", "content": client_response.response})

        user_content = [{"type": "text", "text": f"<output>{tool_out}</output>"}]
        transcript.append(f"<output>{tool_out}</output")

        if turn==config.max_tool_turns-1:
            user_content.append({"type": "text", "text": f"\n Tool budget exhausted. Give your final answer now."})

        messages.append({"role": "user", "content": user_content})

    return "\n\n".join(transcript)

        
        
            
        

