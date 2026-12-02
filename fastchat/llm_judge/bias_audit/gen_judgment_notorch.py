"""Run the UNCHANGED gen_judgment.py / common.py without installing torch.

common.py imports three names from fastchat.model.model_adapter, which imports torch
and transformers. The judge only needs a conversation template and two model lists,
so this shim provides exactly those, taken from model_adapter.py's own source:

  - OPENAI_MODEL_LIST / ANTHROPIC_MODEL_LIST: parsed from model_adapter.py with ast
  - get_conversation_template: ChatGPTAdapter's rule for OpenAI models
    (gpt-6-luna -> "chatgpt" template = [system, user] messages)

Usage (from fastchat/llm_judge), same arguments as gen_judgment.py:
  python -m bias_audit.gen_judgment_notorch --mode pairwise-baseline --judge-model gpt-6-luna --model-list ... --parallel 8 --yes
"""
import ast
import os
import runpy
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # repo root, for `import fastchat`
ADAPTER = os.path.join(HERE, "..", "..", "model", "model_adapter.py")


def _lists():
    tree = ast.parse(open(ADAPTER, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("OPENAI_MODEL_LIST", "ANTHROPIC_MODEL_LIST"):
                out[name] = tuple(ast.literal_eval(node.value))
    return out


def install_shim():
    from fastchat.conversation import get_conv_template

    lists = _lists()

    def get_conversation_template(model_path):
        if model_path in lists["OPENAI_MODEL_LIST"]:
            return get_conv_template("chatgpt")  # ChatGPTAdapter default branch
        if model_path in lists["ANTHROPIC_MODEL_LIST"]:
            return get_conv_template("claude")
        raise ValueError(f"shim: no template for {model_path}")

    mod = types.ModuleType("fastchat.model.model_adapter")
    mod.get_conversation_template = get_conversation_template
    mod.OPENAI_MODEL_LIST = lists["OPENAI_MODEL_LIST"]
    mod.ANTHROPIC_MODEL_LIST = lists["ANTHROPIC_MODEL_LIST"]
    pkg = types.ModuleType("fastchat.model")
    pkg.__path__ = []
    pkg.model_adapter = mod
    sys.modules["fastchat.model"] = pkg
    sys.modules["fastchat.model.model_adapter"] = mod


if __name__ == "__main__":
    install_shim()
    sys.argv = ["gen_judgment.py"] + sys.argv[1:]
    runpy.run_path(os.path.join(HERE, "..", "gen_judgment.py"), run_name="__main__")
