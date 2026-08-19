import asyncio
from langchain_core.callbacks import AsyncCallbackHandler
from core.llm import resolve_resilient_llm
from core.schemas.evaluation_models import ModelName

class TokenHandler(AsyncCallbackHandler):
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def on_llm_end(self, response, **kwargs):
        if response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"]
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)

async def test():
    llm = resolve_resilient_llm(ModelName.INCEPTION_MERCURY_2, temperature=0.0)
    cb = TokenHandler()
    llm_with_cb = llm.with_config({"callbacks": [cb]})
    res = await llm_with_cb.ainvoke("Say hello world.")
    print("Response:", res.content)
    print("Prompt tokens:", cb.prompt_tokens)
    print("Completion tokens:", cb.completion_tokens)

if __name__ == "__main__":
    import sys
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    os.environ["INCEPTION_API_KEY"] = "sk_0a329b72beac37ae5c7bc324ee8bb6f0"
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    src_path = str(repo_root / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    asyncio.run(test())
