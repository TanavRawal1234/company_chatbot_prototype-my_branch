try:
    from llama_index.agent.openai import OpenAIAgent
    print("Import successful")
except ImportError as e:
    print(f"Import failed: {e}")
