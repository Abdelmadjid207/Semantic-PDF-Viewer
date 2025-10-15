This is a web PDF viewer supported with:
- Multilingual Semantic search using text embedding preprocess.
- AI-generated summary as a paragraph or in bullet points, in any of the 11 available languages.<br />
If you check the code you'll notice it uses a local downloaded model for text embedding (1.06 GB). If you don't wish to download that, use this block:
```from openai import OpenAI
from dotenv import load_dotenv
load_dotenv(override=True) 

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url="https://openrouter.ai/api/v1")
model_loaded = True
embedding_progress = 0
embedding_lock = Lock()
print("✅ Embedding API ready."); sys.stdout.flush()```
