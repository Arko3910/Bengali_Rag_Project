# PDF RAG Chatbot

Chat with any PDF. The app indexes the document, retrieves the most relevant passages for each question and instructs the model to answer only from them, replying "The document does not contain this information." when the answer is not there.

**Live demo:** [huggingface.co/spaces/Arko3910/RAG_Project](https://huggingface.co/spaces/Arko3910/RAG_Project)

## Pipeline

1. **Load:** PyMuPDF extracts page text; whitespace is normalized and near-empty pages are dropped.
2. **Chunk:** `RecursiveCharacterTextSplitter` (800 characters, 200 overlap).
3. **Embed and index:** `sentence-transformers/all-MiniLM-L6-v2` embeddings in a FAISS index held in session state.
4. **Retrieve:** top 4 chunks by similarity.
5. **Generate:** a grounded prompt sent to a Hugging Face Inference endpoint (`tiiuae/falcon-7b-instruct`).

## Tech stack

LangChain · FAISS · Sentence-Transformers · Hugging Face Inference API · PyMuPDF · Gradio

## Run locally

```bash
git clone https://github.com/Arko3910/Bengali_Rag_Project.git
cd Bengali_Rag_Project
pip install -r requirements.txt
export HUGGINGFACEHUB_API_TOKEN=...
python app.py   # http://localhost:7860
```

## Roadmap

- Multilingual embeddings (for example `intfloat/multilingual-e5`) for Bengali-language documents
- Page-number citations in answers
- Persisting indexes between sessions

## Author

Built by [Asifuzzaman Arko](https://github.com/Arko3910)
