from fastapi import FastAPI, UploadFile, File, Depends
from sqlmodel import SQLModel, Field, Session, create_engine
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

app = FastAPI(title="Legal AI Platform", version="1.0.0")
engine = create_engine("sqlite:///./db.sqlite3")
class Tenant(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
class Doc(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    tenant_id: int
    title: str
    content: str
def init(): SQLModel.metadata.create_all(engine)
init()
def get_session():
    with Session(engine) as s: yield s

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.IndexFlatIP(384); chunks = []

@app.post("/ingest")
async def ingest(tenant_id:int, file: UploadFile = File(...), s:Session=Depends(get_session)):
    text = (await file.read()).decode("utf-8", errors="ignore")
    parts = [text[i:i+500] for i in range(0, len(text), 500)]
    X = model.encode(parts, normalize_embeddings=True).astype("float32")
    index.add(X); chunks.extend(parts)
    return {"tenant_id": tenant_id, "chunks": len(parts)}

@app.get("/summarize")
def summarize(query:str):
    if index.ntotal == 0: return {"summary":"No data ingested"}
    q = model.encode([query], normalize_embeddings=True).astype("float32")
    D,I = index.search(q, 5)
    ctx = "\n---\n".join(chunks[i] for i in I[0])
    return {"summary": f"Summary based on top clauses: {ctx[:800]}..."}
